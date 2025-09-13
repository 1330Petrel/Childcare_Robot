"""
简要:
    KickBall 踢球模块：一个自包含的机器人踢球控制器，负责在真实场景中检测彩色球、
    通过头部 PID 跟踪与身体动作序列自主寻找、接近目标并完成踢球动作。
    模块以类封装全部逻辑，支持外部注入 TTS、独立运行与测试，并具备多级降级与安全收尾能力。

功能:
    - 目标检测：基于 OpenCV + LAB 颜色分割与轮廓分析检测并定位指定颜色的球。
    - 头部姿态控制：使用水平/垂直 PID 控制器对头部舵机进行平滑跟踪，避免抖动和过度校正。根据头部偏差阈值触发身体微转以保持整体朝向与稳定性。
    - 状态机决策：以清晰的状态机（寻找/对准/接近/侧向调整/最终击球）驱动高层行为与动作组调用。
    - 运动执行：通过执行动作组（前进、后退、左右平移、踢球等）实现运动闭环。
    - 搜索策略：搜索策略（头部扫描 + 身体转向）与“前进后退缓冲”机制结合，支持缓冲与防抖以减少抖动切换。
    - 并发与线程化：将运动决策放在后台线程，与主线程的视觉循环解耦；使用 stop_event 进行统一停止与资源清理。
    - 安全清理：提供 shutdown() 做优雅收尾（停止线程、关闭摄像头、恢复舵机与站立动作），并在异常路径调用。

创新点:
    - 多层运动控制链路：将低层 PID 跟踪（头部稳定）与高层动作组策略（短步/长步/平移/踢球）结合，
      实现“平滑跟踪 → 缓冲决策 → 精准动作”闭环，兼顾速度、稳定性与安全性，兼顾定位精度与运动效率，减少来回调整导致的抖动或碰撞风险。
    - 状态机驱动的鲁棒决策逻辑：明确分离“发现—接近—微调—踢球”子任务，并在丢失目标时通过缓冲、退避与扫描策略自主恢复，有效降低误触发与运动冲突。
    - 视觉处理的工程化优化：
        - 使用 LAB 空间进行颜色分割与形态学去噪，提高光照变化下的鲁棒性。
        - 面积筛选、最小外接圆与坐标映射的组合减少误检并提高定位精度。
        - 可选的相机畸变校正提升测距与位置估计精度，且在无校准时能安全降级运行。
    - 资源与安全优先设计：对摄像头、板卡与舵机占用在模块内明确生命周期管理，并在异常或用户中断时恢复安全姿态，
      避免长期占用硬件或在中断时遗留危险状态。
    - 高度封装的任务级控制器：将感知（视觉）、规划（状态机/PID）与执行（动作组）完整封装为单一可复用的类，便于主程序按需挂载或并发调用。
    - 可视化调试友好：在视觉循环中绘制目标与调试信息，便于在不同场景下快速调参与验证识别/控制效果。
"""

import cv2
import time
import math
import enum
import threading  # 用于将运动控制和视觉处理分离到不同线程，提高响应速度
import numpy as np

import hiwonder.PID as PID  # PID控制器，用于平滑地控制头部舵机追踪球
import hiwonder.Misc as Misc  # 杂项工具函数，如数值映射
import hiwonder.ros_robot_controller_sdk as rrc  # 机器人主控板SDK
from hiwonder.Controller import Controller  # 舵机控制器
import hiwonder.Camera as Camera  # 摄像头控制模块
import hiwonder.ActionGroupControl as AGC  # 预设动作组控制模块
import hiwonder.yaml_handle as yaml_handle  # 用于读取LAB颜色范围等配置文件
from hiwonder.CalibrationConfig import *  # 导入相机校准参数路径


# ###################################### 状态枚举与常量 ######################################


# 定义踢球过程中的几个关键状态，构成一个状态机
class KickState(enum.Enum):
    ALIGNING_BODY = 1  # 状态1：正在调整身体方向，使之正对球
    APPROACHING_BALL = 2  # 状态2：正在向球前进
    ADJUSTING_SIDEWAYS = 3  # 状态3：正在侧向平移，微调脚与球的位置
    FINAL_KICK = 4  # 状态4：执行最后的靠近并踢球动作


# 定义寻找球时的几个状态，构成另一个状态机
class SearchState(enum.Enum):
    SCAN_RIGHT = 1  # 状态1：头部向右扫描
    SCAN_DOWN = 2  # 状态2：头部向下扫描
    SCAN_LEFT = 3  # 状态3：头部向左扫描
    SCAN_UP = 4  # 状态4：头部向上扫描
    TURN_BODY = 5  # 状态5：头部扫描一圈后仍未找到，转动身体


# --- 核心常量定义 ---
IMAGE_CENTER_X = 320  # 摄像头画面的水平中心点
HEAD_H_TURN_THRESHOLD = 150  # 头部水平舵机偏差阈值，超过此值则需要转动身体
HEAD_H_MAX_RANGE = 400  # 头部水平舵机相对于中心位置的最大转动范围
APPROACH_Y_FAR = 120  # 远距离阈值（Y坐标），小于此值认为球还很远
APPROACH_Y_MID = 350  # 中距离阈值（Y坐标）
APPROACH_Y_NEAR = 380  # 近距离阈值（Y坐标）
FINAL_APPROACH_Y_KICK = 438  # 最终踢球的理想Y坐标
ADJUST_SIDEWAYS_X_TOLERANCE = 40  # 侧向调整时，X坐标的容忍误差范围
ADJUST_SIDEWAYS_X_BUFFER = 50  # 侧向调整时的一个缓冲区域，防止机器人来回抖动
RANGE_RGB = {  # 定义不同颜色在OpenCV窗口中绘制时使用的RGB值
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}


# ###################################### 主控制器类封装 ######################################
class KickBallController:
    """
    将所有与踢球相关的逻辑（状态管理、运动控制、视觉处理）完整封装为一个自包含的控制器类。
    """

    def __init__(self, tts_instance):
        """
        初始化控制器，加载配置、初始化硬件并设置所有状态变量的初始值。
        :param tts_instance: 从外部（如main.py）传入的语音合成实例，用于播报状态。
        """
        print("  - [KickBall] 正在初始化踢球控制器...")
        self.tts = tts_instance  # 保存从外部传入的tts实例

        # --- 核心状态变量 ---
        self.is_running = False  # 任务是否正在运行的标志
        self.stop_event = threading.Event()  # 用于安全停止所有线程的事件
        self.is_ball_detected = False  # 当前帧是否检测到球的标志
        self.current_kick_state = KickState.ALIGNING_BODY  # 初始化踢球状态
        self.current_search_state = SearchState.SCAN_RIGHT  # 初始化搜索状态
        self.last_body_action = ""  # 记录上一个执行的身体动作（前进或后退）
        self.lost_target_time = 0  # 丢失目标时的时间戳
        self.d_x, self.d_y = 20, 20  # 头部扫描时的步进值
        self.kick_count = 0  # 当前已踢球的数量
        self.target_kicks = 3  # 目标踢球总数
        self.target_colors = ["red"]  # 要寻找和踢的球的颜色列表

        # --- 目标与检测变量 ---
        self.detected_ball_color = ""  # 检测到的球的颜色
        self.ball_center_X, self.ball_center_Y = -2, -2  # 检测到的球的中心坐标

        # --- 硬件与PID控制 ---
        self.board = rrc.Board()  # 初始化主控板
        self.ctl = Controller(self.board)  # 初始化舵机控制器
        self.x_pid = PID.PID(P=0.145, I=0.00, D=0.0007)  # 水平方向的PID控制器
        self.y_pid = PID.PID(P=0.145, I=0.00, D=0.0007)  # 垂直方向的PID控制器
        self.head_h_pulse, self.head_v_pulse = 0, 0  # 头部水平和垂直舵机的脉冲值
        self.lab_data = yaml_handle.get_yaml_data(
            yaml_handle.lab_file_path
        )  # 加载颜色配置文件
        self.servo_data = yaml_handle.get_yaml_data(
            yaml_handle.servo_file_path
        )  # 加载舵机初始位置文件
        self.head_h_pulse = self.servo_data["servo2"]  # 设置头部水平舵机初始位置
        self.head_v_pulse = self.servo_data["servo1"]  # 设置头部垂直舵机初始位置

        # --- 摄像头与畸变矫正 ---
        try:
            # 尝试加载相机校准文件
            param_data = np.load(calibration_param_path + ".npz")
            self.mtx, self.dist = param_data["mtx_array"], param_data["dist_array"]
            self.newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
                self.mtx, self.dist, (640, 480), 0, (640, 480)
            )
            # 生成用于畸变校正的映射表，提高后续处理效率
            self.mapx, self.mapy = cv2.initUndistortRectifyMap(
                self.mtx, self.dist, None, self.newcameramtx, (640, 480), 5
            )
        except FileNotFoundError:
            # 如果找不到校准文件，则打印警告，并跳过畸变校正
            print("  - [警告] 未找到相机校准文件，将不使用畸变矫正")
            self.mapx, self.mapy = None, None

        self.camera = None  # 摄像头实例
        self.move_thread = None  # 运动控制线程实例
        print("  - [KickBall] 踢球控制器初始化完成")

    def _reset_state(self):
        """重置所有与单次踢球相关的状态变量，以便开始新一轮任务或下一次踢球"""
        self.x_pid.clear()  # 清除PID积分项
        self.y_pid.clear()
        self.ball_center_X, self.ball_center_Y = -2, -2
        self.d_x, self.d_y = 20, 20
        self.current_kick_state = KickState.ALIGNING_BODY  # 重置踢球状态机
        self.current_search_state = SearchState.SCAN_RIGHT  # 重置搜索状态机
        self.last_body_action = ""
        self.lost_target_time = 0
        self.is_ball_detected = False
        self.kick_count = 0  # 重置踢球计数
        # 将头部舵机位置恢复到初始中心位置
        self.head_h_pulse = self.servo_data["servo2"]
        self.head_v_pulse = self.servo_data["servo1"]
        print("  - [KickBall] 状态已重置")

    def _init_robot_pose(self):
        """初始化机器人姿态，头部回中，身体站直"""
        self.ctl.set_pwm_servo_pulse(1, self.servo_data["servo1"], 500)
        self.ctl.set_pwm_servo_pulse(2, self.servo_data["servo2"], 500)
        AGC.runActionGroup("stand")

    # ###################################### 核心决策逻辑 (内部方法) ######################################
    def _handle_ball_found(self):
        """处理找到球时的逻辑，这是踢球状态机的核心实现"""
        # 只要找到球，就重置搜索相关的状态
        self.current_search_state = SearchState.SCAN_RIGHT
        self.d_x, self.d_y = 20, 20
        self.lost_target_time = 0

        # 根据当前的踢球状态，执行不同的动作
        if self.current_kick_state == KickState.ALIGNING_BODY:
            # 如果头部为了看球而转动过大，就需要转动身体来对准
            if self.head_h_pulse - self.servo_data["servo2"] > HEAD_H_TURN_THRESHOLD:
                AGC.runActionGroup("turn_left_small_step")  # 向左转
            elif self.head_h_pulse - self.servo_data["servo2"] < -HEAD_H_TURN_THRESHOLD:
                AGC.runActionGroup("turn_right_small_step")  # 向右转
            else:
                # 身体基本对准后，进入下一个状态：接近球
                self.current_kick_state = KickState.APPROACHING_BALL

        elif self.current_kick_state == KickState.APPROACHING_BALL:
            if self.head_v_pulse == self.servo_data["servo1"]:
                if self.head_h_pulse == self.servo_data["servo2"] - HEAD_H_MAX_RANGE:
                    AGC.runActionGroup("turn_right", 2)
                elif self.head_h_pulse == self.servo_data["servo2"] + HEAD_H_MAX_RANGE:
                    AGC.runActionGroup("turn_left", 2)
                # 根据球在视野中的Y坐标（距离）来决定前进的步长
                elif APPROACH_Y_MID < self.ball_center_Y <= APPROACH_Y_NEAR:
                    AGC.runActionGroup("go_forward_one_step")  # 距离适中，走一小步
                    self.last_body_action = "go"
                    self.current_kick_state = KickState.ALIGNING_BODY  # 前进后重新对准
                elif APPROACH_Y_FAR < self.ball_center_Y <= APPROACH_Y_MID:
                    AGC.runActionGroup("go_forward")  # 距离较远，走一大步
                    self.last_body_action = "go"
                    self.current_kick_state = KickState.ALIGNING_BODY
                elif (
                    0 <= self.ball_center_Y <= APPROACH_Y_FAR
                    and abs(self.head_h_pulse - self.servo_data["servo2"]) <= 200
                ):
                    AGC.runActionGroup("go_forward")
                    self.last_body_action = "go"
                    self.current_kick_state = KickState.ALIGNING_BODY
                else:
                    # 如果已经很近了，就进入侧向调整状态
                    self.current_kick_state = KickState.ADJUSTING_SIDEWAYS
            else:
                # 与上面类似，处理头部不在初始垂直位置的情况
                if self.head_h_pulse == self.servo_data["servo2"] - HEAD_H_MAX_RANGE:
                    AGC.runActionGroup("turn_right", 2)
                elif self.head_h_pulse == self.servo_data["servo2"] + HEAD_H_MAX_RANGE:
                    AGC.runActionGroup("turn_left", 2)
                else:
                    AGC.runActionGroup("go_forward")
                    self.last_body_action = "go"

        elif self.current_kick_state == KickState.ADJUSTING_SIDEWAYS:
            # 在这个状态，机器人通过左右平移来精确调整脚和球的位置
            if self.head_v_pulse == self.servo_data["servo1"]:
                # 如果球的位置在中心的一个小范围内，就向左平移固定距离准备踢球
                if (
                    abs(self.ball_center_X - IMAGE_CENTER_X)
                    <= ADJUST_SIDEWAYS_X_TOLERANCE
                ):
                    AGC.runActionGroup("left_move_30")
                # 如果球偏左太多，就快速向左平移
                elif (
                    0
                    < self.ball_center_X
                    < IMAGE_CENTER_X
                    - ADJUST_SIDEWAYS_X_TOLERANCE
                    - ADJUST_SIDEWAYS_X_BUFFER
                ):
                    AGC.runActionGroup("left_move_fast")
                    time.sleep(0.2)
                # 如果球偏右太多，就快速向右平移
                elif (
                    self.ball_center_X
                    > IMAGE_CENTER_X
                    + ADJUST_SIDEWAYS_X_TOLERANCE
                    + ADJUST_SIDEWAYS_X_BUFFER
                ):
                    AGC.runActionGroup("right_move_fast")
                    time.sleep(0.2)
                else:
                    # 位置调整到位，进入最终踢球状态
                    self.current_kick_state = KickState.FINAL_KICK
            else:
                # 与上面类似，处理头部不在初始垂直位置的情况
                if 270 <= self.head_h_pulse - self.servo_data["servo2"] < 480:
                    AGC.runActionGroup("left_move_fast")
                    time.sleep(0.2)
                elif abs(self.head_h_pulse - self.servo_data["servo2"]) < 170:
                    AGC.runActionGroup("left_move_30")
                elif -480 < self.head_h_pulse - self.servo_data["servo2"] <= -270:
                    AGC.runActionGroup("right_move_fast")
                    time.sleep(0.2)
                else:
                    self.current_kick_state = KickState.FINAL_KICK

        elif self.current_kick_state == KickState.FINAL_KICK:
            # 执行最后的前进和踢球动作
            if self.head_v_pulse == self.servo_data["servo1"]:
                # 根据Y坐标，做最后一次前进微调
                if APPROACH_Y_NEAR < self.ball_center_Y <= FINAL_APPROACH_Y_KICK:
                    AGC.runActionGroup("go_forward_one_step")
                    self.last_body_action = "go"
                elif 0 <= self.ball_center_Y <= APPROACH_Y_NEAR:
                    AGC.runActionGroup("go_forward")
                    self.last_body_action = "go"
                else:
                    # 距离已经非常近，执行踢球动作
                    AGC.runActionGroup("go_forward_one_step")
                    # 根据球在X轴的左右位置决定用哪只脚踢
                    if self.ball_center_X < IMAGE_CENTER_X:
                        AGC.runActionGroup("left_shot_fast")  # 球在左边，用左脚踢
                    else:
                        AGC.runActionGroup("right_shot_fast")  # 球在右边，用右脚踢

                    self.current_kick_state = (
                        KickState.ALIGNING_BODY
                    )  # 踢完后，重置状态机
                    self.kick_count += 1  # 踢球计数加一
                    self.tts.tts(f"第 {self.kick_count} 球！")

                    # 检查是否完成所有踢球任务
                    if self.kick_count < self.target_kicks:
                        self._init_robot_pose()  # 如果没完成，就恢复初始姿态准备踢下一个
                        time.sleep(1)
                    else:
                        # 如果完成了，播报并发送停止信号
                        self.tts.tts("任务完成！我真是个足球小将！")
                        self.stop_event.set()
            else:
                # 如果头部角度不对，则退回到对准状态
                self.current_kick_state = KickState.ALIGNING_BODY

    def _handle_ball_lost(self):
        """处理丢失球时的逻辑，这是搜索状态机的核心实现"""
        # 如果上一个动作是前进，那么丢失目标后先退回一步，避免撞到东西
        if self.last_body_action == "go":
            AGC.runActionGroup("back", with_stand=True)
            self.last_body_action = ""
            return

        # 刚丢失目标时，先等待一小段时间，防止因偶尔的识别失败而立即开始扫描
        if self.lost_target_time == 0:
            self.lost_target_time = time.time()
        if time.time() - self.lost_target_time < 0.5:
            return

        # 执行头部扫描动作，按照 "右 -> 上 -> 左 -> 下" 的顺序
        if self.current_search_state == SearchState.SCAN_RIGHT:
            self.head_h_pulse += self.d_x
            if self.head_h_pulse > self.servo_data["servo2"] + HEAD_H_MAX_RANGE:
                self.d_x = -self.d_x  # 到达右边界，反向
                self.current_search_state = SearchState.SCAN_UP  # 进入下一个扫描状态
        elif self.current_search_state == SearchState.SCAN_UP:
            self.head_v_pulse += self.d_y
            if self.head_v_pulse > 1300:  # 假设1300是垂直上限
                self.d_y = -self.d_y
                self.current_search_state = SearchState.SCAN_LEFT
        elif self.current_search_state == SearchState.SCAN_LEFT:
            self.head_h_pulse += self.d_x
            if self.head_h_pulse < self.servo_data["servo2"] - HEAD_H_MAX_RANGE:
                self.d_x = -self.d_x
                self.current_search_state = SearchState.SCAN_DOWN
        elif self.current_search_state == SearchState.SCAN_DOWN:
            self.head_v_pulse += self.d_y
            if self.head_v_pulse < self.servo_data["servo1"]:
                self.d_y = -self.d_y
                self.current_search_state = SearchState.TURN_BODY
        elif self.current_search_state == SearchState.TURN_BODY:
            # 如果头部扫描一圈还没找到，就让身体转个方向再找
            self.head_h_pulse += self.d_x
            if abs(self.head_h_pulse - self.servo_data["servo2"]) <= abs(self.d_x):
                self.d_x, self.d_y = 20, 20
                self.tts.tts("我找不到球了，换个地方继续找吧！")
                AGC.runActionGroup("turn_right")  # 身体右转
                self.current_search_state = SearchState.SCAN_RIGHT  # 重置搜索状态

        # 控制舵机执行扫描动作
        self.ctl.set_pwm_servo_pulse(1, self.head_v_pulse, 20)
        self.ctl.set_pwm_servo_pulse(2, self.head_h_pulse, 20)
        time.sleep(0.02)

    def _move_controller_thread(self):
        """
        机器人运动决策的主线程。这是一个循环，根据是否检测到球，
        来调用 _handle_ball_found() 或 _handle_ball_lost()。
        """
        while not self.stop_event.is_set():
            if self.is_running:
                if self.is_ball_detected:
                    self._handle_ball_found()  # 找到球，执行踢球状态机
                else:
                    self._handle_ball_lost()  # 没找到球，执行搜索状态机
                time.sleep(0.1)  # 每次决策后短暂延时
            else:
                time.sleep(0.01)  # 如果任务暂停，则更短延时，快速响应开始信号
        print("  - [KickBall] 运动控制线程已结束")

    # ###################################### 视觉处理逻辑 (内部方法) ######################################
    def _get_area_max_contour(self, contours):
        """
        一个辅助函数，用于从一堆轮廓中找出面积最大的那个。
        :param contours: OpenCV findContours函数返回的轮廓列表。
        :return: 面积最大的轮廓及其面积。
        """
        contour_area_temp, contour_area_max, areaMaxContour = 0, 0, None
        for c in contours:  # 遍历所有轮廓
            contour_area_temp = math.fabs(cv2.contourArea(c))  # 计算轮廓面积
            if contour_area_temp > contour_area_max:
                contour_area_max = contour_area_temp
                # 对面积进行筛选，防止过小或过大的噪声
                if 320 * 240 / 2 > contour_area_temp > 2:
                    areaMaxContour = c
        return areaMaxContour, contour_area_max

    def _image_processing_run(self, img):
        """
        处理单帧图像的核心函数，包括颜色识别、目标定位和头部PID追踪。
        :param img: 输入的摄像头图像帧。
        :return: 经过处理并绘制了调试信息的图像帧。
        """
        img_h, img_w = img.shape[:2]  # 获取图像尺寸
        if not self.is_running:
            return img  # 如果任务暂停，直接返回原图

        # 图像预处理
        frame_resized = cv2.resize(
            img.copy(), (320, 240), interpolation=cv2.INTER_NEAREST
        )
        frame_g_blur = cv2.GaussianBlur(frame_resized, (3, 3), 3)  # 高斯模糊去噪
        frame_lab = cv2.cvtColor(frame_g_blur, cv2.COLOR_BGR2LAB)  # 转换到LAB颜色空间

        # 遍历所有目标颜色，寻找最匹配的物体
        overall_max_area, overall_max_contour, color_of_max_contour = 0, None, None
        for color_name in self.target_colors:
            if color_name in self.lab_data:
                lab_range = self.lab_data[color_name]
                # 根据LAB范围创建颜色掩码
                mask = cv2.inRange(
                    frame_lab,
                    (lab_range["min"][0], lab_range["min"][1], lab_range["min"][2]),
                    (lab_range["max"][0], lab_range["max"][1], lab_range["max"][2]),
                )
                # 形态学操作，消除小噪点
                eroded = cv2.erode(
                    mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                )
                dilated = cv2.dilate(
                    eroded, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                )
                # 寻找轮廓
                contours = cv2.findContours(
                    dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )[-2]
                # 找出当前颜色下最大的轮廓
                current_max_contour, current_max_area = self._get_area_max_contour(
                    contours
                )
                # 与其他颜色找到的最大轮廓进行比较，只保留全局最大的
                if current_max_area > overall_max_area:
                    overall_max_area, overall_max_contour, color_of_max_contour = (
                        current_max_area,
                        current_max_contour,
                        color_name,
                    )

        # 如果找到了有效的轮廓（即找到了球）
        if overall_max_area > 0 and overall_max_contour is not None:
            try:
                # 计算轮廓的最小外接圆，获得中心点和半径
                (cx, cy), radius = cv2.minEnclosingCircle(overall_max_contour)
            except Exception as e:
                print(e)
                return img

            # 更新状态和目标坐标
            self.is_ball_detected = True
            self.detected_ball_color = color_of_max_contour
            # 将320x240坐标系下的坐标映射回原始图像尺寸
            self.ball_center_X = int(Misc.map(cx, 0, 320, 0, img_w))
            self.ball_center_Y = int(Misc.map(cy, 0, 240, 0, img_h))
            radius = int(Misc.map(radius, 0, 320, 0, img_w))

            # --- 头部PID追踪逻辑 ---
            use_time = 0
            # 如果头部已经基本回中，则不再进行PID调整，直接锁定
            if (
                self.head_v_pulse == self.servo_data["servo1"]
                and abs(self.head_h_pulse - self.servo_data["servo2"])
                < HEAD_H_TURN_THRESHOLD
            ):
                self.head_h_pulse = self.servo_data["servo2"]
            else:
                # 使用PID计算头部需要转动的量
                self.x_pid.SetPoint = img_w / 2  # 目标是让球位于画面中心
                self.x_pid.update(self.ball_center_X)  # 输入当前球的位置
                dx = int(self.x_pid.output)  # 获取PID输出
                use_time = abs(dx * 0.00025)  # 计算舵机转动需要的时间
                self.head_h_pulse += dx  # 更新舵机脉冲值
                # 限制舵机转动范围
                self.head_h_pulse = max(
                    min(
                        self.head_h_pulse, self.servo_data["servo2"] + HEAD_H_MAX_RANGE
                    ),
                    self.servo_data["servo2"] - HEAD_H_MAX_RANGE,
                )
            # 垂直方向同理
            self.y_pid.SetPoint = img_h / 2
            self.y_pid.update(self.ball_center_Y)
            dy = int(self.y_pid.output)
            use_time = round(max(use_time, abs(dy * 0.00025)), 5)
            self.head_v_pulse += dy
            self.head_v_pulse = max(
                min(self.head_v_pulse, 1200), self.servo_data["servo1"]
            )
            # 发送舵机控制指令
            self.ctl.set_pwm_servo_pulse(
                1, int(self.head_v_pulse), int(use_time * 1000)
            )
            self.ctl.set_pwm_servo_pulse(
                2, int(self.head_h_pulse), int(use_time * 1000)
            )
            time.sleep(use_time)  # 等待舵机转动完成

            # 在图像上绘制找到的球，用于调试
            cv2.circle(
                img,
                (self.ball_center_X, self.ball_center_Y),
                int(radius),
                RANGE_RGB[self.detected_ball_color],
                2,
            )
        else:
            # 如果没找到球，则更新状态
            self.is_ball_detected = False
            self.ball_center_X, self.ball_center_Y = -1, -1
        return img

    # ###################################### 公共接口方法 ######################################
    def start(self):
        """
        启动踢球任务的公共主入口方法。
        它负责所有必要的初始化，并启动后台线程和主视觉循环。
        """
        self._init_robot_pose()
        self._reset_state()
        self.is_running = True
        self.stop_event.clear()

        self.tts.tts("交给我吧！让我来把这些球都踢走！")

        # 启动后台运动控制线程
        self.move_thread = threading.Thread(
            target=self._move_controller_thread, daemon=True
        )
        self.move_thread.start()

        # 启动摄像头并进入视觉处理主循环（在主线程中运行）
        self.camera = Camera.Camera()
        self.camera.camera_open()
        time.sleep(1)  # 等待摄像头稳定
        while not self.stop_event.is_set():  # 主循环，直到收到停止信号
            ret, img = self.camera.read()
            if ret:
                frame = img.copy()
                # 如果有校准参数，则进行畸变校正
                if self.mapx is not None:
                    frame = cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR)

                # 处理图像
                processed_frame = self._image_processing_run(frame)
                # 显示处理后的画面
                cv2.imshow("KickBall Vision", processed_frame)

                # 允许通过按键'q'或'ESC'提前退出任务
                key = cv2.waitKey(1)
                if key == 27 or key == ord("q"):
                    self.tts.tts("好的，我们下次再玩！")
                    self.stop_event.set()
                    break
            else:
                time.sleep(0.01)

        # 任务结束后（无论是正常完成还是手动退出），调用清理函数
        self.shutdown()

    def shutdown(self):
        """
        安全地停止所有线程和硬件，并进行资源清理。
        """
        print("  - [KickBall] 正在关闭踢球模块...")
        self.is_running = False
        self.stop_event.set()  # 确保所有循环都能退出

        # 等待运动线程安全结束
        if self.move_thread and self.move_thread.is_alive():
            self.move_thread.join(timeout=1)

        # 关闭摄像头
        if self.camera:
            self.camera.camera_close()

        cv2.destroyAllWindows()  # 关闭所有OpenCV窗口
        # 将机器人恢复到一个安全的站立姿态
        self.ctl.set_pwm_servo_pulse(1, 1600, 500)
        self.ctl.set_pwm_servo_pulse(2, self.servo_data["servo2"], 500)
        AGC.runActionGroup("stand_slow")
        print("  - [KickBall] 踢球模块已安全关闭")


# ###################################### 模块外部调用接口 ######################################
def start_kickball_task(tts_instance):
    """
    供 main.py 调用的唯一入口函数。
    它创建控制器实例并启动任务，同时包含异常处理。
    """
    print(">>> 进入踢球任务模块 <<<")
    controller = KickBallController(tts_instance)
    try:
        controller.start()
    except KeyboardInterrupt:
        print("  - [KickBall] 任务被用户中断")
        controller.shutdown()
    except Exception as e:
        print(f"  - [KickBall] 发生未知错误: {e}")
        controller.shutdown()
    print(">>> 踢球任务结束，返回主程序 <<<")


# ###################################### 独立测试入口 ######################################
if __name__ == "__main__":
    """
    如果直接运行此脚本文件（而不是被导入），则会进入此处的测试模式。
    """
    print("=" * 30)
    print("  进入 KickBall 模块独立测试模式")
    print("=" * 30)

    # 为了在没有完整语音模块的情况下进行测试，我们创建一个模拟的TTS类
    class MockTTS:
        def tts(self, text):
            # 只是将要播报的文本打印出来
            print(f"[模拟语音]: {text}")

    mock_tts = MockTTS()  # 创建模拟TTS实例
    start_kickball_task(mock_tts)  # 使用模拟TTS启动任务
