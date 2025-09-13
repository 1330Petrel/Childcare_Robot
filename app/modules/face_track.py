"""
简要:
    FaceTrackerController — 面向工程化部署的人脸追踪与远程监控模块。
    集成摄像头图像处理、平滑滤波、PID 舵机控制与精细运动决策，
    并提供实时 MJPEG 视频流与 ngrok 公网穿透，以支持远程操控与监视。
    模块以面向对象方式封装状态和资源（线程、摄像头、舵机、ngrok、Flask 等），便于主程序调用、统一生命周期管理与安全关闭。

功能:
    - 图像处理：使用 OpenCV 读取与畸变校正图像；实现人脸检测，并基于最大检测框选择追踪目标；可在帧上绘制调试信息。
    - 平滑处理：对人脸中心坐标与面积使用指数移动平均（EMA）平滑，降低检测抖动并稳定控制输入。
    - PID 控制：为头部水平/垂直轴各配备 PID 控制器，基于平滑坐标计算并生成舵机微调量，实现平滑、可控的头部追踪。
    - 精细运动控制：结合舵机微调（带时间缩放的 set_pwm_servo_pulse）与高阶动作组执行身体转向、前进/后退与搜索策略；
      包括不反应区、动作冷却、防撞缓冲与头部矩形/整圈搜索等多层决策逻辑。
    - 实时画面传输：内置 Flask MJPEG 视频流路由（/video_feed），通过生成器连续返回 JPEG 帧以实现浏览器实时预览。
    - 远程监控与穿透：使用 pyngrok 建立公网隧道并生成二维码供快速访问；启动时通过外部 MQTT 客户端发布状态与访问 URL。
    - 线程化与资源管理：将视觉采集、运动决策与 Web 服务分离为独立守护线程；通过 stop_event、锁和 join 实现统一启动/优雅关闭；
      在关闭时恢复初始姿态并释放摄像头、ngrok 与 OpenCV 资源。
    - 兼容与容错：当校准文件缺失、检测失败或硬件异常时安全降级（跳过校正、延迟重试、发布错误状态），并向用户通过 TTS 提示。

创新点:
    - 视觉—控制闭环工程化：将低噪声的平滑感知、PID 微调和高层动作组结合为多层控制链路，实现在动态场景下既平稳又快速的目标跟踪与接近策略。
    - 平滑+PID 的鲁棒设计：先用 EMA 去噪再送入 PID，显著降低舵机振荡与过度校正，同时保留对突发位移的快速响应能力。
    - 精细化运动策略与安全缓冲：包含不反应区、动作冷却、前进后退缓冲、头部矩形扫描与整圈身体搜索等多级决策，兼顾跟随质量与碰撞/越界风险控制。
    - 实时远程监视与低成本穿透：将本地 MJPEG 流与 ngrok 公网隧道结合，支持快速远程视察与二维码分享，适合教学、调试与远程演示场景。
    - 面向系统集成的资源统一管理：模块封装所有硬件占用（摄像头、舵机、主控板、ngrok、Flask 线程），便于上层通过单一接口启动/停止，避免资源被多个模块并发占用导致的冲突或串口冲突。
    - 可测性与可替换性：支持在缺少部分硬件环境下用 Mock 组件进行单元测试与验证。
"""

import cv2
import time
import json
import threading
from flask import Flask, Response  # 导入Flask Web框架，用于构建视频流服务器
import numpy as np
from pyngrok import ngrok  # 导入ngrok库，用于创建公网访问的隧道
import qrcode  # 导入qrcode库，用于生成二维码

# 导入幻尔科技提供的机器人控制相关库
import hiwonder.PID as PID  # PID控制器，用于平滑舵机运动
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle
import hiwonder.ros_robot_controller_sdk as rrc  # ROS机器人控制器SDK，用于底层硬件通信
from hiwonder.Controller import Controller  # 舵机控制器
from hiwonder.CalibrationConfig import *

import mediapipe as mp  # 辅助人脸检测


# ###################################### 主控制器类封装 ######################################
class FaceTrackerController:
    """
    一个自包含的、面向对象的人脸追踪与远程监控控制器。
    该类封装了人脸追踪的所有逻辑，包括视觉处理、机器人运动决策、Web视频流服务以及ngrok公网穿透。
    通过将所有状态和参数作为实例变量，使得代码更清晰、更易于管理和复用。
    """

    def __init__(self, tts_instance):
        """
        类的构造函数，在创建FaceTrackerController实例时被调用。
        负责初始化所有必要的模块、状态变量和参数。
        :param tts_instance: 外部传入的语音合成（TTS）对象，用于语音播报。
        """
        print("  - [FaceTrack] 正在初始化人脸追踪控制器...")
        # --- 核心模块与状态 ---
        self.tts = tts_instance  # 语音合成实例
        self.is_running = False  # 追踪任务是否正在运行的标志
        self.stop_event = threading.Event()  # 用于优雅地停止所有后台线程的事件标志
        self.camera = None  # 摄像头对象
        self.move_thread = None  # 机器人运动决策线程
        self.flask_thread = None  # Flask Web服务器线程
        self.vision_thread = None  # 视觉处理线程
        self.ngrok_tunnel = None  # ngrok隧道对象

        # --- 视觉处理 ---
        # 初始化MediaPipe人脸检测模型，设置最低检测置信度为0.6
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            min_detection_confidence=0.6
        )
        self.output_frame = None  # 存储处理后待显示的视频帧
        self.lock = threading.Lock()  # 线程锁，用于安全地访问和修改output_frame

        # --- 机器人控制 ---
        self.board = rrc.Board()  # 初始化机器人主控板
        self.ctl = Controller(self.board)  # 初始化舵机控制器
        # 初始化用于头部水平和垂直运动的PID控制器，以实现平滑追踪
        self.x_pid = PID.PID(P=0.145, I=0.00, D=0.007)  # 水平方向PID
        self.y_pid = PID.PID(P=0.145, I=0.00, D=0.007)  # 垂直方向PID

        # --- 参数与阈值 (从全局变量变为实例变量，增强封装性) ---
        self.servo_data = yaml_handle.get_yaml_data(
            yaml_handle.servo_file_path
        )  # 加载舵机配置文件
        self.HEAD_V_CENTER = 1600  # 头部垂直舵机的中心位置
        self.HEAD_H_CENTER = self.servo_data["servo2"]  # 头部水平舵机的中心位置
        self.HEAD_H_RANGE = 400  # 头部水平舵机的最大转动范围
        self.HEAD_V_RANGE = 300  # 头部垂直舵机的最大转动范围
        self.x_dis, self.y_dis = (
            self.HEAD_H_CENTER,
            self.HEAD_V_CENTER,
        )  # 当前头部舵机位置

        self.is_face_detected = False  # 当前帧是否检测到人脸的标志
        self.last_body_action = ""  # 上一次执行的身体动作（如前进、后退、转身）
        self.lost_target_time = 0  # 开始丢失目标的时间戳
        self.face_area = 0  # 检测到的人脸面积

        # 行为决策相关的阈值
        self.TARGET_FACE_AREA = 30000  # 期望的人脸面积（代表合适的距离）
        self.AREA_TOLERANCE = 10000  # 面积容忍度，在此范围内机器人不前进或后退
        self.HEAD_H_TURN_THRESHOLD = (
            180  # 头部水平舵机偏离中心的阈值，超过此值则身体转向
        )
        self.HEAD_V_COMFORT_TOLERANCE = 200  # 头部垂直舵机的舒适区容忍度

        # --- 平滑与不反应区参数，用于减少机器人的抖动和过于频繁的反应 ---
        self.smoothed_centerX = 0.0  # 平滑后的人脸中心X坐标
        self.smoothed_centerY = 0.0  # 平滑后的人脸中心Y坐标
        self.POS_SMOOTHING_FACTOR = 0.5  # 坐标平滑因子（越大，响应越快但越不平滑）
        self.DEAD_ZONE_X = 20  # 水平方向的不反应区（人脸中心在此区域内头部不转动）
        self.DEAD_ZONE_Y = 20  # 垂直方向的不反应区
        self.smoothed_face_area = 0.0  # 平滑后的人脸面积
        self.AREA_SMOOTHING_FACTOR = 0.2  # 面积平滑因子
        self.last_move_decision_time = 0  # 上次做出身体移动决策的时间
        self.MOVE_COOLDOWN_PERIOD = (
            1.0  # 身体移动决策的冷却时间（秒），防止动作过于频繁
        )

        # --- 搜索参数，当丢失目标时使用 ---
        self.search_step = 1  # 头部扫描搜索的当前步骤
        self.body_turn_count = 0  # 身体已经转动的次数
        self.TURNS_FOR_A_CIRCLE = 8  # 大约转多少次可以完成一个360度的搜索

        # --- 相机校准 ---
        try:
            # 加载相机校准文件以修正图像畸变
            param_data = np.load(calibration_param_path + ".npz")
            mtx, dist = param_data["mtx_array"], param_data["dist_array"]
            newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
                mtx, dist, (640, 480), 0, (640, 480)
            )
            # 生成用于畸变校正的映射表，以提高效率
            self.mapx, self.mapy = cv2.initUndistortRectifyMap(
                mtx, dist, None, newcameramtx, (640, 480), 5
            )
        except FileNotFoundError:
            self.mapx, self.mapy = None, None
            print("  - [警告] 相机校准文件未找到")

        print("  - [FaceTrack] 控制器初始化完成")

    def _reset(self):
        """
        私有方法，用于重置所有与追踪状态相关的变量到初始值。
        在每次启动新任务时调用，确保状态是干净的。
        """
        self.x_pid.clear()
        self.y_pid.clear()
        self.x_dis, self.y_dis = self.HEAD_H_CENTER, self.HEAD_V_CENTER
        self.is_face_detected = False
        self.last_body_action = None
        self.lost_target_time = 0
        self.search_step = 1
        self.body_turn_count = 0
        self.smoothed_centerX = 0.0
        self.smoothed_centerY = 0.0
        self.smoothed_face_area = 0.0
        self.last_move_decision_time = 0
        print("  - [FaceTrack] 状态已重置")

    def _init_pose(self):
        """
        私有方法，初始化机器人的姿态，让头部回中并执行站立动作。
        """
        self.ctl.set_pwm_servo_pulse(1, self.HEAD_V_CENTER, 500)  # 头部垂直回中
        self.ctl.set_pwm_servo_pulse(2, self.HEAD_H_CENTER, 500)  # 头部水平回中
        AGC.runActionGroup("stand")  # 执行站立动作组

    # ###################################### 核心逻辑 (内部方法) ######################################

    def _move_thread_logic(self):
        """
        机器人运动决策的核心逻辑，在独立的后台线程中运行。
        该线程根据视觉线程更新的状态（如is_face_detected, x_dis, smoothed_face_area等）
        来决定机器人身体应该执行何种动作（前进、后退、转身、站立或搜索）。
        """
        d_x, d_y = 20, 20  # 头部搜索时的步进值
        while not self.stop_event.is_set():  # 循环直到收到停止信号
            if self.is_running:  # 仅在任务运行时执行决策
                if self.is_face_detected:
                    # [状态一：找到人脸的逻辑]
                    self.lost_target_time = 0  # 重置丢失目标计时器
                    self.body_turn_count = 0  # 重置身体转身计数
                    self.search_step = 1  # 重置头部搜索步骤
                    d_x, d_y = 20, 20  # 重置搜索步进值

                    # 如果距离上次身体移动的时间太短（在冷却期内），则保持站立，不做任何新动作
                    if (
                        time.time() - self.last_move_decision_time
                        < self.MOVE_COOLDOWN_PERIOD
                    ):
                        AGC.runActionGroup("stand")
                        self.last_body_action = "stand"
                        time.sleep(0.1)
                        continue  # 跳过本次循环的后续决策

                    # 如果头部为了追踪人脸而转动过大，则需要身体转向来辅助
                    if self.x_dis > self.HEAD_H_CENTER + self.HEAD_H_TURN_THRESHOLD:
                        AGC.runActionGroup("turn_left_small_step", with_stand=True)
                        self.last_body_action = "turn"
                        self.last_move_decision_time = time.time()  # 更新移动决策时间
                    elif self.x_dis < self.HEAD_H_CENTER - self.HEAD_H_TURN_THRESHOLD:
                        AGC.runActionGroup("turn_right_small_step", with_stand=True)
                        self.last_body_action = "turn"
                        self.last_move_decision_time = time.time()
                    else:
                        # 身体已对准，现在根据距离（人脸面积）调整前后位置
                        # 首先检查头部垂直位置是否在舒适区，如果不在，可能距离太近，先退后
                        is_in_comfort_zone = (
                            abs(self.y_dis - self.HEAD_V_CENTER)
                            < self.HEAD_V_COMFORT_TOLERANCE
                        )
                        if not is_in_comfort_zone:
                            AGC.runActionGroup("back", with_stand=True)
                            self.last_body_action = "backward"
                            self.last_move_decision_time = time.time()
                        else:
                            # 垂直位置合适，根据人脸面积判断远近
                            if (
                                self.smoothed_face_area
                                > self.TARGET_FACE_AREA + self.AREA_TOLERANCE
                            ):  # 人脸太大，离得太近，后退
                                AGC.runActionGroup("back", with_stand=True)
                                self.last_body_action = "backward"
                                self.last_move_decision_time = time.time()
                            elif (
                                self.smoothed_face_area
                                < self.TARGET_FACE_AREA - self.AREA_TOLERANCE
                            ):  # 人脸太小，离得太远，前进
                                AGC.runActionGroup(
                                    "go_forward_one_step", with_stand=True
                                )
                                self.last_body_action = "forward"
                                self.last_move_decision_time = time.time()
                            else:  # 距离合适，保持站立
                                AGC.runActionGroup("stand")
                                self.last_body_action = "stand"
                else:
                    # [状态二：丢失人脸的逻辑]
                    # 如果上一个动作是前进，先快速后退一步，避免碰撞
                    if self.last_body_action == "forward":
                        AGC.runActionGroup("back_fast", with_stand=True)
                        self.last_body_action = None
                        time.sleep(0.5)
                        continue

                    # 开始计时
                    if self.lost_target_time == 0:
                        self.lost_target_time = time.time()
                    # 短暂等待（0.5秒），看人脸是否会重新出现
                    if time.time() - self.lost_target_time < 0.5:
                        continue

                    # 开始搜索策略：先小范围转头搜索
                    if self.search_step < 5:
                        # 执行一个预设的矩形扫描路径
                        if self.search_step == 1:
                            self.x_dis += d_x  # 向右
                            if self.x_dis >= self.HEAD_H_CENTER + self.HEAD_H_RANGE:
                                self.x_dis = self.HEAD_H_CENTER + self.HEAD_H_RANGE
                                self.search_step = 2  # 到达右边界，下一步向下
                        elif self.search_step == 2:
                            self.y_dis += d_y  # 向下
                            if (
                                self.y_dis
                                >= self.HEAD_V_CENTER + self.HEAD_V_COMFORT_TOLERANCE
                            ):
                                self.y_dis = (
                                    self.HEAD_V_CENTER + self.HEAD_V_COMFORT_TOLERANCE
                                )
                                d_x = -d_x  # 改变水平方向
                                self.search_step = 3  # 到达下边界，下一步向左
                        elif self.search_step == 3:
                            self.x_dis += d_x  # 向左
                            if self.x_dis <= self.HEAD_H_CENTER - self.HEAD_H_RANGE:
                                self.x_dis = self.HEAD_H_CENTER - self.HEAD_H_RANGE
                                d_y = -d_y  # 改变垂直方向
                                self.search_step = 4  # 到达左边界，下一步向上
                        elif self.search_step == 4:
                            self.y_dis += d_y  # 向上
                            if (
                                self.y_dis
                                <= self.HEAD_V_CENTER - self.HEAD_V_COMFORT_TOLERANCE
                            ):
                                self.y_dis = (
                                    self.HEAD_V_CENTER - self.HEAD_V_COMFORT_TOLERANCE
                                )
                                self.search_step = 5  # 到达上边界，完成一圈扫描
                        self.ctl.set_pwm_servo_pulse(1, self.y_dis, 50)  # 执行头部转动
                        self.ctl.set_pwm_servo_pulse(2, self.x_dis, 50)
                        time.sleep(0.05)
                        continue
                    else:
                        # 头部扫描一圈没找到，开始大范围转动身体搜索
                        self.search_step = 1  # 重置头部扫描
                        d_x, d_y = 20, 20
                        self.x_dis, self.y_dis = self.HEAD_H_CENTER, self.HEAD_V_CENTER
                        self.ctl.set_pwm_servo_pulse(1, self.y_dis, 500)  # 头部回中
                        self.ctl.set_pwm_servo_pulse(2, self.x_dis, 500)
                        if (
                            self.body_turn_count < self.TURNS_FOR_A_CIRCLE
                        ):  # 如果还没转完一圈
                            AGC.runActionGroup(
                                "turn_right", 3, with_stand=True
                            )  # 向右转
                            self.body_turn_count += 1
                            time.sleep(1)
                        else:  # 转完一圈还没找到，向前走几步换个地方再找
                            AGC.runActionGroup("go_forward", 3, with_stand=True)
                            self.body_turn_count = 0  # 重置转身计数
                time.sleep(0.15)  # 每次决策循环的延时
            else:
                time.sleep(0.01)  # 任务暂停时，减少CPU占用
        print("  - [FaceTrack] 运动控制线程已结束")

    def _vision_processing_logic(self, img):
        """
        视觉处理的核心逻辑，负责处理单帧图像。
        包括人脸检测、目标筛选、坐标与面积平滑、PID头部追踪控制。
        """
        img_h, img_w = img.shape[:2]  # 获取图像尺寸
        display_image = img.copy()  # 复制一份图像用于绘制和显示

        # 如果任务已暂停，则直接将当前图像更新到输出帧并返回
        if not self.is_running:
            with self.lock:
                self.output_frame = display_image.copy()
            return

        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # MediaPipe需要RGB格式
        results = self.face_detection.process(image_rgb)  # 进行人脸检测
        found_face_in_frame = False  # 当前帧是否找到人脸的标志

        if results.detections:  # 如果检测到任何人脸
            largest_face_area, largest_bbox = 0, None
            # 遍历所有检测到的人脸，找出面积最大的那一个作为追踪目标
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                bbox = (
                    int(bboxC.xmin * img_w),
                    int(bboxC.ymin * img_h),
                    int(bboxC.width * img_w),
                    int(bboxC.height * img_h),
                )
                current_area = bbox[2] * bbox[3]
                if current_area > largest_face_area:
                    largest_face_area, largest_bbox = current_area, bbox

            if largest_bbox is not None:  # 如果找到了最大的人脸
                found_face_in_frame = True
                x, y, w, h = largest_bbox
                CenterX, CenterY = int(x + w / 2), int(y + h / 2)
                self.face_area = largest_face_area
                cv2.rectangle(
                    display_image, largest_bbox, (0, 255, 0), 2
                )  # 在图像上画出人脸框

                # [平滑坐标值逻辑]，使用指数移动平均法来平滑坐标，减少抖动
                if self.smoothed_centerX == 0:  # 第一次检测到时直接赋值
                    self.smoothed_centerX, self.smoothed_centerY = CenterX, CenterY
                else:  # 后续使用平滑公式更新
                    self.smoothed_centerX = (self.POS_SMOOTHING_FACTOR * CenterX) + (
                        (1 - self.POS_SMOOTHING_FACTOR) * self.smoothed_centerX
                    )
                    self.smoothed_centerY = (self.POS_SMOOTHING_FACTOR * CenterY) + (
                        (1 - self.POS_SMOOTHING_FACTOR) * self.smoothed_centerY
                    )

                # [平滑面积值逻辑]，同理，平滑面积值以获得更稳定的距离判断
                if self.smoothed_face_area == 0:
                    self.smoothed_face_area = self.face_area
                else:
                    self.smoothed_face_area = (
                        self.AREA_SMOOTHING_FACTOR * self.face_area
                    ) + ((1 - self.AREA_SMOOTHING_FACTOR) * self.smoothed_face_area)

        self.is_face_detected = found_face_in_frame  # 更新全局的人脸检测状态

        if self.is_face_detected:
            # [PID头部追踪逻辑]
            # 计算平滑后的中心点与画面中心的误差
            error_x = self.smoothed_centerX - img_w / 2
            error_y = self.smoothed_centerY - img_h / 2
            # 仅当误差超出不反应区时，才启动PID控制器进行调整
            if abs(error_x) > self.DEAD_ZONE_X or abs(error_y) > self.DEAD_ZONE_Y:
                self.x_pid.SetPoint = img_w / 2  # 设定目标为画面中心
                self.x_pid.update(self.smoothed_centerX)  # 更新PID控制器
                dx = int(self.x_pid.output)  # 获取PID输出的调整量
                self.x_dis += dx  # 应用调整量到舵机目标位置

                self.y_pid.SetPoint = img_h / 2
                self.y_pid.update(self.smoothed_centerY)
                dy = int(self.y_pid.output)
                self.y_dis += dy

                # 限制舵机转动在预设的范围内
                self.x_dis = max(
                    min(self.x_dis, self.HEAD_H_CENTER + self.HEAD_H_RANGE),
                    self.HEAD_H_CENTER - self.HEAD_H_RANGE,
                )
                self.y_dis = max(
                    min(self.y_dis, self.HEAD_V_CENTER + self.HEAD_V_RANGE),
                    self.HEAD_V_CENTER - self.HEAD_V_RANGE,
                )
                # 根据调整量动态计算舵机转动所需的时间，实现更平滑的变速效果
                use_time = round(max(abs(dx * 0.00025), abs(dy * 0.00025)), 5)
                self.ctl.set_pwm_servo_pulse(
                    1, self.y_dis, use_time * 1000
                )  # 发送舵机控制指令
                self.ctl.set_pwm_servo_pulse(2, self.x_dis, use_time * 1000)
                time.sleep(use_time)  # 等待舵机转动完成

        # 使用线程锁安全地更新用于Web视频流的输出帧
        with self.lock:
            self.output_frame = display_image.copy()

    def _camera_loop(self):
        """
        独立的摄像头读取线程。
        循环地从摄像头硬件读取图像，进行畸变校正，然后调用视觉处理逻辑。
        """
        self.camera = Camera.Camera()
        self.camera.camera_open()
        while not self.stop_event.is_set():
            ret, img = self.camera.read()
            if ret:
                frame = img.copy()
                if self.mapx is not None:  # 如果有校准参数，则进行畸变校正
                    frame = cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR)
                self._vision_processing_logic(frame)  # 调用主视觉处理函数
            else:
                time.sleep(0.01)
        if self.camera:
            self.camera.camera_close()  # 关闭摄像头
        print("  - [FaceTrack] 摄像头线程已结束")

    # ###################################### 公共接口与Web服务 ######################################
    def start(self, mqtt_client, status_topic):
        """
        启动人脸追踪任务的公共主入口方法。
        负责启动所有后台线程、初始化ngrok隧道并发布状态。
        :param mqtt_client: 外部传入的MQTT客户端实例，用于发布状态。
        :param status_topic: 用于发布状态的MQTT主题。
        """
        self._init_pose()
        self._reset()
        self.is_running = True
        self.stop_event.clear()

        try:
            self.tts.tts("正在启动远程监控服务，请稍候")
            # 使用ngrok创建一个从公网到本地5000端口的HTTP隧道
            self.ngrok_tunnel = ngrok.connect("5000", "http")
            public_url = self.ngrok_tunnel.public_url

            # 通过MQTT发布上线状态和公网访问URL
            status_payload = {
                "status": "online",
                "url": public_url,
                "time": time.ctime(),
            }
            mqtt_client.publish(status_topic, json.dumps(status_payload))

            print("=" * 50)
            print(f"  远程监控已启动 | URL已通过MQTT发布")
            print(f"  请扫描下方二维码或访问此网址: {public_url}")
            print("=" * 50)
            # --- 生成并打印二维码 ---
            qr = qrcode.QRCode()
            qr.add_data(public_url)  # 将公网URL添加到二维码
            qr.print_ascii(invert=True)  # 在终端以ASCII字符形式打印二维码
            self.tts.tts("监控服务已上线。")
        except Exception as e:
            print(f"  [错误] 启动ngrok失败: {e}")
            self.tts.tts("抱歉，远程服务启动失败，请检查网络和ngrok配置。")
            # 发布错误状态
            status_payload = {"status": "error", "reason": str(e), "time": time.ctime()}
            mqtt_client.publish(status_topic, json.dumps(status_payload))
            self.shutdown(
                mqtt_client, status_topic
            )  # 启动失败也需要调用shutdown进行清理
            return

        # 启动机器人运动决策线程
        self.move_thread = threading.Thread(target=self._move_thread_logic, daemon=True)
        self.move_thread.start()

        # 初始化Flask应用
        app = Flask(__name__)

        @app.route("/")
        def index():
            # 简单的HTML页面，用于嵌入视频流
            return f"""
            <html>
                <head>
                    <title>机器人实时监控</title>
                    <style>
                        body {{ font-family: sans-serif; text-align: center; background-color: #f0f0f0; }}
                        img {{ border: 2px solid #333; margin-top: 20px; max-width: 90%; height: auto; }}
                    </style>
                </head>
                <body>
                    <h1>机器人实时监控画面</h1>
                    <img src="{url_for('video_feed')}">
                </body>
            </html>
            """

        @app.route("/video_feed")
        def video_feed():
            """
            视频流路由。使用生成器函数持续地将处理后的图像帧编码为JPEG格式，
            并通过HTTP响应以"multipart/x-mixed-replace"类型发送给客户端，实现视频流效果。
            """

            def generate_frames():
                while not self.stop_event.is_set():
                    time.sleep(0.02)  # 控制帧率
                    with self.lock:  # 安全地读取输出帧
                        if self.output_frame is None:
                            continue
                        (flag, encoded_image) = cv2.imencode(".jpg", self.output_frame)
                        if not flag:
                            continue
                    # 构造HTTP multipart响应的帧部分
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + bytearray(encoded_image)
                        + b"\r\n"
                    )

            return Response(
                generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
            )

        # 启动Flask Web服务器线程
        self.flask_thread = threading.Thread(
            target=lambda: app.run(host="0.0.0.0", port=5000, debug=False), daemon=True
        )
        self.flask_thread.start()
        # 启动视觉处理线程
        self.vision_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.vision_thread.start()

    def shutdown(self, mqtt_client, status_topic):
        """
        公共方法，用于安全地停止所有线程和硬件，并发布离线状态。
        """
        if not self.is_running:
            return
        print("  - [FaceTrack] 正在关闭人脸追踪模块...")
        self.is_running = False
        self.stop_event.set()  # 设置停止事件，通知所有线程退出循环

        # 发布离线状态
        status_payload = {"status": "offline", "time": time.ctime()}
        if mqtt_client:
            mqtt_client.publish(status_topic, json.dumps(status_payload))

        # 等待所有线程安全退出
        if self.move_thread and self.move_thread.is_alive():
            self.move_thread.join(timeout=1)
        if self.vision_thread and self.vision_thread.is_alive():
            self.vision_thread.join(timeout=1)

        # 关闭ngrok隧道
        if self.ngrok_tunnel:
            ngrok.disconnect(self.ngrok_tunnel.public_url)
            print("  - [FaceTrack] ngrok通道已关闭")

        cv2.destroyAllWindows()  # 关闭可能存在的OpenCV窗口
        self._init_pose()  # 让机器人恢复初始姿态
        self.tts.tts("监控服务已关闭")
        print("  - [FaceTrack] 人脸追踪模块已安全关闭")
