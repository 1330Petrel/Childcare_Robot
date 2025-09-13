"""
简要:
    本模块实现“乌鸦喝水”故事的完整表演控制。通过摄像头感知（AprilTag 与颜色识别）寻找代表“水杯”的AprilTag和代表“石子”的颜色物块、
    PID 驱动头部追踪、动作组执行实现自主移动与 TTS 旁白，驱动机器人按剧本在真实环境中完成交互式表演。

功能:
    - 状态机驱动剧情：按序推进找杯子、接近、喝水失败、找石子、捡起、放入杯中、成功喝水与庆祝等步骤。
    - 视觉感知：使用 AprilTag 定位“水杯”，使用 LAB 颜色分割识别“石子”，并在画面上绘制调试信息。
    - 运动控制：头部 PID 平滑追踪目标，结合动作组进行转向、平移与前进等导航动作。
    - 多线程架构：导演线程驱动剧情，运动线程执行实时控制，主线程负责摄像头读取与显示。
    - 启动/关闭与安全：提供优雅的启动、异常处理与资源释放（舵机、摄像头、线程、动作组恢复）。

创新点:
    - 将视觉感知、动作库与旁白语音结合为可复用的“故事表演流水线”，提升讲故事的沉浸感。
    - 视觉—动作闭环：检测结果直接驱动 PID 与动作决策，实现真实世界中的自主导航与任务完成。
    - 高内聚低耦合设计：感知、控制与语言模块解耦，便于替换检测策略、动作库或语音模块以扩展新剧情。
"""

import sys
import cv2
import math
import time
import enum
import threading

import hiwonder.PID as PID  # PID控制器，用于平滑的头部追踪
import hiwonder.ros_robot_controller_sdk as rrc
from hiwonder.Controller import Controller
import hiwonder.apriltag as apriltag
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle  # 配置文件读写模块


# ==================================================================
# --- SECTION 1: 状态枚举与常量配置 ---
# ==================================================================
class StoryState(enum.Enum):
    """
    定义“乌鸦喝水”故事表演中的各个关键行为状态。
    使用状态机来管理机器人的复杂行为流程。
    """

    IDLE = 0  # 空闲状态，等待“导演”线程发出新指令

    # --- 第一幕：找水杯 ---
    SEARCHING_CUP = 1  # 正在转头或转身，大范围寻找水杯(AprilTag)
    APPROACHING_CUP = 2  # 已经找到水杯，正在调整姿态并向其走近
    PERFORM_DRINK_FAIL = 3  # 到达水杯前，执行“喝水失败”的固定动作

    # --- 第二幕：找石子 ---
    SEARCHING_STONE = 4  # 正在寻找石子(特定颜色的物块)
    APPROACHING_STONE = 5  # 已经找到石子，正在向其走近
    PERFORM_PICK_UP = 6  # 到达石子前，执行“捡起石子”的固定动作

    # --- 第三幕：运石子 ---
    CARRYING_TO_CUP = 7  # 带着石子，重新定位并走向水杯
    PERFORM_PLACE_STONE = 8  # 到达水杯前，执行“放下石子”的固定动作

    # --- 结局 ---
    PERFORM_DRINK_SUCCESS = 9  # 执行“成功喝到水”的固定动作
    PERFORM_CELEBRATE = 10  # 表演结束，执行庆祝动作
    FINISHED = 11  # 整个故事表演完成


# --- 视觉与移动决策常量 ---
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
CENTRE_X = IMAGE_WIDTH // 2  # 画面水平中心点
APPROACH_Y_GOAL = (
    380  # 机器人前进时，目标在画面Y轴上的理想停止位置。Y值越大，代表离得越近。
)
HEAD_H_MAX_RANGE = 400  # 头部水平扫描的最大范围（相对于初始中心位置的脉冲值）

# --- 用户可配置目标 ---
CUP_TAG_ID = 1  # 代表“水杯”的AprilTag ID
STONE_COLOR = "red"  # 代表“石子”的颜色


# ==================================================================
# --- SECTION 2: 故事主控制器 ---
# ==================================================================
class StoryController:
    """
    故事表演的主控制器类，封装了所有状态、硬件控制、视觉处理和故事流程。
    采用多线程架构：
    - 主线程：负责摄像头图像的读取和调用视觉处理。
    - 故事导演线程 (_run_story_flow)：负责根据剧本推进故事，发布指令。
    - 运动控制线程 (_motion_controller_thread)：负责根据视觉结果和导演指令，控制机器人头部和身体的运动。
    """

    def __init__(self, tts_module):
        print("正在初始化 [视觉故事] 控制器...")
        self.tts = tts_module  # 外部传入的语音合成模块实例
        self.stop_event = threading.Event()  # 用于优雅地停止所有线程的事件标志
        self.is_running = False

        # --- 核心状态变量 ---
        self.current_story_state = StoryState.IDLE  # 当前机器人所处的行为状态
        self.target_object_name = None  # 当前需要寻找的目标是 "cup" 还是 "stone"
        self.has_stone = False  # 机器人是否正“拿着”石子，用于区分行为

        # --- 视觉检测相关状态 ---
        self.is_target_detected = False  # 当前帧是否检测到目标
        self.target_coords = (-1, -1)  # 目标的屏幕坐标 (x, y)
        self.lost_target_count = 0  # 连续丢失目标的帧数计数器，用于防抖
        self.detector = apriltag.Detector(
            searchpath=apriltag._get_demo_searchpath()
        )  # 初始化AprilTag检测器

        # --- 硬件与PID控制器初始化 (部分逻辑借鉴于踢球和抓取项目) ---
        self.board = rrc.Board()
        self.ctl = Controller(self.board)
        # 初始化用于平滑头部追踪的PID控制器，P值较低以使追踪动作更柔和
        self.x_pid = PID.PID(P=0.1, I=0.00, D=0.0007)
        self.y_pid = PID.PID(P=0.1, I=0.00, D=0.0007)
        # 加载颜色阈值和舵机初始位置的配置文件
        self.lab_data = yaml_handle.get_yaml_data(yaml_handle.lab_file_path)
        self.servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)
        # 头部舵机初始位置
        self.initial_head_v = self.servo_data["servo1"]  # 垂直
        self.initial_head_h = self.servo_data["servo2"]  # 水平
        # 头部舵机当前位置
        self.head_v_pulse = self.initial_head_v
        self.head_h_pulse = self.initial_head_h

        # --- 故事剧本 ---
        # 一个列表，每一项代表故事的一个步骤，包含旁白和对应的状态
        self.story_script = [
            {
                "narration": "在一个炎热的夏天，有一只小乌鸦，他的名字叫小幻。他又热又渴，到处找水喝。",
                "state": StoryState.SEARCHING_CUP,
            },
            {
                "narration": "呀，他发现了一个水杯！我们快过去看看！",
                "state": StoryState.APPROACHING_CUP,
            },
            {
                "narration": "可是，杯子里的水太少了，它的嘴怎么也够不着。",
                "state": StoryState.PERFORM_DRINK_FAIL,
            },
            {
                "narration": "就在这时，他看到了旁边地上的小石子。一个绝妙的主意涌上了心头！",
                "state": StoryState.SEARCHING_STONE,
            },
            {
                "narration": "他要去把石子捡起来。",
                "state": StoryState.APPROACHING_STONE,
            },
            {"narration": "拿到石子了！", "state": StoryState.PERFORM_PICK_UP},
            {
                "narration": "现在，他要把石子放进杯子里。",
                "state": StoryState.CARRYING_TO_CUP,
            },
            {
                "narration": "扑通！石子放进去啦！",
                "state": StoryState.PERFORM_PLACE_STONE,
            },
            {
                "narration": "看！水位真的升高了！现在，小幻终于能喝到水了！",
                "state": StoryState.PERFORM_DRINK_SUCCESS,
            },
            {
                "narration": "喝饱水的小幻开心极了！让我们为聪明的他鼓掌！",
                "state": StoryState.PERFORM_CELEBRATE,
            },
        ]
        self.script_idx = 0

    def _reset_head_and_pid(self):
        """重置头部姿态到初始位置，并清除PID控制器的累积状态，用于切换新目标时。"""
        self.x_pid.clear()
        self.y_pid.clear()
        self.head_v_pulse = self.initial_head_v
        self.head_h_pulse = self.initial_head_h
        # 500ms内将头部舵机归中
        self.ctl.set_pwm_servo_pulse(1, self.head_v_pulse, 500)
        self.ctl.set_pwm_servo_pulse(2, self.head_h_pulse, 500)
        time.sleep(0.5)

    def _init_robot_pose(self):
        """初始化机器人整体姿态：头部归中，身体站直。"""
        self._reset_head_and_pid()
        AGC.runActionGroup("stand")

    # ########################## 视觉处理模块 ##########################
    def _get_area_max_contour(self, contours):
        """
        从一组轮廓中找出面积最大的一个。
        :param contours: 轮廓列表。
        :return: 面积最大的轮廓，如果面积小于阈值则返回None。
        """
        contour_area_temp, contour_area_max, areaMaxContour = 0, 0, None
        for c in contours:
            contour_area_temp = math.fabs(cv2.contourArea(c))
            if contour_area_temp > contour_area_max:
                contour_area_max = contour_area_temp
                if contour_area_temp > 300:  # 面积阈值，过滤掉小的噪声
                    areaMaxContour = c
        return areaMaxContour

    def _visual_processing_loop(self, frame):
        """
        统一的视觉处理函数。它在主循环中被调用，根据当前需要寻找的目标(`self.target_object_name`)，
        来选择执行AprilTag检测还是颜色检测。
        这个函数只负责“看”和更新状态，不直接控制舵机。
        :param frame: 输入的摄像头图像。
        :return: 经过绘制调试信息后的图像。
        """
        if not self.is_running or self.target_object_name is None:
            self.is_target_detected = False
            return frame

        coords = None
        # --- 根据当前目标，调用不同的视觉算法 ---
        if self.target_object_name == "cup":
            # 目标是水杯，执行AprilTag检测
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = self.detector.detect(gray, return_image=False)
            if detections:
                for detection in detections:
                    if detection.tag_id == CUP_TAG_ID:
                        coords = (int(detection.center[0]), int(detection.center[1]))
                        # 在画面上画出找到的目标中心点（绿色）
                        cv2.circle(frame, coords, 5, (0, 255, 0), -1)
                        break

        elif self.target_object_name == "stone":
            # 目标是石子，执行颜色检测
            frame_lab = cv2.cvtColor(
                frame, cv2.COLOR_BGR2LAB
            )  # 转换到LAB颜色空间，对光照变化不敏感
            if STONE_COLOR in self.lab_data:
                lab_range = self.lab_data[STONE_COLOR]
                # 根据配置文件中的阈值生成二值化掩码
                mask = cv2.inRange(
                    frame_lab, tuple(lab_range["min"]), tuple(lab_range["max"])
                )
                # 形态学操作，去噪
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
                max_contour = self._get_area_max_contour(contours)
                if max_contour is not None:
                    (cx, cy), _ = cv2.minEnclosingCircle(max_contour)
                    coords = (int(cx), int(cy))
                    # 在画面上画出找到的目标中心点（红色）
                    cv2.circle(frame, coords, 5, (0, 0, 255), -1)

        # --- 更新全局状态变量，供运动线程使用 ---
        if coords:
            self.is_target_detected = True
            self.target_coords = coords
            self.lost_target_count = 0  # 重置丢失计数器
        else:
            self.lost_target_count += 1
            if self.lost_target_count > 30:  # 连续丢失超过约1秒，才确认目标丢失
                self.is_target_detected = False

        return frame

    # ########################## 运动控制/状态机 ##########################
    def _motion_controller_thread(self):
        """
        机器人身体和头部运动决策的主线程。这是一个独立的循环，持续根据状态做出反应。
        """
        scan_direction = 1  # 头部扫描方向，1为右，-1为左

        while not self.stop_event.is_set():
            if not self.is_running or self.current_story_state == StoryState.IDLE:
                time.sleep(0.1)  # 空闲时降低CPU占用
                continue

            # --- 核心决策逻辑 ---
            if self.is_target_detected:
                # 如果视觉线程找到了目标
                tx, ty = self.target_coords

                # 只要是处于“正在接近”的状态，就始终用PID让头部追踪目标
                if self.current_story_state in [
                    StoryState.APPROACHING_CUP,
                    StoryState.APPROACHING_STONE,
                    StoryState.CARRYING_TO_CUP,
                ]:
                    # --- 1. 头部PID追踪 ---
                    self.x_pid.SetPoint = CENTRE_X  # PID的目标是让目标位于画面中心
                    self.x_pid.update(tx)
                    dx = self.x_pid.output  # 计算出舵机需要调整的量
                    self.head_h_pulse += dx
                    self.head_h_pulse = max(
                        100, min(900, self.head_h_pulse)
                    )  # 舵机脉冲值限位保护
                    self.ctl.set_pwm_servo_pulse(
                        2, int(self.head_h_pulse), 20
                    )  # 20ms内完成调整，实现平滑追踪

                    # --- 2. 身体导航 ---
                    # 判断是否已到达预定位置
                    if ty < APPROACH_Y_GOAL:
                        # 还没到，继续前进
                        x_offset = tx - CENTRE_X  # 计算目标与画面中心的水平偏差
                        # 决策优先级：1. 头部转动过大 -> 身体转向； 2. 水平偏差过大 -> 平移； 3. 都很好 -> 前进
                        if abs(self.head_h_pulse - self.initial_head_h) > 150:
                            # 如果头部为了追踪目标而转动角度过大，说明身体方向偏了，优先转动身体来对准
                            action = (
                                "turn_left_small_step"
                                if self.head_h_pulse > self.initial_head_h
                                else "turn_right_small_step"
                            )
                            AGC.runActionGroup(action)
                        elif x_offset > 60:
                            AGC.runActionGroup("right_move")  # 目标偏右，向右平移
                        elif x_offset < -60:
                            AGC.runActionGroup("left_move")  # 目标偏左，向左平移
                        else:
                            AGC.runActionGroup("go_forward_one_step")  # 对准了，向前走
                    else:
                        # 到达目标！
                        print(f"已到达 {self.target_object_name} 前方。")
                        # 将状态设为空闲，这是给“导演”线程的信号，表示本阶段的导航任务已完成
                        self.current_story_state = StoryState.IDLE

            else:  # 如果没找到目标
                # 只有在专门的“搜索”状态下，才执行扫描动作
                if self.current_story_state in [
                    StoryState.SEARCHING_CUP,
                    StoryState.SEARCHING_STONE,
                    StoryState.CARRYING_TO_CUP,
                ]:
                    self.head_h_pulse += 15 * scan_direction  # 左右转动头部
                    # 如果转到边界，则反向
                    if (
                        self.head_h_pulse >= self.initial_head_h + HEAD_H_MAX_RANGE
                        or self.head_h_pulse <= self.initial_head_h - HEAD_H_MAX_RANGE
                    ):
                        scan_direction *= -1
                        # 如果用头扫了一圈还没找到，就转动身体扩大搜索范围
                        print("头部扫描未发现，转动身体...")
                        AGC.runActionGroup("turn_left")

                    self.ctl.set_pwm_servo_pulse(2, int(self.head_h_pulse), 100)

            time.sleep(0.1)
        print("运动控制线程已停止。")

    # ########################## 故事导演线程 ##########################
    def _run_story_flow(self):
        """
        故事导演线程，负责根据固定的剧本驱动整个故事流程。
        它像一个导演，按顺序发出指令（设置状态），并等待演员（运动线程）完成表演。
        """
        self._init_robot_pose()
        self.tts.tts("大家好，我是小幻，今天我给大家表演《乌鸦喝水》。")

        for step in self.story_script:
            if self.stop_event.is_set():
                break  # 如果收到停止信号，立刻中断表演

            # 1. 播报当前步骤的旁白
            self.tts.tts(step["narration"])

            next_state = step["state"]

            # 2. 根据剧本设置状态机的目标，并等待该阶段任务完成

            # --- 处理需要视觉导航的状态 ---
            if next_state in [StoryState.SEARCHING_CUP, StoryState.APPROACHING_CUP]:
                self._reset_head_and_pid()
                self.target_object_name = "cup"
                self.current_story_state = StoryState.SEARCHING_CUP
                # 等待运动线程找到目标，一旦找到，它会自动切换到APPROACHING
                # 这里导演线程只需要等待“到达”信号，即current_story_state变回IDLE
                while (
                    self.current_story_state != StoryState.IDLE
                    and not self.stop_event.is_set()
                ):
                    time.sleep(0.5)

            elif next_state in [
                StoryState.SEARCHING_STONE,
                StoryState.APPROACHING_STONE,
            ]:
                self._reset_head_and_pid()
                self.target_object_name = "stone"
                self.current_story_state = StoryState.SEARCHING_STONE
                while (
                    self.current_story_state != StoryState.IDLE
                    and not self.stop_event.is_set()
                ):
                    time.sleep(0.5)

            elif next_state == StoryState.CARRYING_TO_CUP:
                self._reset_head_and_pid()
                self.target_object_name = "cup"  # 目标切换回水杯
                self.current_story_state = (
                    StoryState.SEARCHING_CUP
                )  # 开始新一轮的寻找和接近
                while (
                    self.current_story_state != StoryState.IDLE
                    and not self.stop_event.is_set()
                ):
                    time.sleep(0.5)

            # --- 处理纯粹的动作表演状态 ---
            elif next_state == StoryState.PERFORM_DRINK_FAIL:
                AGC.runActionGroup("squat_drink_fail")
                time.sleep(1)
            elif next_state == StoryState.PERFORM_PICK_UP:
                AGC.runActionGroup("pick_up_new")
                time.sleep(2)
                self.has_stone = True
            elif next_state == StoryState.PERFORM_PLACE_STONE:
                AGC.runActionGroup("place_on")
                time.sleep(2)
                self.has_stone = False
            elif next_state == StoryState.PERFORM_DRINK_SUCCESS:
                AGC.runActionGroup("squat_drink_success")
                time.sleep(2)
            elif next_state == StoryState.PERFORM_CELEBRATE:
                AGC.runActionGroup("wave")
                time.sleep(2)

            print(f"幕 <{step['state'].name}> 表演完成。")
            time.sleep(1)

        # 所有剧本步骤完成后
        self.current_story_state = StoryState.FINISHED
        if not self.stop_event.is_set():
            self.tts.tts("我的表演结束了，谢谢大家！")
        self.shutdown()  # 自动关闭

    # ########################## 公共接口方法 ##########################
    def start(self, camera):
        """
        启动故事表演任务的公共主入口。
        :param camera: 外部已初始化的摄像头对象。
        """
        self.is_running = True
        self.stop_event.clear()
        self.camera = camera

        # 启动后台的运动控制和故事导演线程
        self.motion_thread = threading.Thread(
            target=self._motion_controller_thread, daemon=True
        )
        self.story_thread = threading.Thread(target=self._run_story_flow, daemon=True)
        self.motion_thread.start()
        self.story_thread.start()

        print("程序启动，开始视觉故事表演...")
        # 主线程进入主循环，只负责读取和处理视觉图像
        while (
            self.is_running
            and not self.stop_event.is_set()
            and self.current_story_state != StoryState.FINISHED
        ):
            ret, img = self.camera.read()
            if ret:
                frame = img.copy()
                # 在这里可以加入畸变矫正逻辑
                processed_frame = self._visual_processing_loop(frame)
                cv2.imshow("Story Vision", processed_frame)  # 显示带有调试信息的画面
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.stop_event.set()
                    break
            else:
                time.sleep(0.01)

    def shutdown(self):
        """安全地停止所有线程和硬件，并让机器人恢复站立姿态。"""
        if not self.is_running:
            return
        print("正在关闭故事表演模块...")
        self.is_running = False
        self.stop_event.set()  # 通知所有线程退出循环

        # 等待子线程安全结束
        if hasattr(self, "motion_thread") and self.motion_thread.is_alive():
            self.motion_thread.join(timeout=1)
        if hasattr(self, "story_thread") and self.story_thread.is_alive():
            self.story_thread.join(timeout=1)

        AGC.runActionGroup("stand_slow")  # 缓慢站好
        print("故事表演模块已安全关闭")


# ==================================================================
# --- SECTION 3: 模块独立运行入口 (方便单独测试) ---
# ==================================================================
if __name__ == "__main__":
    # --- 模拟一个TTS类，方便在没有真实语音服务的环境下进行逻辑测试 ---
    class MockTTS:
        def tts(self, text):
            # 将语音内容直接打印到控制台
            print(f"[模拟语音]: {text}")

    # --- 初始化摄像头 ---
    camera = cv2.VideoCapture(-1)
    if not camera.isOpened():
        print("错误：无法打开摄像头")
        sys.exit()

    # --- 启动表演 ---
    story_controller = StoryController(MockTTS())
    try:
        story_controller.start(camera)
    except KeyboardInterrupt:
        # 捕获Ctrl+C中断
        print("接收到手动退出指令...")
    finally:
        # 确保无论如何都能执行清理工作
        story_controller.shutdown()
        camera.release()
        cv2.destroyAllWindows()
        print("程序已结束")
