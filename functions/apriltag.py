# 自主寻找指定的AprilTag视觉标签，并控制机器人移动到该标签的面前。

import sys
import cv2  # OpenCV库，用于图像处理和计算机视觉
import math
import time
import threading  # 多线程库，用于将视觉处理和运动控制分离到不同线程中，提高效率
import numpy as np
import hiwonder.ros_robot_controller_sdk as rrc  # ROS控制器SDK
from hiwonder.Controller import Controller  # 舵机控制器
import hiwonder.apriltag as apriltag
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle  # 用于读取配置文件

# ==================================================================
# --- 用户配置区 ---
# 在这里修改参数以适应不同的任务需求
# ==================================================================
TARGET_TAG_ID = 1  # 设置你想要机器人追踪的AprilTag的ID号
CENTRE_X = 320  # 摄像头画面的水平中心点（X轴），通常为分辨率宽度的一半
APPROACH_Y_GOAL = 380  # 机器人前进的目标位置（在画面中的Y坐标）。Y值越大，代表AprilTag在画面下方，机器人离得越近。
# ==================================================================

# --- 全局状态变量 ---
# 这些变量用于在视觉线程和运动线程之间传递信息。
# 视觉线程（主线程）负责更新这些值，运动线程负责读取这些值来做决策。
tag_id = None  # 当前检测到的目标AprilTag的ID
objective_x = -1  # 目标在画面中的X坐标
objective_y = -1  # 目标在画面中的Y坐标
task_completed = False  # 任务是否完成的标志，用于通知所有线程结束

# --- 硬件初始化 ---
board = rrc.Board()  # 初始化机器人主控板
ctl = Controller(board)  # 初始化舵机控制器
servo_data = yaml_handle.get_yaml_data(
    yaml_handle.servo_file_path
)  # 从配置文件加载舵机初始位置
initial_servo1 = servo_data["servo1"]  # 头部上下摆动舵机（1号）的初始位置
initial_servo2 = servo_data["servo2"]  # 头部左右转动舵机（2号）的初始位置

# --- 核心功能函数 ---


def init_robot_pose():
    """
    函数功能：初始化机器人的姿态。
    - 将头部舵机转到正中央的位置。
    - 执行站立动作组，确保身体姿态标准。
    """
    print("正在初始化机器人姿态...")
    # 控制1号和2号舵机在1秒内回到初始位置
    ctl.set_pwm_servo_pulse(1, initial_servo1, 1000)
    ctl.set_pwm_servo_pulse(2, initial_servo2, 1000)
    # 调用'stand'动作组让机器人站好
    AGC.runActionGroup("stand")
    time.sleep(1)  # 等待1秒确保姿态稳定


def motion_controller_thread():
    """
    独立的机器人运动决策线程。
    该线程是一个循环，根据全局变量中的目标信息，决定机器人下一步的动作。
    - 如果找到目标，则根据目标位置进行导航，逐步靠近。
    - 如果丢失目标，则转动头部进行扫描，尝试重新找到目标。
    """
    global task_completed, tag_id, objective_x, objective_y

    # 用于头部扫描的状态变量
    servo2 = initial_servo2  # 当前头部左右舵机的位置
    scan_direction = 1  # 扫描方向，1表示向右，-1表示向左

    print("运动控制线程已启动")

    # 只要任务未完成，就一直循环
    while not task_completed:
        # 检查视觉线程是否找到了我们的目标AprilTag
        if tag_id == TARGET_TAG_ID:
            # --- 状态1: 找到目标，开始导航靠近 ---

            # 1. 判断是否到达目标位置
            # 如果目标的Y坐标大于等于设定的阈值，说明机器人已经离得足够近
            if objective_y >= APPROACH_Y_GOAL:
                print("已到达目标位置！任务完成")
                board.set_buzzer(1)  # 蜂鸣器响一下作为提示
                time.sleep(0.1)
                board.set_buzzer(0)
                AGC.runActionGroup("stand")  # 站稳
                AGC.runActionGroup("place_on")  # 执行一个放置动作（示例）
                task_completed = True  # 设置任务完成标志，所有线程将根据此标志退出
                continue  # 结束本次循环

            # 2. 调整身体方向，使机器人正对目标
            # 计算目标X坐标与画面中心的偏差
            x_offset = objective_x - CENTRE_X
            if x_offset > 60:  # 偏差较大，目标在右侧，机器人需要向右转
                AGC.runActionGroup("turn_right_small_step")
            elif x_offset < -60:  # 偏差较大，目标在左侧，机器人需要向左转
                AGC.runActionGroup("turn_left_small_step")

            # 3. 方向基本对准后，开始前进或进行微调
            else:
                # 如果还离得很远，就大步前进
                if objective_y < APPROACH_Y_GOAL - 100:
                    AGC.runActionGroup("go_forward")
                # 如果已经比较近了，根据X轴的细微偏差进行平移
                elif x_offset > 30:  # 目标偏右，向右平移
                    AGC.runActionGroup("right_move")
                elif x_offset < -30:  # 目标偏左，向左平移
                    AGC.runActionGroup("left_move")
                else:  # 方向和位置都很好，向前走一小步，更精确地靠近
                    AGC.runActionGroup("go_forward_one_step")

            # 每次身体移动时，都尝试让头部尽量回中，以保持最佳视野
            ctl.set_pwm_servo_pulse(1, initial_servo1, 300)
            ctl.set_pwm_servo_pulse(2, initial_servo2, 300)
            time.sleep(0.5)  # 等待动作组执行完毕，避免动作指令冲突

        else:
            # --- 状态2: 未找到目标，转动头部进行扫描 ---
            servo2 += 20 * scan_direction  # 根据扫描方向转动舵机
            # 如果转到扫描范围的边界，就改变扫描方向
            if servo2 >= initial_servo2 + 400 or servo2 <= initial_servo2 - 400:
                scan_direction *= -1

            # 执行舵机转动
            ctl.set_pwm_servo_pulse(2, servo2, 200)
            time.sleep(0.1)  # 短暂延时，让扫描平滑进行

    print("运动控制线程已停止。")


def apriltag_detect(img, detector):
    """
    在单帧图像中检测AprilTag。
    - 如果找到我们指定ID的AprilTag，就更新全局变量（tag_id, objective_x, objective_y）。
    - 同时，它还会在图像上绘制检测结果（框、中心点、ID），方便在屏幕上观察和调试。
    """
    global tag_id, objective_x, objective_y

    # 将彩色图像转换为灰度图像，AprilTag检测需要灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 调用检测器进行检测
    detections = detector.detect(gray, return_image=False)

    found_target_in_frame = False  # 标记在当前帧是否找到了目标
    if len(detections) != 0:
        for detection in detections:
            # 检查检测到的标签ID是否是我们想要的目标ID
            if detection.tag_id == TARGET_TAG_ID:
                # 更新全局变量，这些信息将由运动线程使用
                tag_id = detection.tag_id
                objective_x = int(detection.center[0])
                objective_y = int(detection.center[1])
                found_target_in_frame = True

                # --- 在画面上绘制结果，用于调试 ---
                # 获取标签的四个角点
                corners = np.int0(detection.corners)
                # 绘制绿色的轮廓
                cv2.drawContours(img, [corners], -1, (0, 255, 0), 2)
                # 在中心点绘制一个红色的圆
                cv2.circle(img, (objective_x, objective_y), 5, (0, 0, 255), -1)
                # 在标签上方显示ID号
                cv2.putText(
                    img,
                    f"ID: {tag_id}",
                    (objective_x, objective_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                break  # 找到目标后，无需再检查当前帧的其他标签

    # 如果在这一帧画面里没有找到目标，就重置全局变量
    # 这会告诉运动线程“目标已丢失”，从而触发扫描行为
    if not found_target_in_frame:
        tag_id = None
        objective_x = -1
        objective_y = -1

    return img  # 返回绘制了调试信息的图像


# --- 主程序入口 ---
# 当直接运行此脚本时，以下代码将被执行
if __name__ == "__main__":
    # --- 加载相机校准参数 ---
    # 校准可以修正由摄像头镜片引起的图像畸变，让定位更准确
    from hiwonder.CalibrationConfig import *

    param_data = np.load(calibration_param_path + ".npz")
    # 获取相机内参矩阵和畸变系数
    mtx, dist = param_data["mtx_array"], param_data["dist_array"]
    newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
        mtx, dist, (640, 480), 0, (640, 480)
    )
    # 生成用于畸变校正的映射表，提高效率
    mapx, mapy = cv2.initUndistortRectifyMap(
        mtx, dist, None, newcameramtx, (640, 480), 5
    )

    # --- 初始化AprilTag检测器和摄像头 ---
    detector = apriltag.Detector(searchpath=apriltag._get_demo_searchpath())
    camera = cv2.VideoCapture(-1)  # 打开默认的摄像头
    if not camera.isOpened():
        print("错误：无法打开摄像头")
        sys.exit()

    # --- 启动机器人 ---
    init_robot_pose()

    # 在后台启动独立的运动控制线程
    # 设置为守护线程（daemon=True），这样主线程结束时该线程会自动退出
    motion_thread = threading.Thread(target=motion_controller_thread, daemon=True)
    motion_thread.start()

    print("程序启动，开始寻找AprilTag...")
    # --- 主循环（负责视觉处理） ---
    # 只要任务未完成，就不断地读取和处理摄像头画面
    while not task_completed:
        ret, img = camera.read()  # 从摄像头读取一帧图像
        if ret:
            # 步骤1: 对原始图像进行畸变矫正
            frame = cv2.remap(img.copy(), mapx, mapy, cv2.INTER_LINEAR)

            # 步骤2: 在矫正后的图像中寻找AprilTag并更新全局变量
            processed_frame = apriltag_detect(frame, detector)

            # 步骤3: 显示处理后的画面，方便观察机器人状态
            cv2.imshow("AprilTag Tracking", processed_frame)

            # 步骤4: 检测键盘输入，按 'q' 或 'ESC' 键可手动退出程序
            key = cv2.waitKey(1)
            if key == 27 or key == ord("q"):
                print("接收到手动退出指令")
                task_completed = True  # 设置任务完成标志，通知运动线程停止
                break
        else:
            time.sleep(0.01)  # 读取失败时，稍作等待

    # --- 清理收尾工作 ---
    print("正在清理资源...")
    motion_thread.join(timeout=1)  # 等待运动线程安全退出（最多等待1秒）
    camera.release()  # 释放摄像头资源
    cv2.destroyAllWindows()  # 关闭所有OpenCV创建的窗口
    print("程序已结束")
