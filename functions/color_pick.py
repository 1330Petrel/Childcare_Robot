# 基于“身体对准，头部扫描”策略，寻找并抓取指定颜色的物块。
# 视觉处理与运动控制分离在两个线程中，以提高响应速度和运行效率。

import sys
import cv2  # OpenCV库，用于图像处理和计算机视觉
import math
import time
import threading  # 多线程库，用于将视觉处理和运动控制分离
import numpy as np
import hiwonder.ros_robot_controller_sdk as rrc  # ROS控制器SDK
from hiwonder.Controller import Controller  # 舵机控制器
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle  # 用于读取YAML配置文件

# ==================================================================
# --- 用户配置区 ---
# 在这里修改参数以适应不同的任务需求
# ==================================================================
TARGET_COLOR = "red"  # 设置你想要机器人追踪的颜色 ('red', 'green', 'blue')
IMAGE_WIDTH = 640  # 图像处理时缩放到的宽度
IMAGE_HEIGHT = 480  # 图像处理时缩放到的高度
CENTRE_X = IMAGE_WIDTH // 2  # 图像的水平中心点
APPROACH_Y_GOAL = 380  # 机器人前进的目标位置（在画面中的Y坐标）。Y值越大，代表物块在画面下方，机器人离得越近。
# ==================================================================

# --- 全局状态变量 ---
# 这些变量用于在视觉线程和运动线程之间传递信息。
# 视觉线程（主线程）负责更新这些值，运动线程负责读取这些值来做决策。
block_detected = False  # 是否检测到目标物块的标志
objective_x = -1  # 目标物块在画面中的X坐标
objective_y = -1  # 目标物块在画面中的Y坐标
task_completed = False  # 任务是否完成的标志，用于通知所有线程结束

# --- 硬件与数据初始化 ---
board = rrc.Board()  # 初始化机器人主控板
ctl = Controller(board)  # 初始化舵机控制器
lab_data = yaml_handle.get_yaml_data(
    yaml_handle.lab_file_path
)  # 从配置文件加载颜色在LAB空间的阈值数据
servo_data = yaml_handle.get_yaml_data(
    yaml_handle.servo_file_path
)  # 从配置文件加载舵机初始位置
initial_servo1 = servo_data.get("servo1", 500)  # 头部上下摆动舵机（1号）的初始位置
initial_servo2 = servo_data.get("servo2", 500)  # 头部左右转动舵机（2号）的初始位置

# 定义用于在屏幕上绘制不同颜色框的RGB值
range_rgb = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
}

# --- 核心功能函数 ---


def _get_area_max_contour(contours):
    """
    函数功能：从一个轮廓列表中找出面积最大的那个轮廓。
    这用于在找到多个色块时，只关注最大的那个，通常是我们的目标物块。
    :param contours: OpenCV findContours函数返回的轮廓列表。
    :return: 面积最大的轮廓，如果没有找到满足面积阈值的轮廓则返回None。
    """
    contour_area_temp, contour_area_max, areaMaxContour = 0, 0, None
    for c in contours:  # 遍历所有轮廓
        contour_area_temp = math.fabs(cv2.contourArea(c))  # 计算当前轮廓的面积
        if contour_area_temp > contour_area_max:
            contour_area_max = contour_area_temp
            # 面积阈值判断：只有当面积大于300时，才认为是有效的目标，以过滤掉微小的颜色噪点
            if contour_area_temp > 300:
                areaMaxContour = c
    return areaMaxContour


def init_robot_pose():
    """
    函数功能：初始化机器人的姿态。
    - 将头部舵机转到正中央的初始位置。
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
    它包含了一个“状态迟滞”功能：当目标短暂丢失时，机器人会原地等待而不是立即开始扫描，
    这大大增强了运动的稳定性和流畅性。
    """
    global task_completed, block_detected, objective_x, objective_y

    # 用于头部扫描的状态变量
    servo2_scan = initial_servo2  # 当前头部左右舵机的位置
    scan_direction = 1  # 扫描方向，1表示向右，-1表示向左

    # 新增：目标丢失计数器，用于实现“状态迟滞”
    lost_counter = 0

    print("运动控制线程已启动。")

    while not task_completed:  # 只要任务未完成，就一直循环
        if block_detected:
            # --- 状态1: 找到目标，开始导航靠近 ---

            # 核心逻辑：只要在这一帧看到了目标，就立即清零丢失计数器
            lost_counter = 0

            # 1. 判断是否已到达预设的抓取位置
            # 如果目标的Y坐标大于等于设定的阈值，说明机器人已经离得足够近
            if objective_y >= APPROACH_Y_GOAL:
                print("已到达目标位置！执行抓取。")
                AGC.runActionGroup("stand")  # 在抓取前先站稳
                board.set_buzzer(1)
                time.sleep(0.1)
                board.set_buzzer(0)  # 蜂鸣器提示
                AGC.runActionGroup("pick_up_new")  # 执行专门设计的抓取动作组
                task_completed = True  # 设置任务完成标志，所有线程将退出
                continue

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
                if objective_y < APPROACH_Y_GOAL - 150:
                    AGC.runActionGroup("go_forward")
                # 如果已经比较近了，根据X轴的细微偏差进行平移，以精确对准
                elif x_offset > 35:  # 目标偏右，向右平移
                    AGC.runActionGroup("right_move")
                elif x_offset < -35:  # 目标偏左，向左平移
                    AGC.runActionGroup("left_move")
                else:  # 方向和位置都很好，向前走一小步，更精确地靠近
                    AGC.runActionGroup("go_forward_one_step")

            # 每次身体移动时，都尝试让头部尽量回中，以保持最佳视野
            ctl.set_pwm_servo_pulse(1, initial_servo1, 300)
            ctl.set_pwm_servo_pulse(2, initial_servo2, 300)
            time.sleep(0.5)  # 等待动作组执行完毕，避免动作指令冲突

        else:
            # --- 状态2: 未找到目标 ---

            # 丢失计数器加1
            lost_counter += 1

            # 核心逻辑：只有当连续丢失目标超过5个循环周期（约0.5秒）后，才确认目标是真的丢失了，并开始扫描
            if lost_counter > 5:
                # --- 子状态: 确认丢失，开始转头扫描 ---
                servo2_scan += 20 * scan_direction  # 根据扫描方向转动舵机
                # 如果转到扫描范围的边界，就改变扫描方向
                if (
                    servo2_scan >= initial_servo2 + 400
                    or servo2_scan <= initial_servo2 - 400
                ):
                    scan_direction *= -1

                # 限制舵机转动范围，防止损坏
                servo2_scan = max(100, min(900, servo2_scan))
                ctl.set_pwm_servo_pulse(2, servo2_scan, 100)

            # 如果只是短暂丢失（lost_counter <= 5），则什么都不做，原地等待
            # 这可以有效防止因摄像头偶尔的识别失败（例如反光、遮挡）导致的机器人头部不必要地乱转
            time.sleep(0.1)  # 无论是否扫描，都加入短暂延时，控制线程循环频率

    print("运动控制线程已停止。")


def color_block_detect(img):
    """
    在单帧图像中检测指定颜色的物块。
    - 如果找到，就更新全局变量（block_detected, objective_x, objective_y）。
    - 同时，它还会在图像上绘制检测结果（圆、文字），方便在屏幕上观察和调试。
    """
    global block_detected, objective_x, objective_y

    # --- 图像预处理 ---
    img_h, img_w = img.shape[:2]
    # 统一图像尺寸，方便后续处理
    frame_resized = cv2.resize(
        img, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_NEAREST
    )
    # 高斯模糊，去除图像噪声
    frame_gb = cv2.GaussianBlur(frame_resized, (3, 3), 3)
    # 将图像从BGR颜色空间转换到LAB颜色空间。LAB对光照变化不敏感，颜色识别更稳定。
    frame_lab = cv2.cvtColor(frame_gb, cv2.COLOR_BGR2LAB)

    found_target_in_frame = False  # 标记在当前帧是否找到了目标
    if TARGET_COLOR in lab_data:
        # --- 颜色阈值分割 ---
        # 从加载的配置中获取目标颜色的LAB阈值范围
        lab_range = lab_data[TARGET_COLOR]
        # 根据阈值生成一个二值化图像（mask），目标颜色区域为白色，其他为黑色
        mask = cv2.inRange(frame_lab, tuple(lab_range["min"]), tuple(lab_range["max"]))
        # --- 形态学操作 ---
        # 腐蚀操作：去除小的白色噪点
        eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        # 膨胀操作：恢复因腐蚀而缩小的目标区域，并填充内部空洞
        dilated = cv2.dilate(eroded, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        # --- 轮廓查找 ---
        # 在处理后的二值图中查找所有物体的轮廓
        contours = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
            -2
        ]
        # 从找到的轮廓中选出面积最大的一个
        max_contour = _get_area_max_contour(contours)

        if max_contour is not None:
            # 如果找到了有效的物块，就更新全局状态变量
            block_detected = True
            found_target_in_frame = True
            # 计算最大轮廓的最小外接圆，获取其中心点(cx, cy)和半径
            (cx, cy), radius = cv2.minEnclosingCircle(max_contour)
            objective_x = int(cx)  # 更新目标X坐标
            objective_y = int(cy)  # 更新目标Y坐标

            # --- 在画面上绘制调试信息 ---
            cv2.circle(
                frame_resized,
                (objective_x, objective_y),
                int(radius),
                range_rgb[TARGET_COLOR],
                2,
            )
            cv2.putText(
                frame_resized,
                TARGET_COLOR,
                (objective_x - 20, objective_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                range_rgb[TARGET_COLOR],
                2,
            )

    # 如果在这一帧画面里没有找到任何目标，就重置全局变量
    # 这会告诉运动线程“目标已丢失”，从而触发丢失计数和扫描行为
    if not found_target_in_frame:
        block_detected = False
        objective_x = -1
        objective_y = -1

    return frame_resized  # 返回绘制了调试信息的图像


# --- 主程序入口 ---
if __name__ == "__main__":
    # --- 加载相机校准参数 ---
    # 校准可以修正由摄像头镜片引起的图像畸变，让定位更准确
    try:
        from hiwonder.CalibrationConfig import *

        param_data = np.load(calibration_param_path + ".npz")
        mtx, dist = param_data["mtx_array"], param_data["dist_array"]
        newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
            mtx, dist, (IMAGE_WIDTH, IMAGE_HEIGHT), 0, (IMAGE_WIDTH, IMAGE_HEIGHT)
        )
        mapx, mapy = cv2.initUndistortRectifyMap(
            mtx, dist, None, newcameramtx, (IMAGE_WIDTH, IMAGE_HEIGHT), 5
        )
        use_calibration = True
        print("相机校准参数加载成功")
    except FileNotFoundError:
        print("警告：未找到相机校准文件，将不使用畸变矫正")
        use_calibration = False

    # --- 初始化摄像头 ---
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

    print(f"程序启动，开始寻找颜色为 '{TARGET_COLOR}' 的物块...")
    # --- 主循环（负责视觉处理） ---
    while not task_completed:
        ret, img = camera.read()  # 从摄像头读取一帧图像
        if ret:
            frame = img.copy()
            # 如果加载了校准参数，就对图像进行畸变矫正
            if use_calibration:
                frame = cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR)

            # 核心处理：调用颜色检测函数，寻找物块并更新全局变量
            processed_frame = color_block_detect(frame)

            # 将处理后的画面显示在屏幕上
            cv2.imshow("Color Block Tracking", processed_frame)

            # 检测键盘输入，按 'q' 或 'ESC' 键可手动退出程序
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
