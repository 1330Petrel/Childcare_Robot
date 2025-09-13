"""
简要:
    面向工程化部署的人脸追踪模块。基于摄像头与 MediaPipe 人脸检测，结合坐标与面积的平滑滤波、PID 舵机控制、
    精细运动决策与动作组闭环，实现稳定的头部追踪与目标搜索；同时内置 Flask MJPEG 实时画面回传，便于远程监视与调试。
提示: 此为未合并到主程序的独立函数，完整版在 app/modules/face_track.py
"""

import cv2
import time
import threading
from flask import Flask, Response
import numpy as np

import hiwonder.PID as PID
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle
import hiwonder.ros_robot_controller_sdk as rrc
from hiwonder.Controller import Controller
from hiwonder.CalibrationConfig import *

import mediapipe as mp

# ################################# 视频流与全局变量 ###################################
output_frame = None
lock = threading.Lock()
app = Flask(__name__)
face_detection = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.6)
# #####################################################################################

# ################################# 机器人与控制参数 ###################################
# --- 核心状态变量 ---
__isRunning = False
IS_FACE_DETECTED = False  # 是否检测到人脸的标志
LAST_BODY_ACTION = None  # 记录上一次的身体动作，用于丢失目标后的恢复
lost_target_time = 0  # 丢失目标时的时间戳

# --- PID控制器 ---
x_pid = PID.PID(P=0.145, I=0.00, D=0.007)
y_pid = PID.PID(P=0.145, I=0.00, D=0.007)

# --- 舵机与位置参数 ---
servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)
CENTER_X = 320  # 画面水平中心
# 头部舵机中心位置与活动范围
HEAD_V_CENTER = 1600
HEAD_H_CENTER = servo_data["servo2"]
HEAD_H_RANGE = 400
HEAD_V_RANGE = 300
# 头部舵机当前脉冲值
x_dis, y_dis = HEAD_H_CENTER, HEAD_V_CENTER

# --- 决策阈值 ---
# 人脸坐标与面积
CenterX, CenterY, face_area = 0, 0, 0
# 目标人脸面积 (值越大，机器人会离人越近)
TARGET_FACE_AREA = 30000
# 人脸面积容忍度
AREA_TOLERANCE = 10000
# 头部水平舵机触发身体转向的阈值
HEAD_H_TURN_THRESHOLD = 180
# 头部垂直舵机“舒适区”的容忍度 (超出此范围则认为角度过大)
HEAD_V_COMFORT_TOLERANCE = 200

# --- 头部追踪平滑与不反应区参数 ---
smoothed_centerX = 0.0  # 平滑后的X坐标
smoothed_centerY = 0.0  # 平滑后的Y坐标
POS_SMOOTHING_FACTOR = 0.5  # 坐标平滑系数 (比面积的平滑系数稍大，以保证跟随时滞不明显)
DEAD_ZONE_X = 20  # 水平不反应区的半径 (像素)，中心左右20个像素内不反应
DEAD_ZONE_Y = 20  # 垂直不反应区的半径 (像素)

# --- 平滑与冷却机制的参数 ---
smoothed_face_area = 0.0  # 用于存储平滑后的人脸面积值
AREA_SMOOTHING_FACTOR = 0.2  # 平滑系数 (0.0-1.0)，值越小，平滑效果越强，但响应越慢
last_move_decision_time = 0  # 上一次做出移动决策的时间戳
MOVE_COOLDOWN_PERIOD = 1.0  # 移动决策的冷却时间（秒）

# --- 搜索参数 ---
search_step = 1
body_turn_count = 0
TURNS_FOR_A_CIRCLE = 8

board = rrc.Board()
ctl = Controller(board)
# #####################################################################################


def reset():
    """重置所有全局变量到初始状态"""
    global lost_target_time, search_step, x_dis, y_dis, body_turn_count, smoothed_centerX, smoothed_centerY, smoothed_face_area, last_move_decision_time
    global IS_FACE_DETECTED, LAST_BODY_ACTION

    x_pid.clear()
    y_pid.clear()
    x_dis, y_dis = HEAD_H_CENTER, HEAD_V_CENTER
    IS_FACE_DETECTED = False
    LAST_BODY_ACTION = None
    lost_target_time = 0
    search_step = 1
    body_turn_count = 0
    smoothed_centerX = 0.0
    smoothed_centerY = 0.0
    smoothed_face_area = 0.0
    last_move_decision_time = 0


def init():
    """初始化机器人姿态"""
    ctl.set_pwm_servo_pulse(1, HEAD_V_CENTER, 500)
    ctl.set_pwm_servo_pulse(2, HEAD_H_CENTER, 500)
    AGC.runActionGroup("stand")


def start():
    global __isRunning
    reset()
    __isRunning = True


def stop():
    global __isRunning
    __isRunning = False
    AGC.runActionGroup("stand_slow")


def move_thread():
    """
    运动决策线程 (大脑和身体)。
    根据视觉模块更新的状态，进行宏观的身体移动决策。
    """
    global search_step, x_dis, y_dis, body_turn_count, lost_target_time, smoothed_face_area, last_move_decision_time, LAST_BODY_ACTION

    d_x, d_y = 20, 20  # 头部扫描时的步进值

    while True:
        if __isRunning:
            # ------------------ 状态一：目标已锁定 ------------------
            if IS_FACE_DETECTED:
                # 重置所有搜索相关的变量
                lost_target_time = 0
                body_turn_count = 0
                search_step = 1
                d_x, d_y = 20, 20

                # 决策冷却检查
                # 如果距离上次移动决策的时间还没超过冷却期，则跳过本次决策
                if time.time() - last_move_decision_time < MOVE_COOLDOWN_PERIOD:
                    # 在冷却期间，可以让机器人保持站立，确保稳定
                    AGC.runActionGroup("stand")
                    LAST_BODY_ACTION = "stand"
                    time.sleep(0.1)
                    continue

                # 第一优先级：身体转向，以补偿头部的大幅转动
                if x_dis > HEAD_H_CENTER + HEAD_H_TURN_THRESHOLD:
                    AGC.runActionGroup("turn_left_small_step", with_stand=True)
                    LAST_BODY_ACTION = "turn"
                    last_move_decision_time = time.time()
                elif x_dis < HEAD_H_CENTER - HEAD_H_TURN_THRESHOLD:
                    AGC.runActionGroup("turn_right_small_step", with_stand=True)
                    LAST_BODY_ACTION = "turn"
                    last_move_decision_time = time.time()

                # 第二优先级：距离和姿态调整
                else:
                    # 检查头部垂直角度是否在“舒适区”内
                    is_in_comfort_zone = (
                        abs(y_dis - HEAD_V_CENTER) < HEAD_V_COMFORT_TOLERANCE
                    )

                    if not is_in_comfort_zone:
                        # 垂直角度过大或过小，意味着观察位置不佳，主动后退
                        AGC.runActionGroup("back", with_stand=True)
                        LAST_BODY_ACTION = "backward"
                        last_move_decision_time = time.time()
                    else:
                        # 垂直角度舒适，可以安全地根据人脸面积调整距离
                        if smoothed_face_area > TARGET_FACE_AREA + AREA_TOLERANCE:
                            AGC.runActionGroup("back", with_stand=True)
                            LAST_BODY_ACTION = "backward"
                            last_move_decision_time = time.time()
                        elif smoothed_face_area < TARGET_FACE_AREA - AREA_TOLERANCE:
                            AGC.runActionGroup("go_forward_one_step", with_stand=True)
                            LAST_BODY_ACTION = "forward"
                            last_move_decision_time = time.time()
                        else:
                            # 距离合适，站稳
                            AGC.runActionGroup("stand")
                            LAST_BODY_ACTION = "stand"

            # ------------------ 状态二：目标已丢失，开始搜索 ------------------
            else:
                # 第一步：检查是否因前进时丢失，若是则快速恢复
                if LAST_BODY_ACTION == "forward":
                    AGC.runActionGroup("back_fast", with_stand=True)
                    LAST_BODY_ACTION = None  # 清除动作记录，避免连续后退
                    time.sleep(0.5)  # 后退后给一点时间稳定画面
                    continue  # 直接进入下一次循环，重新判断是否看到人脸

                # 第二步：短暂等待，防止抖动造成的误判
                if lost_target_time == 0:
                    lost_target_time = time.time()  # 记录首次丢失目标的时间
                if time.time() - lost_target_time < 0.5:
                    continue  # 0.5秒内原地等待

                # 第三步：头部扫描搜索
                if search_step < 5:  # 只要扫描未完成，就执行头部扫描
                    # 步骤1：向右扫描
                    if search_step == 1:
                        x_dis += d_x
                        if x_dis >= HEAD_H_CENTER + HEAD_H_RANGE:
                            x_dis = HEAD_H_CENTER + HEAD_H_RANGE
                            search_step = 2  # 到达右边界，进入下一步
                    # 步骤2：向下扫描
                    elif search_step == 2:
                        y_dis += d_y
                        if y_dis >= HEAD_V_CENTER + HEAD_V_COMFORT_TOLERANCE:
                            y_dis = HEAD_V_CENTER + HEAD_V_COMFORT_TOLERANCE
                            d_x = -d_x  # 水平方向反向
                            search_step = 3  # 到达下边界，进入下一步
                    # 步骤3：向左扫描
                    elif search_step == 3:
                        x_dis += d_x  # d_x此时为负
                        if x_dis <= HEAD_H_CENTER - HEAD_H_RANGE:
                            x_dis = HEAD_H_CENTER - HEAD_H_RANGE
                            d_y = -d_y  # 垂直方向反向
                            search_step = 4  # 到达左边界，进入下一步
                    # 步骤4：向上扫描回到中心
                    elif search_step == 4:
                        y_dis += d_y  # d_y此时为负
                        if y_dis <= HEAD_V_CENTER - HEAD_V_COMFORT_TOLERANCE:
                            y_dis = HEAD_V_CENTER - HEAD_V_COMFORT_TOLERANCE
                            search_step = 5  # 到达上边界，扫描完成

                    # 驱动舵机执行扫描动作
                    ctl.set_pwm_servo_pulse(1, y_dis, 50)
                    ctl.set_pwm_servo_pulse(2, x_dis, 50)
                    time.sleep(0.05)  # 扫描动作之间的小延时
                    continue  # 执行完一步扫描后，立即进入下一次循环等待结果

                # --- 如果头部扫描完成 (search_step == 5) 仍未找到目标 ---
                else:
                    # 重置
                    search_step = 1
                    d_x, d_y = 20, 20
                    x_dis, y_dis = HEAD_H_CENTER, HEAD_V_CENTER
                    ctl.set_pwm_servo_pulse(1, y_dis, 500)
                    ctl.set_pwm_servo_pulse(2, x_dis, 500)
                    # 第四步：身体旋转搜索
                    if body_turn_count < TURNS_FOR_A_CIRCLE:
                        AGC.runActionGroup("turn_right", 3, with_stand=True)
                        body_turn_count += 1
                        time.sleep(1)  # 转完身后停一下再扫描
                    # 第五步：大范围移动
                    else:
                        AGC.runActionGroup("go_forward", 3, with_stand=True)
                        body_turn_count = 0  # 重置身体旋转计数

            time.sleep(0.15)  # 控制决策频率，给机器人动作执行的时间
        else:
            time.sleep(0.01)


def run(img):
    """
    视觉追踪线程 (眼睛和脖子)
    负责处理每一帧图像，识别人脸，并用PID快速控制头部舵机
    """
    global output_frame, lock, x_dis, y_dis, CenterX, CenterY, face_area, smoothed_centerX, smoothed_centerY, smoothed_face_area, IS_FACE_DETECTED

    img_h, img_w = img.shape[:2]
    display_image = img.copy()

    if not __isRunning:
        with lock:
            output_frame = display_image.copy()
        return img

    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image_rgb)

    found_face_in_frame = False
    if results.detections:
        largest_face_area = 0
        largest_bbox = None
        # 找到画面中最大的人脸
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
                largest_face_area = current_area
                largest_bbox = bbox

        if largest_bbox is not None:
            found_face_in_frame = True
            x, y, w, h = largest_bbox
            CenterX, CenterY = int(x + w / 2), int(y + h / 2)
            face_area = largest_face_area
            # 在画面上绘制矩形框
            cv2.rectangle(display_image, largest_bbox, (0, 255, 0), 2)

            # --- 平滑坐标值 ---
            if smoothed_centerX == 0:
                smoothed_centerX, smoothed_centerY = CenterX, CenterY
            else:
                smoothed_centerX = (POS_SMOOTHING_FACTOR * CenterX) + (
                    (1 - POS_SMOOTHING_FACTOR) * smoothed_centerX
                )
                smoothed_centerY = (POS_SMOOTHING_FACTOR * CenterY) + (
                    (1 - POS_SMOOTHING_FACTOR) * smoothed_centerY
                )

            # --- 使用指数移动平均(EMA)算法来平滑面积值 ---
            if smoothed_face_area == 0:
                # 如果是第一次检测到，直接用当前值初始化
                smoothed_face_area = face_area
            else:
                # 进行平滑计算
                smoothed_face_area = (AREA_SMOOTHING_FACTOR * face_area) + (
                    (1 - AREA_SMOOTHING_FACTOR) * smoothed_face_area
                )

    # 更新全局的人脸检测状态
    IS_FACE_DETECTED = found_face_in_frame

    # 只要检测到人脸，就立即进行头部PID追踪
    if IS_FACE_DETECTED:
        # 计算平滑后的坐标与画面中心的误差
        error_x = smoothed_centerX - img_w / 2
        error_y = smoothed_centerY - img_h / 2

        # 只有当误差超出了“不反应区”的范围时，才进行PID修正
        if abs(error_x) > DEAD_ZONE_X or abs(error_y) > DEAD_ZONE_Y:
            # 1. 水平方向PID计算
            x_pid.SetPoint = img_w / 2
            x_pid.update(smoothed_centerX)
            dx = int(x_pid.output)
            x_dis += dx  # 根据偏差调整舵机目标值

            # 2. 垂直方向PID计算
            y_pid.SetPoint = img_h / 2
            y_pid.update(smoothed_centerY)
            dy = int(y_pid.output)
            y_dis += dy

            # 3. 舵机限位，防止超出物理极限
            x_dis = max(
                min(x_dis, HEAD_H_CENTER + HEAD_H_RANGE), HEAD_H_CENTER - HEAD_H_RANGE
            )
            y_dis = max(
                min(y_dis, HEAD_V_CENTER + HEAD_V_RANGE), HEAD_V_CENTER - HEAD_V_RANGE
            )  # 垂直范围示例

            # 4. 驱动舵机
            use_time = round(max(abs(dx * 0.00025), abs(dy * 0.00025)), 5)
            ctl.set_pwm_servo_pulse(1, y_dis, use_time * 1000)
            ctl.set_pwm_servo_pulse(2, x_dis, use_time * 1000)
            time.sleep(use_time)

    # 更新用于Web回传的图像帧
    with lock:
        output_frame = display_image.copy()
    return display_image


# ############################ Flask Web服务器 (代码不变) #############################
@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def generate_frames():
    global output_frame, lock
    while True:
        time.sleep(0.02)
        with lock:
            if output_frame is None:
                continue
            (flag, encoded_image) = cv2.imencode(".jpg", output_frame)
            if not flag:
                continue
        yield (
            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            + bytearray(encoded_image)
            + b"\r\n"
        )


# #####################################################################################


if __name__ == "__main__":
    # 图像畸变矫正参数加载 (代码不变)
    param_data = np.load(calibration_param_path + ".npz")
    mtx, dist = param_data["mtx_array"], param_data["dist_array"]
    newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
        mtx, dist, (640, 480), 0, (640, 480)
    )
    mapx, mapy = cv2.initUndistortRectifyMap(
        mtx, dist, None, newcameramtx, (640, 480), 5
    )

    # 初始化并启动所有模块
    init()
    start()
    threading.Thread(target=move_thread, daemon=True).start()
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=5000, debug=False), daemon=True
    ).start()

    print("视频流服务器已启动，请在浏览器中访问 http://<机器人IP>:5000/video_feed")

    my_camera = Camera.Camera()
    my_camera.camera_open()
    print("摄像头已开启，程序运行中...")

    while True:
        ret, img = my_camera.read()
        if ret:
            frame = img.copy()
            # 纠正镜头畸变
            frame = cv2.remap(
                frame.copy(),
                mapx,
                mapy,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            # 运行视觉处理
            frame = run(frame)
            # 本地显示窗口 (可选，主要通过网页查看)
            # cv2.imshow("Frame", frame)
            # key = cv2.waitKey(1)
            # if key == 27:
            #     break
        else:
            time.sleep(0.01)

    stop()
    my_camera.camera_close()
    cv2.destroyAllWindows()
