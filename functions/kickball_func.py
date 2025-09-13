"""
简要:
    KickBall 踢球模块。基于摄像头颜色检测与形态学处理定位目标球，结合坐标平滑与 PID 控制头部舵机进行稳定跟踪，
    通过状态机驱动多级运动决策（对准、接近、侧向微调、最终踢球）并调用动作组执行精细动作。
提示: 此为未合并到主程序的独立函数，完整版在 app/modules/kickball.py
"""

import cv2
import time
import math
import enum
import threading
import numpy as np

import hiwonder.PID as PID
import hiwonder.Misc as Misc
import hiwonder.ros_robot_controller_sdk as rrc
from hiwonder.Controller import Controller
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle
from hiwonder.CalibrationConfig import *

# ###################################### 常量定义 ######################################
# 可配置参数
TARGET_KICKS = 3  # 希望机器人踢球的总次数
TARGET_COLORS = ["red"]  # 希望机器人识别的颜色列表

# 画面中心X坐标
IMAGE_CENTER_X = 320
# 头部水平舵机触发身体转向的阈值
HEAD_H_TURN_THRESHOLD = 150
# 头部舵机最大转动范围
HEAD_H_MAX_RANGE = 400

# 前进距离判断阈值 (Y坐标越大，离球越近)
APPROACH_Y_FAR = 120
APPROACH_Y_MID = 350
APPROACH_Y_NEAR = 380
FINAL_APPROACH_Y_KICK = 437

# 精细调整 (平移) 的X坐标容忍度
ADJUST_SIDEWAYS_X_TOLERANCE = 40
# 在微调时 buffer 防止来回抖动
ADJUST_SIDEWAYS_X_BUFFER = 50

# RGB颜色定义，用于绘图
RANGE_RGB = {
    "red": (0, 0, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}


# ###################################### 状态枚举 ######################################
class KickState(enum.Enum):
    """定义机器人找到球后的踢球状态"""

    ALIGNING_BODY = 1  # 步骤一：对准小球 (身体转向)
    APPROACHING_BALL = 2  # 步骤二：接近小球 (前进)
    ADJUSTING_SIDEWAYS = 3  # 步骤三：侧向微调 (平移)
    FINAL_KICK = 4  # 步骤四：最后靠近并踢球


class SearchState(enum.Enum):
    """定义机器人丢失球后的搜索状态"""

    SCAN_RIGHT = 1
    SCAN_DOWN = 2
    SCAN_LEFT = 3
    SCAN_UP = 4
    TURN_BODY = 5


# ###################################### 全局变量 ######################################
# --- 核心状态变量 ---
is_running = False
is_ball_detected = False
current_kick_state = KickState.ALIGNING_BODY
current_search_state = SearchState.SCAN_RIGHT
last_body_action = None  # 记录上一次的身体动作
lost_target_time = 0  # 丢失目标时的时间戳
d_x, d_y = 20, 20  # 头部扫描步进值
kick_count = 0  # 新增踢球计数器

# --- 目标与检测变量 ---
detected_ball_color = ""  # 储当前检测到的球的颜色
ball_center_X, ball_center_Y = -2, -2

# --- 舵机与PID控制变量 ---
x_pid = PID.PID(P=0.145, I=0.00, D=0.0007)
y_pid = PID.PID(P=0.145, I=0.00, D=0.0007)
head_h_pulse, head_v_pulse = 0, 0  # 头部舵机当前脉冲值
servo_data = None
lab_data = None

# ###################################### 初始化与设置 ######################################
board = rrc.Board()
ctl = Controller(board)


def load_config():
    """加载 LAB 颜色阈值和舵机位置配置文件"""
    global lab_data, servo_data, head_h_pulse, head_v_pulse
    lab_data = yaml_handle.get_yaml_data(yaml_handle.lab_file_path)
    servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)
    # 初始化舵机位置
    head_h_pulse = servo_data["servo2"]
    head_v_pulse = servo_data["servo1"]


def init_move():
    """初始化机器人姿态，头部回中"""
    ctl.set_pwm_servo_pulse(1, servo_data["servo1"], 500)
    ctl.set_pwm_servo_pulse(2, servo_data["servo2"], 500)


def reset():
    """重置所有状态变量，准备开始新一轮任务"""
    global ball_center_X, ball_center_Y, d_x, d_y, current_kick_state, current_search_state, kick_count
    global last_body_action, lost_target_time, head_h_pulse, head_v_pulse, is_ball_detected

    x_pid.clear()
    y_pid.clear()
    ball_center_X, ball_center_Y = -2, -2
    d_x, d_y = 20, 20
    current_kick_state = KickState.ALIGNING_BODY
    current_search_state = SearchState.SCAN_RIGHT
    last_body_action = ""
    lost_target_time = 0
    is_ball_detected = False
    kick_count = 0
    head_h_pulse = servo_data["servo2"]
    head_v_pulse = servo_data["servo1"]


# ###################################### 核心决策逻辑 ######################################


def handle_ball_found():
    """处理找到球时的逻辑，根据状态机执行踢球步骤"""
    global current_kick_state, last_body_action, d_x, d_y, current_search_state, lost_target_time, kick_count

    # 只要看到球，就重置搜索状态
    current_search_state = SearchState.SCAN_RIGHT
    d_x, d_y = 20, 20
    lost_target_time = 0

    # --- 状态一：身体对准小球 ---
    if current_kick_state == KickState.ALIGNING_BODY:
        # 检查头部是否大幅度偏离中心，球不在画面中心则根据方向让机器人转向一步
        if head_h_pulse - servo_data["servo2"] > HEAD_H_TURN_THRESHOLD:
            AGC.runActionGroup("turn_left_small_step")
        elif head_h_pulse - servo_data["servo2"] < -HEAD_H_TURN_THRESHOLD:
            AGC.runActionGroup("turn_right_small_step")
        else:
            # 头部已经基本对准，进入下一状态
            current_kick_state = KickState.APPROACHING_BALL

    # --- 状态二：前进接近小球 ---
    elif current_kick_state == KickState.APPROACHING_BALL:
        # 只有当头部完全放下时，才执行精细的距离判断
        if head_v_pulse == servo_data["servo1"]:
            # 根据当前水平舵机位置调整机器人运动
            if head_h_pulse == servo_data["servo2"] - HEAD_H_MAX_RANGE:
                AGC.runActionGroup("turn_right", 2)
            elif head_h_pulse == servo_data["servo2"] + HEAD_H_MAX_RANGE:
                AGC.runActionGroup("turn_left", 2)
            # 根据球的Y坐标决定前进步伐
            elif APPROACH_Y_MID < ball_center_Y <= APPROACH_Y_NEAR:
                AGC.runActionGroup("go_forward_one_step")
                last_body_action = "go"
                current_kick_state = KickState.ALIGNING_BODY
            elif APPROACH_Y_FAR < ball_center_Y <= APPROACH_Y_MID:
                AGC.runActionGroup("go_forward")
                last_body_action = "go"
                current_kick_state = KickState.ALIGNING_BODY
            elif (
                0 <= ball_center_Y <= APPROACH_Y_FAR
                and abs(head_h_pulse - servo_data["servo2"]) <= 200
            ):
                AGC.runActionGroup("go_forward")
                last_body_action = "go"
                current_kick_state = KickState.ALIGNING_BODY
            else:  # 达到目标点，进入侧向微调阶段
                current_kick_state = KickState.ADJUSTING_SIDEWAYS
        else:
            # 头部还没完全放下，说明球在较远处，持续前进直到两个位置相等
            if head_h_pulse == servo_data["servo2"] - HEAD_H_MAX_RANGE:
                AGC.runActionGroup("turn_right", 2)
            elif head_h_pulse == servo_data["servo2"] + HEAD_H_MAX_RANGE:
                AGC.runActionGroup("turn_left", 2)
            else:
                AGC.runActionGroup("go_forward")
                last_body_action = "go"

    # --- 状态三：侧向平移微调 ---
    elif current_kick_state == KickState.ADJUSTING_SIDEWAYS:
        if head_v_pulse == servo_data["servo1"]:
            # 根据球在画面的x坐标左右平移调整位置
            if abs(ball_center_X - IMAGE_CENTER_X) <= ADJUST_SIDEWAYS_X_TOLERANCE:
                AGC.runActionGroup("left_move_30")
            elif (
                0
                < ball_center_X
                < IMAGE_CENTER_X
                - ADJUST_SIDEWAYS_X_TOLERANCE
                - ADJUST_SIDEWAYS_X_BUFFER
            ):
                AGC.runActionGroup("left_move_fast")
                time.sleep(0.2)
            elif (
                ball_center_X
                > IMAGE_CENTER_X
                + ADJUST_SIDEWAYS_X_TOLERANCE
                + ADJUST_SIDEWAYS_X_BUFFER
            ):
                AGC.runActionGroup("right_move_fast")
                time.sleep(0.2)
            else:
                # 位置已经调整到位，进入最后踢球阶段
                current_kick_state = KickState.FINAL_KICK
        else:
            if 270 <= head_h_pulse - servo_data["servo2"] < 480:
                AGC.runActionGroup("left_move_fast")
                time.sleep(0.2)
            elif abs(head_h_pulse - servo_data["servo2"]) < 170:
                AGC.runActionGroup("left_move_30")
            elif -480 < head_h_pulse - servo_data["servo2"] <= -270:
                AGC.runActionGroup("right_move_fast")
                time.sleep(0.2)
            else:
                current_kick_state = KickState.FINAL_KICK

    # --- 状态四：最后靠近并踢球 ---
    elif current_kick_state == KickState.FINAL_KICK:
        # 只有当头部完全放下时才执行
        if head_v_pulse == servo_data["servo1"]:
            # 小步伐靠近到合适的距离
            if APPROACH_Y_NEAR < ball_center_Y <= FINAL_APPROACH_Y_KICK:
                AGC.runActionGroup("go_forward_one_step")
                last_body_action = "go"
            elif 0 <= ball_center_Y <= APPROACH_Y_NEAR:
                AGC.runActionGroup("go_forward")
                last_body_action = "go"
            else:  # 距离达到最终踢球点
                AGC.runActionGroup("go_forward_one_step")  # 再前进一小步确保位置
                # 根据最后球的x坐标，采用离得近的脚去踢球
                if ball_center_X < IMAGE_CENTER_X:
                    AGC.runActionGroup("left_shot_fast")
                else:
                    AGC.runActionGroup("right_shot_fast")
                current_kick_state = KickState.ALIGNING_BODY
                # 计数并判断是否继续
                kick_count += 1
                if kick_count < TARGET_KICKS:
                    # 如果还没踢够，就重置，准备找下一个球
                    init_move()
                    time.sleep(1)  # 停顿一下
                else:
                    # 已经踢够了，任务完成
                    stop_app()
        else:
            # 如果头部还没放下就进入了此状态，说明出现意外，重置回第一步
            current_kick_state = KickState.ALIGNING_BODY


def handle_ball_lost():
    """处理丢失球时的逻辑，执行搜索程序"""
    global last_body_action, lost_target_time, current_search_state
    global head_h_pulse, head_v_pulse, d_x, d_y

    # 如果丢失目标前的最后一个动作是前进，先快速后退一步
    if last_body_action == "go":
        AGC.runActionGroup("back", with_stand=True)
        last_body_action = ""  # 清除动作记录
        return

    # 计时器逻辑，等待0.5秒后再开始搜索
    if lost_target_time == 0:
        lost_target_time = time.time()
    if time.time() - lost_target_time < 0.5:
        return

    # 执行头部扫描与身体旋转搜索
    if current_search_state == SearchState.SCAN_RIGHT:
        head_h_pulse += d_x
        if head_h_pulse > servo_data["servo2"] + HEAD_H_MAX_RANGE:
            d_x = -d_x
            current_search_state = SearchState.SCAN_UP

    elif current_search_state == SearchState.SCAN_UP:
        head_v_pulse += d_y
        if head_v_pulse > 1300:  # 垂直向上扫描极限
            d_y = -d_y
            current_search_state = SearchState.SCAN_LEFT

    elif current_search_state == SearchState.SCAN_LEFT:
        head_h_pulse += d_x
        if head_h_pulse < servo_data["servo2"] - HEAD_H_MAX_RANGE:
            d_x = -d_x
            current_search_state = SearchState.SCAN_DOWN

    elif current_search_state == SearchState.SCAN_DOWN:
        head_v_pulse += d_y
        if head_v_pulse < servo_data["servo1"]:  # 垂直向下扫描极限
            d_y = -d_y
            current_search_state = SearchState.TURN_BODY

    elif current_search_state == SearchState.TURN_BODY:
        # 先让头部回中
        head_h_pulse += d_x
        if abs(head_h_pulse - servo_data["servo2"]) <= abs(d_x):
            d_x, d_y = 20, 20
            AGC.runActionGroup("turn_right")
            current_search_state = SearchState.SCAN_RIGHT

    # 驱动舵机执行扫描动作
    ctl.set_pwm_servo_pulse(1, head_v_pulse, 20)
    ctl.set_pwm_servo_pulse(2, head_h_pulse, 20)

    time.sleep(0.02)


def move_controller_thread():
    """机器人运动决策的主线程"""
    while True:
        if is_running:
            if is_ball_detected:
                handle_ball_found()
            else:
                handle_ball_lost()
            time.sleep(0.1)  # 控制决策频率
        else:
            time.sleep(0.01)


# ###################################### 视觉处理逻辑 ######################################
def get_area_max_contour(contours):
    """找出面积最大的轮廓"""
    contour_area_temp = 0
    contour_area_max = 0
    areaMaxContour = None
    for c in contours:
        contour_area_temp = math.fabs(cv2.contourArea(c))
        if contour_area_temp > contour_area_max:
            contour_area_max = contour_area_temp
            # 只有在面积大于300时，最大面积的轮廓才是有效的，以过滤干扰
            if 320 * 240 / 2 > contour_area_temp > 2:
                areaMaxContour = c
    return areaMaxContour, contour_area_max


def image_processing_run(img):
    """
    处理每一帧图像，进行颜色识别、目标定位，并驱动头部舵机追踪
    """
    global head_h_pulse, head_v_pulse, ball_center_X, ball_center_Y, is_ball_detected, detected_ball_color

    img_h, img_w = img.shape[:2]

    if not is_running:
        return img

    # 1. 图像预处理
    # 重新调整图像大小
    frame_resized = cv2.resize(img.copy(), (320, 240), interpolation=cv2.INTER_NEAREST)
    # 高斯模糊
    frame_g_blur = cv2.GaussianBlur(frame_resized, (3, 3), 3)
    # 将图像转换到LAB色彩空间
    frame_lab = cv2.cvtColor(frame_g_blur, cv2.COLOR_BGR2LAB)

    # 2. 颜色与轮廓检测
    overall_max_area = 0
    overall_max_contour = None
    color_of_max_contour = None
    for color_name in TARGET_COLORS:
        if color_name in lab_data:
            lab_range = lab_data[color_name]
            # 对原图像和掩模进行位运算
            mask = cv2.inRange(
                frame_lab,
                (lab_range["min"][0], lab_range["min"][1], lab_range["min"][2]),
                (lab_range["max"][0], lab_range["max"][1], lab_range["max"][2]),
            )
            # 腐蚀
            eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            # 膨胀
            dilated = cv2.dilate(
                eroded, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            )
            # 找出轮廓
            contours = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )[-2]

            # 找出当前颜色下的最大轮廓
            current_max_contour, current_max_area = get_area_max_contour(contours)

            # 如果当前颜色找到的球比之前所有颜色找到的都大，则更新记录
            if current_max_area > overall_max_area:
                overall_max_area = current_max_area
                overall_max_contour = current_max_contour
                color_of_max_contour = color_name

    # 3. 如果找到了目标球
    if overall_max_area > 0 and overall_max_contour is not None:
        try:
            # 获取最小外接圆
            (cx, cy), radius = cv2.minEnclosingCircle(overall_max_contour)
        except BaseException as e:
            print(e)
            # 畸变矫正
            img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
            return img

        is_ball_detected = True
        detected_ball_color = color_of_max_contour  # 记录下找到的球的颜色

        # 将坐标映射回原始图像尺寸
        ball_center_X = int(Misc.map(cx, 0, 320, 0, img_w))
        ball_center_Y = int(Misc.map(cy, 0, 240, 0, img_h))
        radius = int(Misc.map(radius, 0, 320, 0, img_w))

        # 动态计算舵机执行时间 use_time
        use_time = 0

        # 只有当头部完全放下且基本回中时，强制回中；否则才进行PID计算
        if (
            head_v_pulse == servo_data["servo1"]
            and abs(head_h_pulse - servo_data["servo2"]) < HEAD_H_TURN_THRESHOLD
        ):
            head_h_pulse = servo_data["servo2"]
        else:
            x_pid.SetPoint = img_w / 2
            x_pid.update(ball_center_X)
            dx = int(x_pid.output)

            use_time = abs(dx * 0.00025)  # 计算水平移动所需时间
            head_h_pulse += dx
            # 水平舵机限位
            head_h_pulse = max(
                min(head_h_pulse, servo_data["servo2"] + HEAD_H_MAX_RANGE),
                servo_data["servo2"] - HEAD_H_MAX_RANGE,
            )

        # 垂直PID控制是无条件的
        y_pid.SetPoint = img_h / 2
        y_pid.update(ball_center_Y)
        dy = int(y_pid.output)

        # 取水平和垂直所需时间的最大值
        use_time = round(max(use_time, abs(dy * 0.00025)), 5)

        head_v_pulse += dy
        # 垂直舵机限位
        head_v_pulse = max(min(head_v_pulse, 1200), servo_data["servo1"])

        # 使用计算出的动态时间来驱动舵机
        ctl.set_pwm_servo_pulse(1, int(head_v_pulse), int(use_time * 1000))
        ctl.set_pwm_servo_pulse(2, int(head_h_pulse), int(use_time * 1000))
        # 阻塞式等待，直到舵机转动完成
        time.sleep(use_time)

        # 在画面上绘制结果
        cv2.circle(
            img,
            (ball_center_X, ball_center_Y),
            int(radius),
            RANGE_RGB[detected_ball_color],
            2,
        )
        cv2.line(
            img,
            (int(ball_center_X - radius / 2), ball_center_Y),
            (int(ball_center_X + radius / 2), ball_center_Y),
            RANGE_RGB[detected_ball_color],
            2,
        )
        cv2.line(
            img,
            (ball_center_X, int(ball_center_Y - radius / 2)),
            (ball_center_X, int(ball_center_Y + radius / 2)),
            RANGE_RGB[detected_ball_color],
            2,
        )

    # 4. 如果未找到目标球
    else:
        is_ball_detected = False
        ball_center_X, ball_center_Y = -1, -1

    return img


# ###################################### 程序主入口与App接口 ######################################
def init_app():
    load_config()
    init_move()


def start_app():
    global is_running
    reset()
    is_running = True


def stop_app():
    global is_running
    is_running = False


def exit_app():
    global is_running
    is_running = False
    AGC.runActionGroup("stand_slow")


if __name__ == "__main__":
    param_data = np.load(calibration_param_path + ".npz")
    mtx, dist = param_data["mtx_array"], param_data["dist_array"]
    newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
        mtx, dist, (640, 480), 0, (640, 480)
    )
    mapx, mapy = cv2.initUndistortRectifyMap(
        mtx, dist, None, newcameramtx, (640, 480), 5
    )

    init_app()
    start_app()
    threading.Thread(target=move_controller_thread, daemon=True).start()
    cap = cv2.VideoCapture(-1)
    while True:
        if not cap.isOpened():
            time.sleep(1)
            try:
                cap = cv2.VideoCapture(-1)
            except:
                pass
        else:
            break
    AGC.runActionGroup("stand")

    while True:
        ret, img = cap.read()
        if ret:
            frame = img.copy()
            frame = cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR)
            processed_frame = image_processing_run(frame)
            cv2.imshow("Frame", processed_frame)
            key = cv2.waitKey(1)
            if key == 27:
                break
        else:
            time.sleep(0.01)

    stop_app()
    cap.release()
    cv2.destroyAllWindows()
