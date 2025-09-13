"""
简要:
    一二三木头人（FreezeGame）游戏模块。基于摄像头与 MediaPipe 姿态估计，通过线程化状态机，
    实时检测玩家动作并通过机器人动作组与语音进行交互，实现准备、数数、回头监控、判定与反馈的完整游戏流程。
提示: 此为未合并到主程序的独立函数，完整版在 app/modules/game.py
"""

import cv2
import time
import math
import threading
import mediapipe as mp
from common.config import *
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
from hiwonder.Controller import Controller  # 引入舵机控制器
import hiwonder.ros_robot_controller_sdk as rrc  # 引入舵机控制器SDK
from speech import speech  # 引入语音库


# ################################# 游戏状态与参数配置 ###################################
class GameState:
    """定义游戏状态的枚举类，用于管理游戏流程"""

    PREPARING = 0  # 准备阶段：机器人背过身
    COUNTING = 1  # 数数阶段：机器人播报“一二三木头人”
    WATCHING = 2  # 监控阶段：机器人回头监控玩家是否移动
    CAUGHT = 3  # 抓获阶段：检测到玩家移动
    PLAYER_WINS = 4  # 玩家胜利阶段：玩家通过遮挡摄像头获胜


# 初始化当前游戏状态
current_state = GameState.PREPARING
# 用于存储上一帧的姿态关键点，以便进行对比
last_pose_landmarks = None
# 监控阶段的开始时间
watching_start_time = 0

# 运动累积值，用于更精确地判断微小或缓慢的移动
motion_accumulator = 0.0
# 当累积的运动量超过这个阈值时，才判定为移动。数值越大，对缓慢移动的容忍度越高
CUMULATIVE_MOTION_THRESHOLD = 150.0

# 使用彩色图像的标准差来判断摄像头是否被遮挡
CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD = 12.0
# #####################################################################################


# ################################### 初始化模块 ######################################
try:
    # 初始化语音合成（TTS）模块
    tts = speech.RealTimeTTS()
    speech.set_volume(80)
    print("语音模块初始化成功")
except Exception as e:
    print(f"语音模块初始化失败: {e}")
    tts = None

# 初始化MediaPipe姿态识别模块
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils
print("姿态识别模块初始化成功")

# 初始化舵机控制器
try:
    board = rrc.Board()
    ctl = Controller(board)
    print("舵机控制器初始化成功")
except Exception as e:
    print(f"舵机控制器初始化失败: {e}")
    ctl = None

# 定义头部舵机的ID和脉冲值
HEAD_SERVO_ID = 2  # 头部水平转动舵机ID
HEAD_VERTICAL_SERVO_ID = 1  # 头部垂直转动舵机ID

HEAD_CENTER_PULSE = 1500  # 朝向正前方的脉冲值
HEAD_LEFT_PULSE = 2300  # 转向左边约90度的脉冲值
HEAD_VERTICAL_PULSE = 1600  # 头部垂直角度，保持水平的脉冲值
# #####################################################################################


def init_robot():
    """初始化机器人的姿态，让其站立并将头部回正"""
    AGC.runActionGroup("stand")  # 执行站立动作组
    if ctl:
        # 将头部垂直和水平舵机都设置到初始位置
        ctl.set_pwm_servo_pulse(HEAD_VERTICAL_SERVO_ID, HEAD_VERTICAL_PULSE, 500)
        ctl.set_pwm_servo_pulse(HEAD_SERVO_ID, HEAD_CENTER_PULSE, 500)


def is_pose_valid(landmarks, visibility_threshold=0.6):
    """
    检查检测到的姿态是否有效
    通过判断核心身体部位（如肩膀）的可见度，过滤掉不可靠的识别结果
    """
    if not landmarks:
        return False
    # 定义需要检查的核心身体关键点
    core_body_points = [
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
    ]
    # 遍历关键点，如果任一关键点的可见度低于阈值，则认为姿态无效
    for point in core_body_points:
        if landmarks.landmark[point].visibility < visibility_threshold:
            return False
    return True


def get_motion_distance(
    current_landmarks, last_landmarks, image_shape, visibility_threshold=0.5
):
    """
    计算并返回四肢末端的总像素移动距离。
    只对在前后两帧中都清晰可见的关键点进行计算，避免因关键点闪烁或遮挡造成的误判。
    """
    h, w = image_shape
    total_distance = 0.0
    # 定义需要重点监控的四肢末端关键点
    key_points_to_watch = [
        mp_pose.PoseLandmark.LEFT_WRIST,
        mp_pose.PoseLandmark.RIGHT_WRIST,
        mp_pose.PoseLandmark.LEFT_ANKLE,
        mp_pose.PoseLandmark.RIGHT_ANKLE,
    ]

    for i in key_points_to_watch:
        p_current = current_landmarks.landmark[i]
        p_last = last_landmarks.landmark[i]

        # 核心判断：只有当一个点在两帧中的可见度都高于阈值时，才计算它的位移
        if (
            p_current.visibility > visibility_threshold
            and p_last.visibility > visibility_threshold
        ):
            # 将归一化的坐标转换为像素坐标
            cx, cy = int(p_current.x * w), int(p_current.y * h)
            lx, ly = int(p_last.x * w), int(p_last.y * h)
            # 计算欧几里得距离并累加
            total_distance += math.sqrt((cx - lx) ** 2 + (cy - ly) ** 2)

    return total_distance


def is_camera_blocked(image):
    # 分离图像的 B, G, R 通道
    b, g, r = cv2.split(image)

    # 分别计算每个通道的标准差
    _, std_dev_b = cv2.meanStdDev(b)
    _, std_dev_g = cv2.meanStdDev(g)
    _, std_dev_r = cv2.meanStdDev(r)

    # 只有当所有通道的标准差都低于设定的阈值时，才判定为摄像头被遮挡
    threshold = CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD
    if (
        std_dev_b[0][0] < threshold
        and std_dev_g[0][0] < threshold
        and std_dev_r[0][0] < threshold
    ):
        return True

    return False


def game_logic_thread():
    """在独立线程中运行的游戏逻辑控制器，负责管理游戏状态的切换"""
    global current_state, watching_start_time, last_pose_landmarks, motion_accumulator

    if tts:
        tts.tts("准备好了吗？游戏要开始了")
    time.sleep(1)

    while True:
        # 状态一：准备阶段
        if current_state == GameState.PREPARING:
            if ctl:
                # 机器人缓慢地将头转向左边（背对玩家）
                ctl.set_pwm_servo_pulse(HEAD_SERVO_ID, HEAD_LEFT_PULSE, 1000)
            current_state = GameState.COUNTING  # 进入下一状态

        # 状态二：数数阶段
        elif current_state == GameState.COUNTING:
            if tts:
                tts.tts("一，二，三，木头人")
            time.sleep(1)  # 等待

            if ctl:
                # 机器人快速地将头转回正前方（面向玩家）
                ctl.set_pwm_servo_pulse(HEAD_SERVO_ID, HEAD_CENTER_PULSE, 400)
            time.sleep(0.5)  # 等待

            # 重置监控相关的变量
            last_pose_landmarks = None
            motion_accumulator = 0.0
            watching_start_time = time.time()
            current_state = GameState.WATCHING  # 进入监控状态

        # 状态三：监控阶段
        elif current_state == GameState.WATCHING:
            # 监控时间5秒
            if time.time() - watching_start_time > 5:
                if tts:
                    tts.tts("很好，都没有动！")
                time.sleep(0.5)
                current_state = GameState.PREPARING  # 回到准备阶段

        # 状态四：抓获阶段
        elif current_state == GameState.CAUGHT:
            if tts:
                tts.tts("哈，你动了，你输啦！")
            AGC.runActionGroup("wave", 1, True)  # 执行庆祝动作
            time.sleep(2)
            current_state = GameState.PREPARING  # 重新开始

        # 状态五：玩家胜利阶段
        elif current_state == GameState.PLAYER_WINS:
            if tts:
                tts.tts("哦？你挡住了我的眼睛，好吧，算你赢了！")
            AGC.runActionGroup("bow", 1, True)  # 机器人鞠躬认输
            time.sleep(2)
            current_state = GameState.PREPARING  # 准备下一轮

        time.sleep(0.1)


def run(image):
    """主运行函数，处理每一帧从摄像头获取的图像"""
    global current_state, last_pose_landmarks, motion_accumulator

    display_image = image.copy()

    # 优先检查胜利条件：在监控状态下，首先判断摄像头是否被遮挡
    if current_state == GameState.WATCHING:
        if is_camera_blocked(display_image):
            current_state = GameState.PLAYER_WINS  # 切换到玩家胜利状态
            return display_image  # 直接返回，不再进行姿态识别

    # 将图像从BGR格式转换为RGB格式，以供MediaPipe使用
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose_detector.process(image_rgb)

    # 检查识别到的姿态是否有效
    is_valid = is_pose_valid(results.pose_landmarks)
    if is_valid and current_state == GameState.WATCHING:
        # 如果是监控状态，并且这是回头后的第一帧有效姿态
        if last_pose_landmarks is None:
            # 记录当前姿态为“基准姿态”
            last_pose_landmarks = results.pose_landmarks
        else:
            # 使用累积运动量的方式来判断
            # 计算当前帧与上一帧（基准姿态）的运动距离
            distance = get_motion_distance(
                results.pose_landmarks, last_pose_landmarks, image.shape[:2]
            )
            motion_accumulator += distance  # 将当前帧的运动量累加起来

            # 关键：将当前姿态更新为新的“基准姿态”，为下一帧的比较做准备
            last_pose_landmarks = results.pose_landmarks

            print(f"当前运动累积值: {motion_accumulator:.2f}")

            # 如果累积的运动量超过了设定的阈值，则判定为移动
            if motion_accumulator > CUMULATIVE_MOTION_THRESHOLD:
                current_state = GameState.CAUGHT  # 切换到抓获状态

    # 如果姿态有效，就在画面上绘制骨骼连接点
    if is_valid:
        mp_drawing.draw_landmarks(
            display_image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

    return display_image


if __name__ == "__main__":
    # 程序入口
    init_robot()  # 初始化机器人姿态
    my_camera = Camera.Camera()
    my_camera.camera_open()  # 打开摄像头

    # 启动游戏逻辑的独立线程
    game_thread = threading.Thread(target=game_logic_thread, daemon=True)
    game_thread.start()

    print("摄像头已开启，程序运行中...")
    while True:
        ret, img = my_camera.read()  # 读取一帧图像
        if ret:
            frame = img.copy()
            frame = run(frame)  # 处理图像
            cv2.imshow("Freeze Game", frame)  # 显示处理后的图像

            # 按下'ESC'键退出循环
            key = cv2.waitKey(1)
            if key == 27:
                break
        else:
            time.sleep(0.01)

    # 清理资源
    my_camera.camera_close()
    cv2.destroyAllWindows()
