"""
简要:
    一二三木头人游戏模块（FreezeGame）。基于摄像头与姿态估计检测玩家的身体姿态和动作，
    结合机器人动作组与语音播报实现完整的人机互动流程（准备、数数、回头监控、判定结果、反馈）。
    模块封装了视觉处理、动作控制、语音播报与线程化的状态机逻辑，支持注入外部 TTS 实例与独立调试运行。

功能:
    - 游戏流程管理：实现完整状态机（PREPARING、COUNTING、WATCHING、CAUGHT、PLAYER_WINS），负责回合控制、轮次限制与结果判定。
    - 姿态检测：使用 MediaPipe Pose 提取关键点（手腕、脚踝等）并计算帧间移动量作为“是否移动”的判据。
    - 摄像头遮挡判定：通过图像通道标准差检测摄像头被遮挡（玩家获胜的特殊判定）。
    - 动作与语音：集成动作组与外部注入的 TTS，实现丰富交互（挥手、鞠躬、语音提示），并通过主控板/舵机调整头部姿态以改善视觉视角。
    - 硬件控制兼容：尝试初始化主控板与舵机，若不可用则降级为无舵机模式以便在非硬件环境测试。
    - 线程化设计：视觉主循环与游戏状态机分离（状态机在后台线程），确保实时视觉处理与非阻塞的语音/动作执行。
    - 资源管理：提供一致的启动/关闭流程（摄像头打开/关闭、OpenCV 窗口清理、线程优雅退出、动作复位），避免资源泄露。
    - 可测试性：支持独立运行模式（__main__）并内置 MockTTS 供离线调试。

创新点:
    - 鲁棒的双重判定机制：同时采用关键点累积位移（检测微动作）与图像通道统计学（检测遮挡）进行并行判定，既能捕捉细微移动又能识别遮挡式胜利，显著降低误报/漏报。
    - 轻量化状态机与缓冲策略：通过明确分层的状态机（准备→数数→监控→判定）和累积/超时缓冲策略平衡灵敏度与稳定性，避免因瞬时噪声造成错误判定或动作频繁切换。
    - 视觉—动作闭环设计：将高帧率视觉检测与低频动作控制解耦，视觉负责持续感知并生成判据，动作线程负责基于判据执行高成本动作，保证响应速度同时避免动作阻塞感知。
    - 降级与兼容策略：在无板卡/舵机环境下自动降级（保留视觉与语音逻辑），便于在不同硬件条件下调试与测试。
    - 依赖注入与模块化接口：提供 start_freeze_game_task 统一入口，便于主程序集成、单元测试与替换实现。
    - 可调阈值与可视调试点：将运动阈值、遮挡阈值与舵机脉冲常量化，方便在不同摄像头/场景下通过参数调优获得更好体验。
"""

import cv2
import time
import math
import random
import threading
import mediapipe as mp  # 辅助姿态估计
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
from hiwonder.Controller import Controller  # 舵机控制器
import hiwonder.ros_robot_controller_sdk as rrc  # 主控板SDK


# --- 1. 游戏状态定义 ---
class GameState:
    """
    使用一个类来定义游戏可能存在的几种状态，使代码更清晰，更容易管理游戏流程。
    """

    PREPARING, COUNTING, WATCHING, CAUGHT, PLAYER_WINS = range(5)
    # PREPARING: 准备阶段，机器人背对玩家
    # COUNTING: 数数阶段，机器人正在说“一二三木头人”
    # WATCHING: 监控阶段，机器人回头，检测玩家是否移动
    # CAUGHT: 抓到玩家移动的状态
    # PLAYER_WINS: 玩家获胜的状态（通过遮挡摄像头）


# --- 2. 主游戏控制器类 ---
class FreezeGame:
    """
    一个完全封装的“一二三木头人”游戏控制器类。
    它负责管理所有游戏逻辑、硬件控制（摄像头、舵机）以及资源的生命周期（开启与关闭）。
    """

    # --- 类级别的常量配置 ---
    MAX_ROUNDS = 5  # 游戏最多进行5轮，之后自动结束
    CUMULATIVE_MOTION_THRESHOLD = 1000.0  # 动作累积阈值，超过此值判定为移动
    CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD = (
        12.0  # 摄像头被遮挡的颜色标准差阈值（值越小，说明颜色越单一）
    )
    HEAD_SERVO_ID = 2  # 头部左右转动的舵机ID
    HEAD_VERTICAL_SERVO_ID = 1  # 头部上下摆动的舵机ID
    HEAD_CENTER_PULSE = 1500  # 头部舵机回中位置的脉冲值
    HEAD_LEFT_PULSE = 2300  # 头部舵机转向左侧（机器人背对玩家）的脉冲值
    HEAD_VERTICAL_PULSE = 1600  # 头部舵机垂直方向的脉冲值，使其稍微抬头

    def __init__(self, tts_instance):
        """
        初始化游戏控制器。
        :param tts_instance: 从外部（如main.py）传入的已经初始化好的TTS语音实例。
        """
        print("  - [游戏模块] 正在初始化 FreezeGame 控制器...")
        self.tts = tts_instance  # 保存传入的TTS实例

        # 初始化姿态检测模型
        self.mp_pose = mp.solutions.pose
        self.pose_detector = self.mp_pose.Pose(
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils  # 绘图工具

        # 尝试初始化机器人硬件控制器
        try:
            self.board = rrc.Board()
            self.ctl = Controller(self.board)
        except Exception:
            self.ctl = None  # 如果初始化失败，则舵机控制不可用

        self.my_camera = Camera.Camera()  # 初始化摄像头对象

        self._reset_game_state()  # 调用内部方法重置游戏状态
        print("  - [游戏模块] FreezeGame 控制器初始化完成")

    def _reset_game_state(self):
        """重置所有与游戏状态相关的变量，用于开始一局新游戏或新一轮。"""
        self.current_state = GameState.PREPARING  # 设置初始状态为准备
        self.last_pose_landmarks = None  # 上一帧检测到的姿态关键点
        self.motion_accumulator = 0.0  # 动作累积值清零
        self.watching_start_time = 0  # 监控开始时间清零
        self.stop_event = threading.Event()  # 创建一个线程停止事件，用于优雅地结束游戏

    # --- 视觉处理辅助函数 (内部方法) ---
    def _is_pose_valid(self, landmarks, visibility_threshold=0.6):
        """检查检测到的姿态是否有效，防止因识别不准造成的误判。"""
        if not landmarks:
            return False
        # 至少要能清晰地看到双肩
        core_body_points = [
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
        ]
        for point in core_body_points:
            # 如果关键点的可见度低于阈值，则认为姿态无效
            if landmarks.landmark[point].visibility < visibility_threshold:
                return False
        return True

    def _get_motion_distance(
        self, current_landmarks, last_landmarks, image_shape, visibility_threshold=0.5
    ):
        """计算两帧之间四肢末端关键点的总像素移动距离。"""
        h, w = image_shape  # 获取图像高宽
        total_distance = 0.0
        # 我们只关心手腕和脚踝这些容易移动的部位
        key_points_to_watch = [
            self.mp_pose.PoseLandmark.LEFT_WRIST,
            self.mp_pose.PoseLandmark.RIGHT_WRIST,
            self.mp_pose.PoseLandmark.LEFT_ANKLE,
            self.mp_pose.PoseLandmark.RIGHT_ANKLE,
        ]
        for i in key_points_to_watch:
            p_current, p_last = (
                current_landmarks.landmark[i],
                last_landmarks.landmark[i],
            )
            # 确保当前帧和上一帧的关键点都足够清晰可见
            if (
                p_current.visibility > visibility_threshold
                and p_last.visibility > visibility_threshold
            ):
                # 将归一化坐标转换为像素坐标
                cx, cy = int(p_current.x * w), int(p_current.y * h)
                lx, ly = int(p_last.x * w), int(p_last.y * h)
                # 使用欧几里得距离公式计算移动距离并累加
                total_distance += math.sqrt((cx - lx) ** 2 + (cy - ly) ** 2)
        return total_distance

    def _is_camera_blocked(self, image):
        """通过计算图像各颜色通道的标准差，来判断摄像头是否被完全遮挡。"""
        # 如果摄像头被手或其他物体挡住，画面会变成单一颜色，颜色标准差会非常小。
        b, g, r = cv2.split(image)  # 分离B,G,R三个颜色通道
        _, std_dev_b = cv2.meanStdDev(b)  # 计算蓝色通道的均值和标准差
        _, std_dev_g = cv2.meanStdDev(g)  # 计算绿色通道
        _, std_dev_r = cv2.meanStdDev(r)  # 计算红色通道
        # 如果三个通道的标准差都小于设定的阈值，则判定为被遮挡
        if (
            std_dev_b[0][0] < self.CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD
            and std_dev_g[0][0] < self.CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD
            and std_dev_r[0][0] < self.CAMERA_BLOCKED_COLOR_STD_DEV_THRESHOLD
        ):
            return True
        return False

    # --- 游戏逻辑核心线程 (内部方法) ---
    def _game_logic_thread(self):
        """
        在后台独立线程中运行的游戏逻辑状态机。
        这个线程专门负责处理非视觉、有延时的任务，如语音播报、机器人动作执行和状态切换。
        与主线程的视觉处理分离，可以避免互相阻塞。
        """
        game_is_decided = False  # 游戏是否已有最终结果的标志
        round_count = 0  # 游戏轮次计数器

        # --- 丰富的随机语音库，增加趣味性 ---
        intros = [
            "准备好了吗？我们的游戏马上开始！",
            "我要开始数数啦，不许动哦！",
            "来玩个好玩的游戏吧！",
        ]
        counts = ["一，二，三，木头人！", "一，二，三，不许动！"]
        safe_lines = [
            "哇，你就像个雕塑！真厉害！",
            "很好，本轮安全！我们继续！",
            "太棒了，你完全没有动！",
        ]
        caught_lines = [
            "哈！我看到你动了一下！",
            "哎呀，被我抓到啦！这次是我赢了哦。",
            "你动了！下次要更小心一点！",
        ]
        win_lines = [
            "嘿，谁把灯关了？...好吧，这招算你厉害，你赢了！",
            "咦，我怎么什么都看不见了？你真聪明！恭喜你，游戏结束！",
        ]

        # 游戏开始时的介绍语
        self.tts.tts(random.choice(intros))
        time.sleep(1.5)

        # 只要停止事件未被设置，就持续运行状态机
        while not self.stop_event.is_set():
            if game_is_decided:
                time.sleep(1)  # 等待最后的动作或语音完成
                self.stop_event.set()  # 发送停止信号，通知主线程和自身终止游戏
                break

            # 状态：准备阶段
            if self.current_state == GameState.PREPARING:
                round_count += 1
                # 检查是否达到最大轮次
                if round_count > self.MAX_ROUNDS:
                    self.tts.tts(
                        f"我们已经玩了{self.MAX_ROUNDS}轮啦，时间到！你表现得真棒！游戏结束！"
                    )
                    game_is_decided = True  # 标记游戏结束
                    continue  # 进入下一次循环以触发结束逻辑

                print(f"--- 第 {round_count} / {self.MAX_ROUNDS} 轮开始 ---")
                # 机器人转头背对玩家
                if self.ctl:
                    self.ctl.set_pwm_servo_pulse(
                        self.HEAD_SERVO_ID, self.HEAD_LEFT_PULSE, 1000
                    )
                time.sleep(1.2)
                self.current_state = GameState.COUNTING  # 切换到数数状态

            # 状态：数数阶段
            elif self.current_state == GameState.COUNTING:
                self.tts.tts(random.choice(counts))  # 随机播报数数语音
                time.sleep(2.5)  # 等待语音播报完成
                # 机器人猛地回头
                if self.ctl:
                    self.ctl.set_pwm_servo_pulse(
                        self.HEAD_SERVO_ID, self.HEAD_CENTER_PULSE, 400
                    )
                time.sleep(1)
                # 重置检测变量，准备开始监控
                self.last_pose_landmarks = None
                self.motion_accumulator = 0.0
                self.watching_start_time = time.time()
                self.current_state = GameState.WATCHING  # 切换到监控状态
                print("  - [状态] 进入监控...")

            # 状态：监控阶段
            elif self.current_state == GameState.WATCHING:
                # 如果监控超过5秒玩家都没动，则判定本轮安全
                if time.time() - self.watching_start_time > 5:
                    self.tts.tts(random.choice(safe_lines))  # 播报安全语音
                    time.sleep(1)
                    self.current_state = (
                        GameState.PREPARING
                    )  # 切换回准备状态，开始下一轮

            # 状态：抓到玩家
            elif self.current_state == GameState.CAUGHT:
                self.tts.tts(random.choice(caught_lines))  # 播报抓到语音
                AGC.runActionGroup("wave")  # 机器人挥手
                time.sleep(2)
                # 当前逻辑：抓到后继续下一轮
                self.current_state = GameState.PREPARING
                # 如果想让游戏在抓到后立即结束，可以取消下面这行的注释
                # game_is_decided = True

            # 状态：玩家获胜
            elif self.current_state == GameState.PLAYER_WINS:
                self.tts.tts(random.choice(win_lines))  # 播报玩家获胜语音
                AGC.runActionGroup("bow")  # 机器人鞠躬
                time.sleep(2)
                game_is_decided = True  # 标记游戏结束

            time.sleep(0.1)  # 状态机循环的短暂延时

        print("  - [游戏模块] 游戏逻辑线程已结束")

    # --- 公共接口方法 ---
    def start(self):
        """
        启动游戏的主入口函数。
        这个函数将全权接管程序流程，直到游戏结束，并能确保在结束后自动清理所有使用的资源。
        """
        self._reset_game_state()  # 确保游戏从一个干净的状态开始

        # 机器人执行站立动作，并调整头部姿态
        AGC.runActionGroup("stand")
        if self.ctl:
            self.ctl.set_pwm_servo_pulse(
                self.HEAD_VERTICAL_SERVO_ID, self.HEAD_VERTICAL_PULSE, 500
            )
            self.ctl.set_pwm_servo_pulse(
                self.HEAD_SERVO_ID, self.HEAD_CENTER_PULSE, 500
            )

        logic_thread = None
        try:
            self.my_camera.camera_open()  # 打开摄像头
            print("  - [游戏模块] 摄像头已开启")

            # 启动后台游戏逻辑线程
            logic_thread = threading.Thread(target=self._game_logic_thread, daemon=True)
            logic_thread.start()

            # --- 视觉处理主循环（在主线程中运行） ---
            while not self.stop_event.is_set():
                ret, img = self.my_camera.read()  # 读取一帧图像
                if not ret:
                    time.sleep(0.01)
                    continue

                display_image = img.copy()  # 复制一份用于显示，避免在原始图像上绘图

                # 只在“监控”状态下进行视觉处理
                if self.current_state == GameState.WATCHING:
                    # 首先检查摄像头是否被遮挡，这是玩家的特殊获胜方式
                    if self._is_camera_blocked(display_image):
                        self.current_state = GameState.PLAYER_WINS  # 切换到玩家获胜状态
                    else:
                        # 转换图像颜色空间 BGR -> RGB，以适配MediaPipe
                        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        results = self.pose_detector.process(image_rgb)  # 进行姿态检测

                        # 如果检测到有效的姿态
                        if self._is_pose_valid(results.pose_landmarks):
                            if self.last_pose_landmarks is None:
                                # 如果是回头的第一帧，只记录姿态，不计算移动
                                self.last_pose_landmarks = results.pose_landmarks
                            else:
                                # 计算与上一帧的移动距离
                                distance = self._get_motion_distance(
                                    results.pose_landmarks,
                                    self.last_pose_landmarks,
                                    img.shape[:2],  # 传入图像尺寸
                                )
                                self.motion_accumulator += distance  # 累加移动值
                                self.last_pose_landmarks = (
                                    results.pose_landmarks
                                )  # 更新上一帧姿态

                                print(
                                    f"\r  - 运动累积值: {self.motion_accumulator:.2f}",
                                    end="",
                                )
                                # 如果累积值超过阈值，判定玩家移动
                                if (
                                    self.motion_accumulator
                                    > self.CUMULATIVE_MOTION_THRESHOLD
                                ):
                                    self.current_state = (
                                        GameState.CAUGHT
                                    )  # 切换到抓获状态

                            # 在显示的图像上绘制姿态骨骼
                            self.mp_drawing.draw_landmarks(
                                display_image,
                                results.pose_landmarks,
                                self.mp_pose.POSE_CONNECTIONS,
                            )

                cv2.imshow("Freeze Game", display_image)  # 显示处理后的画面
                # 按 'q' 键可以随时退出游戏
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.tts.tts("好的，我们下次再玩！")
                    self.stop_event.set()  # 发送停止信号
                    break

        except Exception as e:
            print(f"  - [游戏模块] 发生严重错误: {e}")
        finally:
            # 无论游戏是正常结束还是异常退出，都执行清理函数
            self._shutdown(logic_thread)

    def _shutdown(self, running_thread):
        """私有的清理函数，确保所有硬件和软件资源被安全释放。"""
        print(">>> 正在退出游戏模块并清理资源 <<<")
        self.stop_event.set()  # 确保停止事件被设置
        self.my_camera.camera_close()  # 关闭摄像头
        for i in range(4):  # 尝试多次关闭窗口，确保成功
            cv2.waitKey(1)
        cv2.destroyAllWindows()  # 关闭所有OpenCV窗口

        # 等待后台逻辑线程安全退出
        if running_thread and running_thread.is_alive():
            running_thread.join(timeout=1.5)

        AGC.runActionGroup("stand")  # 让机器人恢复站立姿态
        print(">>> 游戏模块已清理完毕，返回主程序 <<<")


# ###################################### 模块外部调用接口 ######################################
def start_freeze_game_task(tts_instance):
    """
    供 main.py 调用的唯一、标准的外部接口函数。
    它封装了类的创建和启动过程，提供了一个简洁的调用方式。
    """
    print(">>> 进入‘一二三木头人’游戏任务模块 <<<")
    game_controller = FreezeGame(tts_instance=tts_instance)
    try:
        game_controller.start()  # 启动游戏
    except KeyboardInterrupt:
        print("  - [游戏模块] 任务被用户中断")
        # 为确保安全，保留对清理函数的调用
        game_controller._shutdown(None)
    except Exception as e:
        print(f"  - [游戏模块] 发生未知错误: {e}")
        game_controller._shutdown(None)  # 发生未知错误时也尝试清理
    print(">>> ‘一二三木头人’游戏任务结束，返回主程序 <<<")


# ###################################### 独立测试入口 ######################################
if __name__ == "__main__":
    """
    如果直接运行此脚本 (例如 `python3 game.py`)，则会进入此处的独立测试模式。
    这使得开发者可以不依赖于主程序，单独对该游戏模块进行测试和调试。
    """
    print("=" * 40)
    print("--- 正在独立测试 FreezeGame 模块 ---")
    print(f"--- 规则: 赢/输/玩超过 {FreezeGame.MAX_ROUNDS} 轮, 游戏即结束 ---")
    print("=" * 40)

    # 为了独立测试，我们创建一个模拟的TTS类，它只在控制台打印文本，而不产生真实语音。
    class MockTTS:
        def tts(self, text):
            print(f"[模拟语音]: {text}")

    # 实例化模拟TTS并启动游戏任务
    mock_tts_instance = MockTTS()
    start_freeze_game_task(mock_tts_instance)

    print("\n--- 模块独立测试结束 ---")
