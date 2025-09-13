"""
简要:
    智能风扇模块（IntelligentFanController）。结合摄像头人脸追踪、环境温度感知与语音交互，实现面向人的主动跟随与基于温度的风扇自动调速；
    模块以类封装并提供独立启动/关闭接口，便于被主程序调用。
    显式依赖外部传感器管理器（SensorManager）以获取温度等环境数据，从而避免直接操作底层传感器，保持硬件资源使用的集中与一致性。

功能:
    - 人脸检测与追踪：使用人脸检测在摄像头画面中定位最大人脸并调整头部舵机实现跟随，同时联动手部舵机做出自然动作。
    - 温度驱动风扇调速：通过注入的 SensorManager 获取室温，使用线性映射（temp_to_speed）将温度转换为占空比并驱动软件 PWM。
    - 软件 PWM：使用 SoftwarePWM 在后台线程通过 GPIO 快速切换模拟 PWM 控制风扇正反转与速度。
    - 语音控制安全停机：独立 ASR 监听线程（非阻塞）检测“停止/关闭”等关键词，触发全局停止事件以优雅退出。
    - 多线程协同：将视觉处理（主循环）、运动/风扇控制（控制线程）与语音监听（ASR线程）分离，使用 stop_event 统一协调终止。
    - 资源管理：统一打开/关闭摄像头、GPIO、舵机与软件 PWM；提供 shutdown() 保证在异常或退出时进行清理与恢复姿态。

创新点:
    - 外部 SensorManager 注入：通过依赖注入使用外部 SensorManager 获取温度，避免模块内部直接访问 I2C/串口，减少串口/传感器竞用风险并便于集中管理。
    - 资源统一与避免冲突：模块不直接管理底层传感器总线（由 SensorManager 负责），并且对 GPIO/舵机/摄像头的占用与释放有明确边界，降低多个模块并发占用硬件导致的异常。
    - 软件层 PWM 与方向控制：在没有硬件 PWM 的扩展接口上实现高频软件 PWM，支持正反转控制并在异常或关闭时可靠还原 GPIO 状态。
    - 非阻塞 ASR 集成策略：将阻塞型语音识别放入短生命周期子线程并用队列回传结果，使主控制线程能频繁检查停止信号，实现更快的响应和可中断识别。
    - 多模态闭环交互：将视觉（人脸位置）、物理控制（舵机动作）与语音（TTS/ASR）结合，提供自然的“跟随并调风”人机交互体验。
    - 易测易替换：通过依赖注入与模块化设计，可用 Mock SensorManager / Mock ASR / Mock TTS 在离线环境中进行功能验证与单元测试。
"""

import cv2
import time
import threading
import numpy as np
import mediapipe as mp  # 辅助人脸检测
import gpiod  # 用与GPIO引脚交互
import hiwonder.ros_robot_controller_sdk as rrc
from hiwonder.Controller import Controller
import hiwonder.Misc as Misc
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle
from hiwonder.CalibrationConfig import *


# ##########################################################################
# ####################      辅助类与函数     ####################
# ##########################################################################


class SoftwarePWM:
    """
    一个使用纯软件实现的PWM（脉冲宽度调制）控制类。
    由于机器人扩展板上的风扇接口不是硬件PWM口，需要通过快速开关GPIO电平来模拟PWM信号，从而控制风扇转速。
    它在一个独立的后台线程中运行，以避免阻塞主程序。
    """

    def __init__(self, pin_fwd, pin_rev, freq=100):
        # 初始化正转和反转的GPIO引脚、频率、占空比等
        self.pin_fwd, self.pin_rev = pin_fwd, pin_rev
        self.freq, self.duty, self.direction = freq, 0, 1
        self._lock = threading.Lock()  # 线程锁，用于安全地更新参数
        self._stop = threading.Event()  # 停止事件，用于通知线程退出
        self._thread = threading.Thread(target=self._pwm_loop, daemon=True)
        self._thread.start()  # 启动后台PWM循环线程

    def update(self, duty, direction=1, freq=None):
        """外部接口，用于更新PWM的占空比和方向"""
        with self._lock:  # 加锁以保证线程安全
            self.duty = max(0, min(100, int(duty)))  # 占空比限制在0-100之间
            self.direction = 1 if direction >= 0 else -1

    def stop(self):
        """停止PWM输出并清理线程"""
        self._stop.set()  # 设置停止事件
        if self._thread.is_alive():
            self._thread.join(timeout=1)  # 等待线程结束
        try:
            # 确保GPIO引脚恢复到低电平状态
            self.pin_fwd.set_value(0)
            self.pin_rev.set_value(0)
        except:
            pass

    def _pwm_loop(self):
        """PWM信号生成的内部循环，在后台线程中运行"""
        while not self._stop.is_set():  # 只要没有收到停止信号
            with self._lock:  # 读取当前参数
                duty, direction, freq = (
                    self.duty,
                    self.direction,
                    max(1, int(self.freq)),
                )
            period = 1.0 / freq  # 计算周期
            if duty <= 0:  # 如果占空比为0，则关闭输出并等待
                try:
                    self.pin_fwd.set_value(0)
                    self.pin_rev.set_value(0)
                except:
                    pass
                self._stop.wait(0.1)
                continue

            # 计算一个周期内高电平和低电平的持续时间
            on_time = period * (duty / 100.0)
            off_time = period - on_time
            try:
                # 根据方向控制不同的GPIO引脚输出高低电平
                if direction >= 0:  # 正转
                    self.pin_rev.set_value(0)
                    self.pin_fwd.set_value(1)  # 输出高电平
                    if self._stop.wait(on_time):
                        break  # 等待on_time，如果中途收到停止信号则退出
                    self.pin_fwd.set_value(0)  # 输出低电平
                    if self._stop.wait(off_time):
                        break
                else:  # 反转
                    self.pin_fwd.set_value(0)
                    self.pin_rev.set_value(1)
                    if self._stop.wait(on_time):
                        break
                    self.pin_rev.set_value(0)
                    if self._stop.wait(off_time):
                        break
            except:  # 异常处理，防止程序崩溃
                if self._stop.wait(0.05):
                    break


def temp_to_speed(temp, t_min=20.0, t_max=35.0):
    """
    函数功能：将温度值线性映射到风扇速度（0-100的占空比）。
    - 低于最低温度(t_min)，风扇不转。
    - 高于最高温度(t_max)，风扇满速。
    - 在两者之间，速度随温度线性增加。
    """
    if temp <= t_min:
        return 0
    if temp >= t_max:
        return 100
    return int((temp - t_min) / (t_max - t_min) * 100)


# ##########################################################################
# ####################          主控制器类封装          ####################
# ##########################################################################
class IntelligentFanController:
    """
    封装所有风扇控制功能的主控制器类。
    这个类管理着硬件（摄像头、舵机、风扇、传感器）、软件（人脸识别、语音识别）
    以及它们之间的多线程协作逻辑，并支持在运行时通过语音指令优雅地关闭。
    """

    def __init__(self, tts_instance, asr_instance, sensor_manager):
        print("  - [Fan] 正在初始化风扇控制器...")
        self.tts = tts_instance  # 语音合成实例，用于播报
        self.asr = asr_instance  # 语音识别实例，用于监听指令

        # 初始化人脸检测器
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            min_detection_confidence=0.6  # 设置最低检测置信度
        )
        self.camera = Camera.Camera()  # 初始化摄像头对象
        self.servo_data = yaml_handle.get_yaml_data(
            yaml_handle.servo_file_path
        )  # 加载舵机配置文件
        self.board = rrc.Board()  # 初始化机器人主控板
        self.ctl = Controller(self.board)  # 初始化舵机控制器
        # 初始化风扇控制的GPIO引脚
        self.chip = gpiod.Chip("gpiochip4")
        self.fanPin1 = self.chip.get_line(24)
        self.fanPin1.request(
            consumer="pin1", type=gpiod.LINE_REQ_DIR_OUT
        )  # 设置为输出模式
        self.fanPin2 = self.chip.get_line(22)
        self.fanPin2.request(consumer="pin2", type=gpiod.LINE_REQ_DIR_OUT)

        # 必须传入一个有效的传感器管理器实例
        if sensor_manager is None:
            raise ValueError(
                "IntelligentFanController 必须提供一个有效的 SensorManager 实例！"
            )
        self.sensor_manager = sensor_manager

        # 初始化软件PWM风扇控制器
        self.pwm_fan = SoftwarePWM(self.fanPin1, self.fanPin2, freq=100)

        # 多线程管理
        self.stop_event = threading.Event()  # 全局停止事件，用于通知所有线程退出
        self.control_thread = None  # 运动控制线程
        self.asr_thread = None  # 语音监听线程

        # 状态变量
        self.face_center_x, self.face_center_y = None, None  # 检测到的人脸中心坐标
        self.last_face_detected_time = 0  # 上次检测到人脸的时间戳
        self.servo1_pulse = 1600  # 头部上下舵机初始位置
        self.servo2_pulse = self.servo_data["servo2"]  # 头部左右舵机初始位置
        self.NO_FACE_TIMEOUT = 15.0  # 未检测到人脸的超时时间（秒）

        # 加载相机校准参数以进行图像畸变矫正
        try:
            param_data = np.load(calibration_param_path + ".npz")
            mtx, dist = param_data["mtx_array"], param_data["dist_array"]
            newcameramtx, _ = cv2.getOptimalNewCameraMatrix(
                mtx, dist, (640, 480), 0, (640, 480)
            )
            self.mapx, self.mapy = cv2.initUndistortRectifyMap(
                mtx, dist, None, newcameramtx, (640, 480), 5
            )
        except FileNotFoundError:
            # 如果校准文件不存在，则不进行矫正
            self.mapx, self.mapy = None, None
        print("  - [Fan] 风扇控制器初始化完成")

    # ############################ 内部逻辑函数 (保持不变) ############################
    def _detect_face(self, img):
        """在图像中检测最大的人脸，并返回其中心坐标"""
        img_h, img_w = img.shape[:2]
        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转化为RGB格式
        results = self.face_detection.process(image_rgb)  # 进行人脸检测
        if results.detections:
            max_area, target_bbox = 0, None
            # 遍历所有检测到的人脸，找到面积最大的那一个
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                bbox = (
                    int(bboxC.xmin * img_w),
                    int(bboxC.ymin * img_h),
                    int(bboxC.width * img_w),
                    int(bboxC.height * img_h),
                )
                area = bbox[2] * bbox[3]
                if area > max_area:
                    max_area, target_bbox = area, bbox
            if target_bbox:
                # 返回最大人脸的中心点坐标
                return (
                    target_bbox[0] + target_bbox[2] // 2,
                    target_bbox[1] + target_bbox[3] // 2,
                )
        return None, None  # 未检测到人脸

    def _control_loop(self):
        """
        独立的运动和风扇控制线程。
        根据是否检测到人脸，执行追踪或扫描，并根据温度调节风扇。
        """
        d_pulse, img_center_x = 20, 320
        while not self.stop_event.is_set():  # 循环直到收到停止信号
            if self.face_center_x is not None:  # 如果检测到人脸
                # --- 追踪模式 ---
                d_pulse = 20
                # PID控制的简化版：根据人脸位置与画面中心的偏差，调整头部左右舵机
                if abs(self.face_center_x - img_center_x) > 20:
                    self.servo2_pulse += (
                        d_pulse if self.face_center_x < img_center_x else -d_pulse
                    )
                self.servo2_pulse = max(
                    1000, min(2000, self.servo2_pulse)
                )  # 限制舵机范围
                self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 50)  # 执行舵机转动

                # 将头部舵机位置映射到手部舵机位置，实现手部动作联动
                hand_servo_pulse = int(
                    Misc.map(self.servo2_pulse, 1000, 2000, 600, 200)
                )
                self.ctl.set_bus_servo_pulse(16, 700, 1500)
                if self.stop_event.wait(1.5):
                    break
                if hand_servo_pulse < 500:
                    self.ctl.set_bus_servo_pulse(15, 200, 600)
                    self.ctl.set_bus_servo_pulse(14, hand_servo_pulse, 600)
                else:
                    self.ctl.set_bus_servo_pulse(15, hand_servo_pulse - 300, 600)
                    self.ctl.set_bus_servo_pulse(14, 445, 500)
                if self.stop_event.wait(0.6):
                    break

                # 获取温度并更新风扇速度
                temp = self.sensor_manager.get_temperature()
                speed = temp_to_speed(temp)
                self.pwm_fan.update(speed)
                print(
                    f"\r  - 追踪中 | 温度: {temp:.1f}°C | 风扇: {speed}% | 说“关闭风扇”可停止",
                    end="",
                )
            else:
                # --- 扫描模式 ---
                # 如果未检测到人脸，头部左右摆动进行扫描
                if self.servo2_pulse > 2000 or self.servo2_pulse < 1000:
                    d_pulse = -d_pulse  # 到达边界后反向
                self.servo2_pulse += d_pulse
                self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 60)
                self.pwm_fan.update(0)  # 扫描时关闭风扇
                print(f"\r  - 扫描中... | 说“关闭风扇”可停止。", end="      ")

            if self.stop_event.wait(0.05):
                break
        print("\n  - [Fan] 运动控制线程已结束")

    # ############################ ASR 监听线程 (核心修改) ############################
    def _asr_listener_thread(self):
        """
        独立的语音指令监听线程。
        通过将阻塞的asr()调用放到一个临时的子线程中，主监听循环可以定期检查全局停止事件，从而实现即时响应。
        """
        print("  - [Fan] 语音指令监听器已启动")

        # 内部函数，它将在一个临时线程中运行阻塞的asr()，并将结果放入队列
        def run_asr_in_thread(queue):
            result = self.asr.asr()  # 这是会阻塞的调用
            queue.put(result)

        while not self.stop_event.is_set():  # 只要没收到停止信号
            from queue import Queue

            asr_queue = Queue()  # 用于线程间通信的队列

            # 创建并启动一个临时线程来执行阻塞的asr()调用
            asr_runner = threading.Thread(
                target=run_asr_in_thread, args=(asr_queue,), daemon=True
            )
            asr_runner.start()

            # 主监听循环在这里等待，但会以0.1秒的频率醒来，检查stop_event
            while asr_runner.is_alive():
                if self.stop_event.wait(timeout=0.1):
                    # 如果在等待期间收到了外部停止信号，立刻退出整个监听线程
                    return

            # 如果asr_runner线程结束了，说明有识别结果了，从队列中取出结果
            asr_result = asr_queue.get()

            # 检查识别结果是否包含停止指令的关键词
            if asr_result and any(
                keyword in asr_result for keyword in ["停止", "关闭", "退出", "再见"]
            ):
                print(f"\n  - [Fan] 检测到停止指令: '{asr_result}'，正在关闭...")
                self.tts.tts("好的，风扇已关闭。")
                self.stop_event.set()  # 核心：设置全局停止事件，通知所有其他线程退出
                break  # 退出监听循环

        print("  - [Fan] 语音监听线程已结束")

    # ############################ 公共接口方法 (有修改) ############################
    def start(self):
        """启动智能风扇任务的主入口函数"""
        self.stop_event.clear()  # 重置停止事件
        self.tts.tts("智能风扇已启动，我将跟随你的步伐！")

        # 1. 初始化机器人姿态
        self.ctl.set_pwm_servo_pulse(1, self.servo1_pulse, 500)
        self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 500)
        AGC.runActionGroup("stand_slow")
        time.sleep(1)  # 等待站稳

        # 首次启动时，播报一次当前温度和风扇状态，提供更好的用户体验
        try:
            temp = self.sensor_manager.get_temperature()
            speed = temp_to_speed(temp)
            self.tts.tts(f"当前室温是{temp:.0f}度，风扇已为您自动调节到{speed}%档。")
        except Exception:
            self.tts.tts("让我来为你服务吧！")

        # 2. 打开摄像头
        self.camera.camera_open()

        # 3. 启动所有后台线程（运动控制和语音监听）
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.asr_thread = threading.Thread(
            target=self._asr_listener_thread, daemon=True
        )
        self.control_thread.start()
        self.asr_thread.start()

        self.last_face_detected_time = time.time()  # 初始化人脸检测时间戳

        # 4. 进入视觉处理主循环（运行在调用start()的线程中）
        while not self.stop_event.is_set():
            # 超时逻辑：如果长时间未检测到人脸，则自动退出任务
            if time.time() - self.last_face_detected_time > self.NO_FACE_TIMEOUT:
                self.tts.tts("好像没有人了，我先休息一下啦。")
                print(
                    f"\n  - [Fan] 超时 {self.NO_FACE_TIMEOUT} 秒未检测到人脸，自动退出"
                )
                self.stop_event.set()  # 设置停止事件，所有线程将退出
                break

            ret, img = self.camera.read()  # 读取摄像头图像
            if ret:
                frame = img.copy()
                # 如果有校准参数，则进行图像畸变矫正
                if self.mapx is not None:
                    frame = cv2.remap(frame, self.mapx, self.mapy, cv2.INTER_LINEAR)

                # 在当前帧进行人脸检测，并更新全局变量
                self.face_center_x, self.face_center_y = self._detect_face(frame)

                if self.face_center_x is not None:
                    # 如果检测到人脸，更新时间戳
                    self.last_face_detected_time = time.time()

                cv2.imshow("Intelligent Fan Vision", frame)  # 显示图像窗口
                # 按'q'键可手动退出
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.tts.tts("好的，下次再见！")
                    self.stop_event.set()
                    break
            else:
                time.sleep(0.01)  # 读取失败时稍作等待

        # 5. 主循环结束后，调用清理函数
        self.shutdown()

    def shutdown(self):
        """安全地停止所有线程和硬件资源，进行清理"""
        print("  - [Fan] 正在关闭风扇模块...")
        self.stop_event.set()  # 确保所有线程都能收到停止信号

        # 等待后台线程安全退出
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1)
        if self.asr_thread and self.asr_thread.is_alive():
            self.asr_thread.join(timeout=1)

        self.pwm_fan.stop()  # 停止风扇PWM
        self.camera.camera_close()  # 关闭摄像头
        cv2.destroyAllWindows()  # 关闭所有窗口
        # 让机器人恢复初始姿态
        self.ctl.set_pwm_servo_pulse(1, self.servo1_pulse, 500)
        self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 500)
        AGC.runActionGroup("stand_slow")
        print("  - [Fan] 风扇模块已安全关闭")


# ##########################################################################
# ####################     模块外部调用接口与测试入口     ####################
# ##########################################################################
def start_fan_task(tts_instance, asr_instance, sensor_manager):
    """
    供 main.py 调用的唯一入口函数。
    它封装了控制器的创建和启动过程，并处理了异常，确保任务结束后能安全返回主程序。
    """
    print("\n>>> 进入智能风扇任务模块 <<<")
    controller = IntelligentFanController(tts_instance, asr_instance, sensor_manager)
    try:
        controller.start()  # 启动任务
    except KeyboardInterrupt:  # 捕获Ctrl+C中断
        print("\n  - [Fan] 任务被用户中断。")
        controller.shutdown()
    except Exception as e:  # 捕获其他未知错误
        print(f"  - [Fan] 发生未知错误: {e}")
        controller.shutdown()
    print(">>> 智能风扇任务结束，返回主程序。 <<<")


if __name__ == "__main__":
    """
    如果直接运行此脚本 (python fan.py)，则进入模块的独立测试模式。
    这样可以方便地在不启动完整主程序的情况下，单独调试风扇功能。
    """
    print("=" * 30)
    print("  进入 IntelligentFan 模块独立测试模式")
    print("=" * 30)

    from speech import speech  # 仅在测试时导入相关模块
    import sensors

    class MockASR:
        """一个模拟的ASR类，用于测试"""

        def __init__(self):
            self.real_asr = speech.RealTimeASR()
            print("在唤醒机器人后说出 '关闭' 来测试语音停止功能。")

        def asr(self):
            # 直接调用真实的asr，因为在测试场景下我们希望它能正常工作
            return self.real_asr.asr()

    # 在测试时，创建真实的TTS实例和模拟的ASR实例
    test_tts = speech.RealTimeTTS()
    test_asr = MockASR()

    # 在测试模式下，需要手动处理唤醒词逻辑
    from speech import awake

    kws = awake.WonderEchoPro("/dev/ttyUSB0")
    print("等待唤醒词...")
    kws.start()
    if kws.wakeup():  # 如果检测到唤醒词
        # 唤醒后，调用模块的入口函数开始测试
        start_fan_task(test_tts, test_asr, sensors.SensorManager())
    kws.exit()  # 退出唤醒词服务
