"""
简要:
    后台环境光线监控服务。以独立守护线程持续读取光敏传感器，基于软件滤波/防抖逻辑判断环境亮暗，
    在确认变暗时自动触发补光灯与语音提示；在确认变亮时关闭补光并恢复姿态。

功能:
    - 后台线程监控：以守护线程循环读取光敏GPIO并维护状态，不阻塞主程序。
    - 软件滤波与防抖：通过计数器确认连续暗（或亮）状态，避免因光线瞬间变化或传感器信号抖动而导致的误判。
    - 自动补光与提示：在确认暗后执行呼吸灯动画、抬头动作、开启补光灯并通过TTS提示用户；亮后自动关闭补光并复位。
    - 启停接口与资源清理：提供 start()/stop() 接口，安全停止线程并关闭灯光/恢复姿态，便于主程序统一管理生命周期。

创新点:
    - 软件层防抖：用连续计数确认机制代替简单阈值，兼顾响应速度与抗干扰能力。
    - 以动作与语音为闭环反馈：结合动作组（AGC）、RGB 呼吸灯与 TTS 提示，提供更自然的交互体验。
    - 资源友好与可中断设计：守护线程与可停止事件设计确保主程序优雅收尾，降低硬件占用与竞用风险。
"""

import time
import threading
import gpiod  # 用于通过GPIO与硬件交互
import hiwonder.Sonar as Sonar  # 超声波模块库，这里主要用它来控制RGB灯
import hiwonder.ActionGroupControl as AGC


class AmbientLightMonitor:
    """
    一个自包含的后台服务，用于监控环境光线。
    内置软件防抖逻辑，通过连续多次确认状态来避免因信号抖动导致的误判。
    当光线确认变暗时，它会自动开启补光灯并进行语音提醒。
    """

    def __init__(self, tts_instance):
        """
        初始化光线监控器。
        :param tts_instance: 从外部主程序传入的TTS（文本转语音）实例，用于语音播报。
        """
        print("  - [光线监控] 正在初始化服务...")
        self.tts = tts_instance

        # --- 硬件初始化 ---
        self.sonar = Sonar.Sonar()
        # 初始化时关闭所有RGB灯
        self.sonar.setRGBMode(0)  # 设置为手动控制模式
        self.sonar.setRGB(1, (0, 0, 0))  # 关闭灯1
        self.sonar.setRGB(0, (0, 0, 0))  # 关闭灯2

        try:
            # 初始化gpiod库，连接到指定的GPIO芯片
            self.chip = gpiod.Chip("gpiochip4")
            # 获取光敏传感器连接的GPIO引脚（这里是8号引脚）
            self.light_sensor_pin = self.chip.get_line(8)
            # 配置该引脚为输入模式，并启用上拉电阻
            self.light_sensor_pin.request(
                consumer="light_sensor",
                type=gpiod.LINE_REQ_DIR_IN,
                flags=gpiod.LINE_REQ_FLAG_BIAS_PULL_UP,
            )
            self.hardware_ok = True  # 标记硬件初始化成功
        except Exception as e:
            print(f"  - [错误] 初始化光敏传感器GPIO失败: {e}")
            self.hardware_ok = False  # 标记硬件初始化失败

        # --- 状态与线程管理 ---
        self.is_dark_reported = False  # 状态标志：是否已经报告过“天黑”了，防止重复提醒
        self._stop_event = threading.Event()  # 用于优雅地停止后台线程的事件
        self._monitor_thread = None  # 后台监控线程的引用

        # --- 【滤波优化】状态确认计数器 ---
        # 连续多少次读到“暗”状态才真正确认为环境变暗
        self.DARK_CONFIRMATION_THRESHOLD = 8
        # 当前连续读到“暗”状态的次数
        self.dark_counter = 0

        print("  - [光线监控] 服务初始化完成")

    def _monitor_loop(self):
        """
        在后台线程中运行的核心循环。
        这个循环负责周期性地读取传感器、更新状态并根据状态执行相应操作。
        """
        while not self._stop_event.is_set():  # 循环直到收到停止事件
            if not self.hardware_ok:
                # 如果硬件初始化失败，则线程不执行任何操作，仅等待1秒后重试
                self._stop_event.wait(1.0)
                continue

            # 步骤1. 读取当前瞬间的传感器状态 (硬件设计为：1代表暗, 0代表亮)
            is_currently_dark = self.light_sensor_pin.get_value() == 1

            # 步骤2. 【滤波优化】更新状态确认计数器，实现软件防抖
            if is_currently_dark:
                # 如果当前读到是暗的，计数器加一。使用min函数确保计数器不会超过阈值。
                self.dark_counter = min(
                    self.dark_counter + 1, self.DARK_CONFIRMATION_THRESHOLD
                )
            else:
                # 如果当前读到是亮的，计数器减一。使用max函数确保计数器不会低于0。
                self.dark_counter = max(0, self.dark_counter - 1)

            # 步骤3. 【滤波优化】根据计数器的稳定状态来做决策，而不是根据瞬时状态
            # 状态切换：确认从“亮”变为“暗”
            # 条件：计数器累加到满（>=阈值），并且还没有报告过“天黑”
            if (
                self.dark_counter >= self.DARK_CONFIRMATION_THRESHOLD
                and not self.is_dark_reported
            ):
                print("  - [光线监控] 确认环境变暗")

                # 执行一个创意的交互：呼吸灯效果，提示用户机器人正在响应
                for i in range(3):
                    if self._stop_event.is_set():
                        break  # 允许在动画效果播放期间中断线程
                    self.sonar.setRGB(1, (50, 50, 80))  # 设置柔和的蓝紫色灯
                    self.sonar.setRGB(0, (50, 50, 80))
                    time.sleep(0.3)
                    self.sonar.setRGB(1, (0, 0, 0))  # 熄灭
                    self.sonar.setRGB(0, (0, 0, 0))
                    time.sleep(0.3)

                # 进行语音提醒
                self.tts.tts("天有点黑了，记得要开灯哦。我帮你打开补光灯吧！")

                # 抬头并开启恒定的补光灯（柔和的白色）
                AGC.runActionGroup("lift_up")
                self.sonar.setRGB(1, (150, 150, 150))
                self.sonar.setRGB(0, (150, 150, 150))

                # 更新状态标志，防止在下个周期重复执行以上操作
                self.is_dark_reported = True

            # 状态切换：确认从“暗”变为“亮”
            # 条件：计数器递减到0，并且我们之前确实报告过“天黑”
            elif self.dark_counter == 0 and self.is_dark_reported:
                print("  - [光线监控] 确认环境已变亮")
                self.tts.tts("光线恢复啦，我先把补光灯关掉。")
                self.sonar.setRGB(1, (0, 0, 0))  # 关闭补光灯
                self.sonar.setRGB(0, (0, 0, 0))
                AGC.runActionGroup("lift_down")  # 低头恢复姿态

                # 重置状态标志，以便下次变暗时可以再次触发提醒
                self.is_dark_reported = False

            # 【滤波优化】缩短检查间隔，让计数器能更快地响应光线变化
            # 每1秒检查一次，这意味着需要连续8秒(1s * 8次)的黑暗才会触发开灯
            self._stop_event.wait(1)

        print("  - [光线监控] 监控线程已结束")

    def start(self):
        """
        函数功能：启动后台监控线程。
        这是一个公共接口，供外部程序调用。
        """
        if not self.hardware_ok:
            print("  - [光线监控] 硬件初始化失败，无法启动服务")
            return

        # 确保不会重复启动线程
        if not self._monitor_thread or not self._monitor_thread.is_alive():
            self._stop_event.clear()  # 清除停止标志
            self.dark_counter = 0  # 每次重新启动都重置计数器
            self.is_dark_reported = False  # 重置报告状态
            # 创建并启动守护线程（daemon=True），这样主程序退出时它也会自动退出
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop, daemon=True
            )
            self._monitor_thread.start()
            print("  - [光线监控] 后台服务已启动")

    def stop(self):
        """
        函数功能：安全地停止后台监控线程，并进行资源清理。
        """
        print("  - [光线监控] 正在停止服务...")
        self._stop_event.set()  # 发送停止信号给监控循环
        AGC.runActionGroup("stand")  # 恢复站立姿态
        if self._monitor_thread and self._monitor_thread.is_alive():
            # 等待线程结束，设置超时以防万一
            self._monitor_thread.join(timeout=1.0)

        try:
            # 确保在服务停止时关闭所有灯
            self.sonar.setRGB(1, (0, 0, 0))
            self.sonar.setRGB(0, (0, 0, 0))
        except:
            pass  # 忽略可能发生的硬件通信错误
        print("  - [光线监控] 服务已停止")


# ###################################### 独立测试入口 ######################################
if __name__ == "__main__":
    from speech import speech  # 仅用于独立测试时的模拟

    print("=" * 30)
    print("  进入光线监控模块独立测试模式")
    print(
        f"  请用手持续遮挡光敏传感器 {1.0 * AmbientLightMonitor.DARK_CONFIRMATION_THRESHOLD} 秒以上来模拟天黑"
    )
    print("  按 Ctrl+C 退出测试")
    print("=" * 30)

    # 创建一个模拟的TTS类，因为它依赖于外部传入
    class MockTTS:
        def tts(self, text):
            # 真实情况下这里会调用语音合成，测试时只打印出来
            print(f"[模拟语音]: {text}")

    mock_tts = MockTTS()

    # 实例化并启动服务
    light_service = AmbientLightMonitor(mock_tts)
    light_service.start()

    try:
        # 让主线程在这里阻塞，等待用户中断
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在退出测试...")
    finally:
        # 确保在退出前能正确停止服务
        light_service.stop()
