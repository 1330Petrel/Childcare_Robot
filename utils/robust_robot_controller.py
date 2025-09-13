"""
简要:
    RobustBoard：对 hiwonder.ros_robot_controller_sdk 的 Board 进行封装，提供一个具有自动重连能力的健壮串口控制器，
    适用于串口偶发断开（如 USB 松动）场景，保证上层应用在硬件短时异常下持续可用，避免了因暂时性连接问题导致的程序崩溃。

功能:
    - 在独立守护线程中周期性监测串口连接状态，检测到断开时自动尝试重连直到成功。
    - 提供线程安全的访问接口（例如 get_imu），在连接异常时返回 None 并触发重连逻辑。
    - 对外提供 close 方法以优雅停止监控线程并释放串口资源，避免程序退出时遗留资源占用。

创新点:
    - 自动重连机制：后台持续重连显著提高在不稳定硬件环境下的鲁棒性，大大增强了机器人程序的稳定性，减少人工干预。
    - 并发安全设计：通过线程锁保护底层 board 对象，确保监控线程与业务线程间的安全交互。
"""

import time
import threading
import hiwonder.ros_robot_controller_sdk as rrc


class RobustBoard:
    """
    一个具有自动重连功能的 Board 类。
    它包装了原始的 rrc.Board，提供了一个更稳定的接口，能够处理串口的意外断开和重连。
    """

    def __init__(self, device="/dev/ttyAMA0", baudrate=1000000, timeout=5):
        """
        类的构造函数，用于初始化所有参数和后台线程。
        :param device: 串口设备路径，例如 "/dev/ttyUSB0" 或 "/dev/ttyAMA0"。
        :param baudrate: 串口波特率。
        :param timeout: 串口通信超时时间。
        """
        # --- 基础配置 ---
        self.device = device
        self.baudrate = baudrate
        self.timeout = timeout

        # --- 核心对象与状态变量 ---
        self.board = None  # 用于存放原始的 rrc.Board 实例
        self.running = True  # 控制后台监控线程运行的标志
        self.reconnect_thread = None  # 后台重连监控线程的引用
        self.lock = (
            threading.Lock()
        )  # 线程锁，用于保护对 self.board 对象的并发访问，确保线程安全

        # --- 初始化操作 ---
        # 1. 首次尝试建立连接
        self._initialize_connection()

        # 2. 启动后台重连监控线程
        # 设置为守护线程(daemon=True)，这样当主程序退出时，该线程也会自动结束
        self.reconnect_thread = threading.Thread(
            target=self._monitor_connection, daemon=True
        )
        self.reconnect_thread.start()

    def _initialize_connection(self):
        """
        私有方法：负责初始化或重新初始化与机器人主控板的串口连接。
        :return: bool, True表示连接成功, False表示连接失败。
        """
        # 在创建新连接前，先尝试安全地关闭任何可能存在的旧连接
        if self.board:
            try:
                self.board.close()
            except:
                pass  # 忽略关闭旧连接时可能发生的错误

        # 尝试创建新的 rrc.Board 实例
        try:
            self.board = rrc.Board(self.device, self.baudrate, self.timeout)
            print(f"串口连接成功: {self.device}")
            return True
        except Exception as e:
            # 如果连接失败，打印错误信息，并将 self.board 设为 None
            print(f"串口连接失败: {e}")
            self.board = None
            return False

    def _monitor_connection(self):
        """
        私有方法：作为后台线程的核心循环。
        它会周期性地检查连接状态，并在检测到连接断开时，自动触发重连逻辑。
        """
        while self.running:
            # 使用线程锁，确保在检查和操作 self.board 时不会与其他线程冲突
            with self.lock:
                # --- 状态检查与处理 ---
                if self.board is None:
                    # 如果 board 实例不存在，说明连接已断开，需要尝试重连
                    print("检测到连接断开，尝试重连...")
                    self._initialize_connection()
                else:
                    # 如果 board 实例存在，执行一个“心跳”或“健康检查”操作来确认连接是否真的有效
                    try:
                        # 尝试获取IMU数据。这是一个很好的健康检查方法，因为它会进行一次完整的串口读写。
                        self.board.get_imu()
                    except Exception as e:
                        # 如果在健康检查中捕获到异常，判断是否是设备断开的特定错误
                        if "device disconnected" in str(e) or "multiple access" in str(
                            e
                        ):
                            print(f"检测到串口设备断开 ({e})，准备重连...")
                            # 将 self.board 设为 None 是关键一步。
                            # 这样，在下一次循环时，上面的 `if self.board is None:` 条件就会成立，从而触发重连。
                            self.board = None
                        else:
                            # 如果是其他类型的错误，仅打印出来，不立即判断为断开
                            print(f"IMU数据获取失败 (非断开错误): {e}")

            time.sleep(2)  # 每2秒检查一次连接状态，避免CPU占用过高

    def get_imu(self):
        """
        安全地获取IMU数据。
        这是暴露给外部调用的方法，它封装了错误处理和线程安全。
        :return: 返回IMU数据，如果连接断开或读取失败，则返回 None。
        """
        with self.lock:  # 确保在读取数据时，监控线程不会同时修改 self.board 对象
            if self.board is None:
                # 如果连接不存在，直接返回 None
                return None

            try:
                # 尝试从原始 board 对象获取数据
                return self.board.get_imu()
            except Exception as e:
                # 如果在获取数据时发生错误
                print(f"获取IMU数据时发生错误: {e}")
                # 同样检查是否是设备断开的错误
                if "device disconnected" in str(e) or "multiple access" in str(e):
                    # 如果是，将 self.board 设为 None，以便后台线程进行重连
                    self.board = None
                return None

    def close(self):
        """
        关闭连接并停止后台线程。
        在程序结束时应调用此方法以优雅地释放资源。
        """
        print("正在关闭串口控制器...")
        self.running = False  # 设置标志，让后台监控线程的 while 循环退出

        # 等待后台线程完全结束
        if self.reconnect_thread:
            self.reconnect_thread.join(timeout=1)

        if self.board:
            try:
                self.board.close()  # 关闭底层的串口连接
            except:
                pass  # 忽略关闭时可能发生的错误
        self.board = None
        print("控制器已关闭")
