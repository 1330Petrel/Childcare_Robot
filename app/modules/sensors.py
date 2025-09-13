"""
简要:
    传感器管理模块。封装所有硬件传感器（如 IMU、AHT10 温湿度传感器）的初始化、读取与关闭，
    为上层应用提供统一、安全、简单的接口，避免各模块直接操作底层硬件带来的冲突与资源泄露。

功能:
    - 统一资源管理：集中打开与关闭传感器资源（I2C、串口/板卡等），确保在程序生命周期内只有此管理器负责占用与释放。
    - 高层接口：提供温度、湿度、姿态角度、是否躺倒等便捷方法，隐藏底层通信细节与重试/容错逻辑。
    - 容错与降级：在硬件不可用时返回合理默认值并打印警告，避免上层业务因单一传感器失败而崩溃。
    - 设备生命周期：提供 open_resources 和 close_resources，便于主程序在启动/退出时集中调用资源分配与释放。

创新点:
    - 资源独占与协调：通过集中管理串口/ I2C/板卡等硬件接口，避免多个模块并发打开同一串口导致的冲突或异常行为。
    - 安全降级策略：在初始化或读取失败时采用默认值与清晰日志，保证系统在传感器异常情况下仍可安全运行。
    - 易用性与可替换性：将低级驱动（AHT10、IMU）与高层接口解耦，便于替换硬件和可扩展性。
"""

import math
import time
import smbus  # I2C总线通信库
import hiwonder.ros_robot_controller_sdk as rrc  # 用于IMU通信
import hiwonder.ActionGroupControl as AGC


class AHT10:
    """
    AHT10温湿度传感器的底层驱动类。
    负责通过I2C总线与传感器直接通信，并解析返回的原始数据。
    """

    # AHT10传感器的I2C命令
    CONFIG = [0x08, 0x00]  # 配置命令
    MEASURE = [0x33, 0x00]  # 测量命令

    def __init__(self, bus=1, addr=0x38):
        """
        初始化AHT10传感器。
        :param bus: I2C总线号，默认是1。
        :param addr: AHT10传感器的I2C地址，默认是0x38。
        """
        self.bus = smbus.SMBus(bus)  # 初始化I2C总线
        self.addr = addr
        time.sleep(0.2)  # 等待传感器稳定

    def close(self):
        """关闭I2C总线连接。"""
        self.bus.close()
        time.sleep(0.2)

    def getData(self):
        """
        从AHT10读取一次温湿度数据。
        :return: 一个包含(温度, 湿度)的元组。如果读取失败，则返回一个默认值。
        """
        try:
            # 向传感器发送测量指令
            self.bus.write_i2c_block_data(self.addr, 0xAC, self.MEASURE)
            time.sleep(0.5)  # 等待测量完成
            # 从传感器读取6个字节的数据
            data = self.bus.read_i2c_block_data(self.addr, 0x00, 6)

            # --- 数据解析 ---
            # 根据AHT10数据手册的公式进行计算
            # 温度计算
            temp = ((data[3] & 0x0F) << 16) | (data[4] << 8) | data[5]
            ctemp = ((temp * 200) / 1048576) - 50
            # 湿度计算
            hum = ((data[1] << 16) | (data[2] << 8) | data[3]) >> 4
            chum = int(hum * 100 / 1048576)

            return (ctemp, chum)
        except Exception as e:
            # 如果通信或计算出错，打印警告并返回一个安全的默认值
            print(f"    - [警告] 读取AHT10失败: {e}")
            return (25.0, 50.0)


class SensorManager:
    """
    一个统一的传感器管理器类，负责所有传感器硬件的生命周期管理。
    它的设计目的是将硬件的复杂初始化和关闭过程封装起来，
    并为上层逻辑提供简单、一致的接口来获取传感器数据。
    """

    def __init__(self):
        """初始化管理器，此时不打开任何硬件资源，仅设置占位符。"""
        self.board = None  # IMU主板的实例
        self.aht10 = None  # AHT10传感器的实例
        print("  - [SensorManager] 已创建，等待资源打开...")

    def open_resources(self):
        """
        打开所有需要的硬件接口。这个方法应该在主程序开始时调用一次。
        包含了异常处理，确保某个硬件的失败不会导致整个程序崩溃。
        """
        print("  - [SensorManager] 正在打开硬件资源...")
        try:
            self.board = rrc.Board()  # 初始化IMU主板连接
            self.board.enable_reception()  # 允许接收数据
            print("    - IMU 主板连接成功")
        except Exception as e:
            print(f"    - [警告] 无法初始化IMU主板: {e}")

        try:
            self.aht10 = AHT10()  # 初始化AHT10传感器
            print("    - AHT10 I2C总线打开成功")
        except Exception as e:
            print(f"    - [警告] 无法初始化AHT10传感器: {e}")

    def close_resources(self):
        """
        关闭所有已打开的硬件接口。这个方法必须在主程序结束时调用，以确保资源被正确释放。
        """
        print("  - [SensorManager] 正在关闭硬件资源...")
        if self.aht10:
            self.aht10.close()
            print("    - AHT10 I2C总线已关闭")

        if self.board:
            self.board = None
            print("    - IMU 主板连接已释放")

    # --- 公共接口方法 ---
    # 以下方法是提供给外部模块调用的高级接口

    def get_temperature(self):
        """获取室内温度。"""
        if not self.aht10:
            return 25.0  # 如果硬件未就绪，返回一个合理的默认值
        try:
            ctemp, _ = self.aht10.getData()
            print(f"  - [SensorManager] 读取到温度: {ctemp:.1f}°C")
            return round(ctemp, 1)  # 返回四舍五入到一位小数的结果
        except Exception as e:
            print(f"  - [SensorManager] 读取AHT10失败: {e}")
            return 25.0

    def get_humidity(self):
        """获取室内湿度。"""
        if not self.aht10:
            return 50.0  # 如果硬件未就绪，返回默认值
        try:
            _, chum = self.aht10.getData()
            print(f"  - [SensorManager] 读取到湿度: {chum}%")
            return round(chum, 1)
        except Exception as e:
            print(f"  - [SensorManager] 读取AHT10失败: {e}")
            return 50.0

    def get_temperature_and_humidity(self):
        """同时获取温湿度，效率比分别调用两次要高。"""
        if not self.aht10:
            return (25.0, 50.0)  # 如果硬件未就绪，返回默认值
        try:
            ctemp, chum = self.aht10.getData()
            print(f"  - [SensorManager] 读取到温度: {ctemp:.1f}°C, 湿度: {chum}%")
            return (round(ctemp, 1), round(chum, 1))
        except Exception as e:
            print(f"  - [SensorManager] 读取AHT10失败: {e}")
            return (25.0, 50.0)

    def get_pose_angle(self):
        """
        使用IMU获取机器人当前的前后倾斜角度。
        :return: 角度值，通常-180到180度。站立时约-90度。
        """
        if not self.board:
            return -90  # 如果IMU未就绪，返回站立时的默认角度
        count = 0
        try:
            # 连续读取多次以获得一个相对稳定的值
            while True:
                accel_date = self.board.get_imu()
                if accel_date:
                    count += 1
                    if count > 10:  # 丢弃前10个不稳定的读数
                        # 使用atan2计算倾斜角度，这里accel_date[0]是Z轴，accel_date[2]是X轴
                        angle_y = int(
                            math.degrees(math.atan2(accel_date[0], accel_date[2]))
                        )
                        print(f"  - [SensorManager] 读取到姿态角度: {angle_y}")
                        return angle_y
        except Exception as e:
            print(f"  - [SensorManager] 获取姿态失败: {e}")
        return -90

    def is_lying_down(self):
        """
        一个高级判断函数，判断机器人当前是否是躺着的状态。
        :return: 如果是躺着（面朝上或面朝下），返回True，否则返回False。
        """
        angle = self.get_pose_angle()
        # 角度接近0度（面朝下）或绝对值接近180度（面朝上）时，判断为躺倒
        if abs(angle) < 10 or abs(angle) > 160:
            return True
        return False

    def init_pose(self):
        """初始化机器人姿态，让机器人头部回中并执行站立动作。"""
        # 将头部舵机（1号和2号）转到中间位置（脉宽1500us）
        AGC.ctl.set_pwm_servo_pulse(1, 1500, 500)
        AGC.ctl.set_pwm_servo_pulse(2, 1500, 500)
        AGC.runActionGroup("stand")  # 执行预设的“站立”动作组

    def stand_up(self):
        """
        智能站立功能。
        它会先检测机器人是向前摔倒还是向后摔倒，然后执行对应的站立动作。
        """
        print("  - [SensorManager] 进入智能站立模式...")
        angle = self.get_pose_angle()

        # 根据角度判断摔倒方向
        if abs(angle) < 10:  # 角度接近0，面部朝下
            print("  - [SensorManager] 判断为面部朝下，执行 stand_up_front...")
            AGC.runActionGroup("stand_up_front")
        elif abs(angle) > 160:  # 角度接近180，面部朝上
            print("  - [SensorManager] 判断为面部朝上，执行 stand_up_back...")
            AGC.runActionGroup("stand_up_back")
        else:  # 其他角度，认为没有躺倒
            print("  - [SensorManager] 机器人当前并未躺倒，无需站立")

        AGC.runActionGroup("stand")  # 无论如何，最后都执行一次站立动作以确保姿态稳定
