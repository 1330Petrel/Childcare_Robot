"""
简要:
    智能风扇控制模块（IntelligentFanController）。集成摄像头人脸检测、AHT10 温湿度传感、
    软件 PWM 风扇驱动、舵机与动作组联动及多线程控制，面向工程化部署的自动跟随与温控风扇解决方案。
提示: 此为未合并到主程序的独立函数，完整版在 app/modules/fan.py
"""

import cv2
import time
import threading
import numpy as np
import mediapipe as mp
import gpiod
import smbus
import hiwonder.ros_robot_controller_sdk as rrc
from hiwonder.Controller import Controller
import hiwonder.Misc as Misc
import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle
from hiwonder.CalibrationConfig import *

# ##########################################################################
# ####################      辅助类与函数 (硬件抽象层)      ####################
# ##########################################################################


class AHT10:
    """AHT10 温湿度传感器I2C通信类"""

    MEASURE = [0x33, 0x00]  # 测量指令

    def __init__(self, bus=1, addr=0x38):
        """初始化I2C总线并校准传感器"""
        self.bus = smbus.SMBus(bus)
        self.addr = addr
        time.sleep(0.2)

    def getData(self):
        """
        从传感器获取一次温度和湿度读数。
        :return: (温度, 湿度) 元组。如果读取失败，则返回默认值 (25.0, 50)。
        """
        try:
            # 发送测量指令 0xAC
            self.bus.write_i2c_block_data(self.addr, 0xAC, self.MEASURE)
            time.sleep(0.5)  # 等待测量完成
            # 读取6个字节的原始数据
            data = self.bus.read_i2c_block_data(self.addr, 0x00, 6)

            # 根据数据手册进行位运算，解析出温度和湿度
            temp_raw = ((data[3] & 0x0F) << 16) | (data[4] << 8) | data[5]
            temp_c = ((temp_raw * 200) / 1048576) - 50

            hum_raw = ((data[1] << 16) | (data[2] << 8) | data[3]) >> 4
            hum_percent = int(hum_raw * 100 / 1048576)

            return (temp_c, hum_percent)
        except Exception as e:
            # print(f"警告: 读取AHT10传感器失败: {e}")
            return (25.0, 50)  # 在异常情况下返回一个安全的默认值


class SoftwarePWM:
    """使用独立线程实现GPIO引脚的软件PWM控制，用于精确控制风扇转速"""

    def __init__(self, pin_fwd, pin_rev, freq=100):
        self.pin_fwd, self.pin_rev = pin_fwd, pin_rev
        self.freq, self.duty = freq, 0  # 频率(Hz) 和 占空比(0-100)
        self.direction = 1  # 1 正向, -1 反向
        self._lock = threading.Lock()  # 线程锁，用于安全地更新占空比
        self._stop = threading.Event()  # 线程停止事件
        # 启动后台PWM生成线程
        self._thread = threading.Thread(target=self._pwm_loop, daemon=True)
        self._thread.start()

    def update(self, duty, direction=1, freq=None):
        """线程安全地更新PWM的占空比"""
        with self._lock:
            self.duty = max(0, min(100, int(duty)))  # 将占空比限制在0-100之间
            self.direction = 1 if direction >= 0 else -1
            if freq is not None:
                self.freq = freq

    def stop(self):
        """停止PWM线程并关闭GPIO引脚"""
        self._stop.set()  # 发送停止信号
        if self._thread.is_alive():
            self._thread.join(timeout=1)  # 等待线程结束
        try:
            # 确保引脚处于低电平状态
            self.pin_fwd.set_value(0)
            self.pin_rev.set_value(0)
        except:
            pass

    def _pwm_loop(self):
        """在后台线程中运行的PWM信号生成循环"""
        while not self._stop.is_set():
            with self._lock:
                duty = self.duty
                direction = self.direction
                freq = max(1, int(self.freq))

            period = 1.0 / freq  # 计算PWM周期
            if duty <= 0:
                try:
                    self.pin_fwd.set_value(0)
                    self.pin_rev.set_value(0)
                except:
                    pass
                self._stop.wait(0.1)  # 如果占空比为0，则低功耗等待
                continue

            # 计算一个周期内的高电平和低电平时间
            on_time = period * (duty / 100.0)
            off_time = period - on_time

            try:
                if direction >= 0:
                    # 正向：fwd PWM，高时 fwd=1, rev=0
                    self.pin_rev.set_value(0)
                    self.pin_fwd.set_value(1)
                    if self._stop.wait(on_time):
                        break
                    self.pin_fwd.set_value(0)
                    if self._stop.wait(off_time):
                        break
                else:
                    # 反向：rev PWM，高时 rev=1, fwd=0
                    self.pin_fwd.set_value(0)
                    self.pin_rev.set_value(1)
                    if self._stop.wait(on_time):
                        break
                    self.pin_rev.set_value(0)
                    if self._stop.wait(off_time):
                        break
            except Exception:
                # 如果GPIO操作失败，短暂等待后重试
                if self._stop.wait(0.05):
                    break


def temp_to_speed(temp, t_min=25.0, t_max=38.0):
    """将温度值线性映射到风扇转速 (0-100)"""
    if temp <= t_min:
        return 0
    if temp >= t_max:
        return 100
    return int((temp - t_min) / (t_max - t_min) * 100)


# ##########################################################################
# ####################          主控制器类封装          ####################
# ##########################################################################


class IntelligentFanController:
    """封装所有功能的主控制器类"""

    def __init__(self):
        """
        [对象初始化函数 init]
        创建所有硬件和软件模块的实例，并设置初始状态。
        此阶段不执行任何物理动作。
        """
        # 1. 视觉模块初始化
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            min_detection_confidence=0.5
        )
        self.my_camera = Camera.Camera()

        # 2. 机器人控制模块初始化
        self.servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)
        self.board = rrc.Board()
        self.ctl = Controller(self.board)

        # 3. 风扇与传感器模块初始化
        self.chip = gpiod.Chip("gpiochip4")
        self.fanPin1 = self.chip.get_line(24)
        self.fanPin1.request(consumer="pin1", type=gpiod.LINE_REQ_DIR_OUT)
        self.fanPin2 = self.chip.get_line(22)
        self.fanPin2.request(consumer="pin2", type=gpiod.LINE_REQ_DIR_OUT)
        self.aht10 = AHT10()
        self.pwm_fan = SoftwarePWM(self.fanPin1, self.fanPin2, freq=100)

        # 4. 状态变量初始化
        self.robot_is_running = False  # 主循环运行标志
        self.control_thread = None  # 用于硬件控制的后台线程
        self.face_center_x, self.face_center_y = None, None  # 人脸坐标
        self.last_face_detected_time = time.time()  # 超时计时器
        self.servo1_pulse = 1600  # 头部上下舵机脉宽 (垂直)
        self.servo2_pulse = self.servo_data["servo2"]  # 头部左右舵机脉宽 (水平)
        self.NO_FACE_TIMEOUT = 15.0  # 未检测到人脸的超时秒数
        print("控制器对象初始化完成。")

    def _detect_face(self, img):
        """
        [私有感知模块] - 在图像中检测最大的人脸，并返回其中心坐标。
        """
        img_h, img_w = img.shape[:2]
        image_rgb = cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(image_rgb)

        if results.detections:
            max_area, target_bbox = 0, None
            # 遍历所有检测到的人脸，找到面积最大的那个
            for detection in results.detections:
                # 设置一个边界框，接收所有的框的xywh及关键点信息
                bboxC = detection.location_data.relative_bounding_box
                # 将边界框的坐标点,宽,高从比例坐标转换成像素坐标
                bbox = (
                    int(bboxC.xmin * img_w),
                    int(bboxC.ymin * img_h),
                    int(bboxC.width * img_w),
                    int(bboxC.height * img_h),
                )
                # 在每一帧图像上绘制矩形框
                # cv2.rectangle(img, bbox, (0, 255, 0), 2)
                area = bbox[2] * bbox[3]
                if area > max_area:
                    max_area, target_bbox = area, bbox

            if target_bbox:
                # 返回最大人脸的中心点坐标
                return (
                    target_bbox[0] + target_bbox[2] // 2,
                    target_bbox[1] + target_bbox[3] // 2,
                )

        return None, None  # 如果没有检测到人脸，返回None

    def _control_loop(self):
        """
        [私有执行模块] - 在后台线程中运行，负责所有物理硬件的控制。
        """
        d_pulse, img_center_x = 10, 320  # 头部扫描步长 和 图像水平中心

        while self.robot_is_running:
            if self.face_center_x is not None:
                d_pulse = 10
                # --- 状态: 检测到人脸 ---
                # 1. 头部追踪: 简易的比例控制，使人脸保持在画面中央
                if abs(self.face_center_x - img_center_x) > 50:
                    self.servo2_pulse += (
                        d_pulse if self.face_center_x < img_center_x else -d_pulse
                    )
                self.servo2_pulse = max(
                    1000, min(2000, self.servo2_pulse)
                )  # 限制脉宽范围
                self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 50)

                # 2. 手部联动: 将头部舵机脉宽映射到手部舵机脉宽
                hand_servo_pulse = int(
                    Misc.map(self.servo2_pulse, 1000, 2000, 600, 200)
                )
                self.ctl.set_bus_servo_pulse(16, 700, 1500)
                time.sleep(1.5)
                if hand_servo_pulse < 500:
                    self.ctl.set_bus_servo_pulse(15, 200, 600)
                    self.ctl.set_bus_servo_pulse(14, hand_servo_pulse, 600)
                    time.sleep(0.6)
                else:
                    self.ctl.set_bus_servo_pulse(15, hand_servo_pulse - 300, 600)
                    self.ctl.set_bus_servo_pulse(14, 445, 500)
                    time.sleep(0.6)

                # 3. 风扇温控: 读取温度并更新风扇转速
                temp, _ = self.aht10.getData()
                speed = temp_to_speed(temp)
                self.pwm_fan.update(speed)

                # 打印实时状态
                print(
                    f"\r温度: {temp:.1f}°C | 风扇: {speed}%",
                    end="",
                )
            else:
                # --- 状态: 未检测到人脸 ---
                # 1. 头部扫描: 左右往复运动以寻找目标
                if self.servo2_pulse > 2000 or self.servo2_pulse < 1000:
                    d_pulse = -d_pulse
                self.servo2_pulse += d_pulse
                self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 60)

                # 2. 关闭风扇
                self.pwm_fan.update(0)
                print(f"\r扫描中... 风扇已关闭", end="      ")

            time.sleep(0.05)  # 控制循环频率，避免CPU占用过高

    def start(self):
        """
        [启动函数] - 初始化机器人姿态，并启动所有后台服务和主循环。
        """
        print("正在启动机器人...")

        # 0. 读取标定参数，进行图像畸变矫正
        param_data = np.load(calibration_param_path + ".npz")
        mtx = param_data["mtx_array"]
        dist = param_data["dist_array"]
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(
            mtx, dist, (640, 480), 0, (640, 480)
        )
        mapx, mapy = cv2.initUndistortRectifyMap(
            mtx, dist, None, newcameramtx, (640, 480), 5
        )

        # 1. 初始化机器人姿态
        self.ctl.set_pwm_servo_pulse(1, self.servo1_pulse, 500)
        self.ctl.set_pwm_servo_pulse(2, self.servo2_pulse, 500)
        AGC.runActionGroup("stand_slow")  # 执行站立动作组

        # 2. 打开摄像头
        self.my_camera.camera_open()

        # 3. 启动后台控制线程
        self.robot_is_running = True
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()

        self.last_face_detected_time = time.time()
        print(
            f"机器人启动成功！如果 {self.NO_FACE_TIMEOUT} 秒内未检测到人脸，将自动退出。"
        )

        # 4. 进入主循环 (只负责图像处理)
        while True:
            # 检查是否超时
            if time.time() - self.last_face_detected_time > self.NO_FACE_TIMEOUT:
                print(f"\n超时 {self.NO_FACE_TIMEOUT} 秒未检测到人脸，程序自动退出。")
                break

            # 从摄像头读取一帧图像
            ret, img = self.my_camera.read()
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

                # 调用感知模块，更新全局的人脸坐标
                self.face_center_x, self.face_center_y = self._detect_face(img)

                # 如果检测到人脸，重置超时计时器
                if self.face_center_x is not None:
                    self.last_face_detected_time = time.time()
            else:
                time.sleep(0.01)

    def shutdown(self):
        """
        [重置/清理函数 shutdown] - 安全地停止所有硬件和服务，释放资源。
        """
        print("\n正在关闭程序并清理资源...")
        # 1. 设置标志位，停止后台线程循环
        self.robot_is_running = False

        # 2. 等待后台线程安全退出
        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1)

        # 3. 停止并清理风扇PWM
        self.pwm_fan.stop()

        # 4. 关闭摄像头
        self.my_camera.camera_close()

        print("清理完成，程序已退出。")


# ##########################################################################
# ####################           主程序入口           ####################
# ##########################################################################

if __name__ == "__main__":
    # 1. 创建控制器实例
    fan_controller = IntelligentFanController()

    try:
        # 2. 启动主程序逻辑
        fan_controller.start()
    except KeyboardInterrupt:
        # 捕获用户按下的 Ctrl+C，进行友好提示
        print("\n程序被用户中断")
    finally:
        # 3. 无论程序是正常退出还是异常中断，都必须执行清理操作
        fan_controller.shutdown()
