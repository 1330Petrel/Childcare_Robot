# 环境光感应控制模块。实时读取光敏传感器状态，基于光照变化控制超声波模块上的 RGB 灯与蜂鸣器。
# 后台守护线程以实现非阻塞的长期运行。


import time
import threading
import gpiod  # 与GPIO引脚交互
import hiwonder.ros_robot_controller_sdk as rrc  # 机器人ROS控制器SDK
from hiwonder.Controller import Controller  # 舵机控制器
import hiwonder.Sonar as Sonar  # 超声波传感器控制模块
import hiwonder.ActionGroupControl as AGC
import hiwonder.yaml_handle as yaml_handle


# 从配置文件加载舵机的初始位置数据
servo_data = yaml_handle.get_yaml_data(yaml_handle.servo_file_path)

# 初始化主控板和舵机控制器
board = rrc.Board()
ctl = Controller(board)


def initMove():
    """
    函数功能：初始化机器人的姿态。
    """
    # 控制1号舵机（头部上下）和2号舵机（头部左右）转到初始位置
    ctl.set_pwm_servo_pulse(1, 1500, 500)
    ctl.set_pwm_servo_pulse(2, servo_data["servo2"], 500)
    AGC.runActionGroup("lift_up")


# 初始化状态标志变量 st。用于防止程序因光线状态不变而反复触发响应动作。
# st = 0 表示当前是“亮”状态， st = 1 表示当前是“暗”状态。
st = 0

# 初始化超声波传感器对象
s = Sonar.Sonar()
s.setRGBMode(0)  # 设置RGB灯为手动控制模式
s.setRGB(1, (0, 0, 0))  # 关闭1号RGB灯
s.setRGB(0, (0, 0, 0))  # 关闭0号RGB灯

# --- GPIO初始化 ---
chip = gpiod.Chip("gpiochip4")
# 获取芯片上的8号引脚，该引脚连接了光敏传感器
light = chip.get_line(8)
# 请求使用该引脚。
# consumer: 为这个使用者命名为'light'
# type: 设置为输入方向(gpiod.LINE_REQ_DIR_IN)
# flags: 启用内部上拉电阻(gpiod.LINE_REQ_FLAG_BIAS_PULL_UP)。
#        这意味着当传感器未将引脚拉低时，引脚默认读取为高电平(1)。
light.request(
    consumer="light", type=gpiod.LINE_REQ_DIR_IN, flags=gpiod.LINE_REQ_FLAG_BIAS_PULL_UP
)


def move():
    """
    函数功能：在一个无限循环中持续检测光敏传感器的状态，并根据状态变化控制灯和蜂鸣器。
    这个函数在一个独立的后台线程中运行。
    """
    global st

    while True:
        # 读取GPIO引脚的数字值（0或1）
        state = light.get_value()

        # 如果state为True（即值为1），表示检测到亮光
        if state:
            # 延时0.1秒，并再次读取，这是一个简单的“软件去抖”，以防信号干扰
            time.sleep(0.1)
            state = light.get_value()
            if state:
                # 检查状态标志st。只有当st不为0（即上一个状态是“暗”）时，才执行动作。
                # 这确保了从“暗”到“亮”的转换瞬间只触发一次动作。
                if st:
                    st = 0  # 将状态标志更新为“亮”状态(0)
                    # 设置蜂鸣器以1900Hz的频率鸣叫0.1秒，间隔0.9秒，重复1次
                    board.set_buzzer(1900, 0.1, 0.9, 1)
                    # 将超声波模块的两个RGB灯都设置为亮白色
                    s.setRGB(1, (255, 255, 255))
                    s.setRGB(0, (255, 255, 255))
        # 如果state为False（即值为0），表示环境变暗
        else:
            # 检查状态标志st。只有当st不为1（即上一个状态是“亮”）时，才执行动作。
            # 这确保了从“亮”到“暗”的转换瞬间只触发一次动作。
            if not st:
                st = 1  # 将状态标志更新为“暗”状态(1)
                # 关闭超声波模块的两个RGB灯
                s.setRGB(1, (0, 0, 0))
                s.setRGB(0, (0, 0, 0))

        # 短暂延时，避免循环占用过多CPU资源
        time.sleep(0.01)


# --- 线程启动 ---
# 将move函数放入一个后台线程中运行
th = threading.Thread(target=move)
# 设置为守护线程，这样当主程序退出时，该线程也会自动结束
th.daemon = True
th.start()


# --- 主程序入口 ---
if __name__ == "__main__":
    initMove()
    # 主线程进入一个无限循环，以便后台的检测线程可以持续工作
    while True:
        time.sleep(0.01)
