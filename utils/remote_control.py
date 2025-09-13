"""
简要:
    基于 MQTT 的远程控制/监视客户端。该脚本为机器人提供一个简单的命令行控制工具，
    可向机器人下发"start" (启动监控) 或 "stop" (停止监控)，并订阅接收机器人的状态更新（包括实时监控网址、状态和时间戳）。
    在【任意】有网络连接的地方运行此脚本，即可远程控制和监视机器人。

功能:
    - 命令下发：通过发布 JSON 格式的消息到 COMMAND_TOPIC（robot/tonypi/command）发送 start/stop 类指令。
    - 状态接收：订阅 STATUS_TOPIC（robot/tonypi/status），解析并以友好格式显示机器人返回的状态信息（status、url、time 等）。
    - 非阻塞网络：使用 paho-mqtt 的 loop_start 启动后台网络线程，命令行可继续响应用户输入。
    - 简单 CLI：提供交互式命令提示，支持 Ctrl+C 优雅退出并断开 MQTT 连接。
    - 易于扩展：消息采用 JSON，便于在未来扩展命令类型或与 GUI/自动化脚本集成。

创新点:
    - 轻量级远端交互范式：用纯 MQTT + JSON 实现命令/状态双向通信，无需复杂服务端，便于在局域网或通过 MQTT Broker 做公网转发快速部署。
    - 非阻塞与回调解耦：将网络 I/O 与业务逻辑通过回调函数解耦，保持命令行交互流畅且便于替换为 GUI 或自动化调用。
    - 可扩展的消息语义：统一使用 JSON 载荷（含 command、time、可选参数），降低兼容成本并便于加入更多消息策略。
    - 即插即用的监控接入点：显示机器人返回的监控 URL（如 ngrok/公网地址），方便运维或远程演示快速访问实时画面。
"""

import paho.mqtt.client as mqtt  # 导入paho-mqtt库，用于实现MQTT通信
import json
import time

# --- 配置 ---
# 在这里定义MQTT通信所需的参数
MQTT_BROKER = "test.mosquitto.org"  # 使用一个公开的MQTT代理服务器地址
MQTT_PORT = 1883  # MQTT的标准通信端口
COMMAND_TOPIC = "robot/tonypi/command"  # 定义用于发送命令到机器人的主题（频道）
STATUS_TOPIC = "robot/tonypi/status"  # 定义用于接收机器人状态更新的主题（频道）


# --- 回调函数 ---
# 这些函数会在特定的MQTT事件发生时被paho-mqtt库自动调用


def on_connect(client, userdata, flags, rc):
    """
    函数功能：当客户端成功连接到MQTT代理时被调用。
    :param rc: 连接结果代码，0表示成功。
    """
    if rc == 0:
        print("成功连接到MQTT代理！")
        # 连接成功后是立刻订阅状态主题，接收到机器人发送回来的所有状态信息。
        client.subscribe(STATUS_TOPIC)
        print(f"已订阅状态频道: {STATUS_TOPIC}")
    else:
        # 如果rc不为0，表示连接失败
        print(f"连接失败，返回码: {rc}")


def on_message(client, userdata, msg):
    """
    函数功能：当从任何已订阅的主题（在这里是STATUS_TOPIC）收到消息时，此函数被调用。
    """
    payload = msg.payload.decode()  # 将收到的消息内容从字节流解码为字符串
    print(f"\n--- 收到机器人状态更新 ---")
    try:
        # 尝试将收到的字符串解析为JSON对象（Python字典）
        data = json.loads(payload)
        # 从字典中安全地获取各个字段的值，如果字段不存在则使用默认值
        status = data.get("status", "未知")
        url = data.get("url", "无")
        timestamp = data.get("time", "未知时间")

        # 将解析出的信息打印到控制台
        print(f"状态: {status}")
        if url != "无":
            print(f"监控网址: {url}")  # 在这里打印出收到的网址！
        print(f"时间: {timestamp}")

    except json.JSONDecodeError:
        # 如果收到的消息不是有效的JSON格式，则打印原始消息内容
        print(f"收到无法解析的消息: {payload}")
    finally:
        print("----------------------------")
        print("\n请输入指令 (start / stop): ", end="")


# --- 主程序 ---
def main():
    """
    主程序入口，设置MQTT客户端并处理用户输入的指令。
    """
    # 创建一个MQTT客户端实例
    client = mqtt.Client()
    # 将上面定义的回调函数绑定到客户端实例上
    client.on_connect = on_connect  # 连接成功时调用 on_connect
    client.on_message = on_message  # 收到消息时调用 on_message

    try:
        # 尝试连接到MQTT代理，60是保持连接的超时时间
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
    except Exception as e:
        # 如果网络不通或代理不可用，则连接会失败
        print(f"无法连接到MQTT代理: {e}")
        exit()  # 连接失败则直接退出程序

    # 启动一个后台线程来处理网络通信（接收和发送消息）
    # 这使得主线程可以继续执行而不被阻塞，例如等待用户输入
    client.loop_start()
    print("远程控制器已就绪。")

    try:
        # 进入主循环，持续等待用户输入指令
        while True:
            command = input("请输入指令 (start / stop): ").strip().lower()
            if command == "start":
                # 如果用户输入'start'，创建一个包含指令和当前时间的字典
                payload = {"command": "start_tracking", "time": time.ctime()}
                # 将字典转换为JSON格式的字符串，并发布到命令主题
                client.publish(COMMAND_TOPIC, json.dumps(payload))
                print(">>> 已发送 '启动监控' 指令，请等待机器人状态回复...")
            elif command == "stop":
                # 如果用户输入'stop'，执行类似的操作
                payload = {"command": "stop_tracking", "time": time.ctime()}
                client.publish(COMMAND_TOPIC, json.dumps(payload))
                print(">>> 已发送 '停止监控' 指令...")
            else:
                # 如果输入了无效指令
                print("无效指令。")
            time.sleep(1)  # 短暂延时，避免过于频繁地发送指令

    except KeyboardInterrupt:
        # 当用户按下Ctrl+C时，捕获此异常，执行清理工作
        print("\n正在关闭...")
        client.loop_stop()  # 停止后台的网络线程
        client.disconnect()  # 断开与MQTT代理的连接
        print("已关闭。")


if __name__ == "__main__":
    main()
