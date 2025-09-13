"""
简要:
    机器人主控程序入口。负责唤醒词监听、实时语音识别与合成、LLM 意图解析、动作调度、
    按需视觉采集与多模态场景描述，以及通过 MQTT 接收远程控制（如人脸追踪启动/停止）。

功能:
    - 唤醒与ASR：监听唤醒词，唤醒后进行实时语音识别并获取用户指令。
    - 管理传感器（sensors.SensorManager）、动作组执行（hiwonder.ActionGroupControl）及各类复杂应用模块
    - 意图理解：调用大语言模型（LLM）解析用户意图，支持两步式（传感器调用后再生成回复）流程。
    - 动作调度：根据意图执行动作组、启动复杂应用（讲故事、跳舞、功夫、游戏、踢球、风扇等）。
    - 视觉按需服务：按需打开摄像头采集帧并调用VLLM生成场景描述，避免长时间占用摄像头。
    - MQTT 控制：订阅远程命令主题，支持远程启动/停止人脸追踪并发布状态。
    - 资源管理与清理：初始化并优雅关闭传感器、唤醒词服务、MQTT、光线监测和人脸追踪任务。

创新点:
    - 具身智能：利用AI大脑，结合传感器数据和动作组，实现对物理世界的理解与交互。
    - 两步式交互策略：当需要传感器数据时先执行函数获取上下文，再将结果传回LLM生成最终自然语言回复，提升回答准确性。
    - 按需视觉调用：仅在需要时临时打开摄像头并调用多模态模型，兼顾功能性与资源节约。
    - 模块化任务调度：将复杂应用（故事、舞蹈、游戏等）以独立模块管理，易于扩展与并发控制。
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import time
import threading
import json
import paho.mqtt.client as mqtt  # 导入paho-mqtt库，用于MQTT通信

# --- 复杂应用模块 ---
# 导入机器人各种复杂功能的实现模块，每个模块负责一个特定的任务
import story_by_script, dance, kungfu, game, kickball, fan, light_monitor, face_track

# --- 核心模块 ---
# 导入机器人核心硬件和传感器控制模块
import sensors  # 传感器管理模块，例如获取温度、姿态等
import hiwonder.Camera as Camera  # 摄像头控制模块
import hiwonder.ActionGroupControl as AGC  # 动作组控制模块，用于执行预设的机器人动作

# --- 语音与AI模块 ---
from common.config import *  # 从通用配置文件中导入所有配置，例如API密钥
from speech import awake, speech  # 从语音处理包中导入唤醒和语音识别/合成模块

# --- 1. 初始化语音和AI客户端 ---
# 初始化语音唤醒服务，指定串口设备为"/dev/ttyUSB0"
kws = awake.WonderEchoPro("/dev/ttyUSB0")
# 从环境变量中获取设定的语言，如果未设置，则默认为英语
language = os.environ.get("ASR_LANGUAGE", "English")

# 根据语言选择不同的语音识别(ASR)和语音合成(TTS)以及大语言模型(LLM)客户端
if language == "Chinese":
    # 如果是中文环境
    asr = speech.RealTimeASR()  # 使用实时中文ASR
    tts = speech.RealTimeTTS()  # 使用实时中文TTS
    client = speech.OpenAIAPI(
        api_key, base_url
    )  # 使用指定的API密钥和地址初始化OpenAI客户端
else:
    # 如果是英文或其他语言环境
    asr = speech.RealTimeOpenAIASR()  # 使用OpenAI的实时ASR
    asr.update_session(model=asr_model, language="en")  # 配置ASR会话，指定模型和语言
    tts = speech.RealTimeOpenAITTS()  # 使用OpenAI的实时TTS
    client = speech.OpenAIAPI(
        vllm_api_key, vllm_base_url
    )  # 使用VLLM的API密钥和地址初始化客户端


def listen_and_transcribe():
    """
    函数功能：监听唤醒词，并在唤醒后进行语音识别。
    :return: 识别出的文本字符串，如果未识别到则返回None。
    """
    kws.start()  # 启动唤醒词监听服务
    if kws.wakeup():  # 如果检测到唤醒词
        speech.play_audio(wakeup_audio_path)  # 播放唤醒提示音
        asr_result = asr.asr()  # 开始进行语音识别
        print("语音识别结果:", asr_result)  # 打印识别结果
        if asr_result:
            return asr_result  # 如果有结果，则返回
    return None  # 否则返回None


def text_to_speech(text):
    """
    函数功能：将输入的文本转换为语音并播放。
    :param text: 需要转换为语音的文本字符串。
    """
    print("正在合成语音:", text)  # 打印提示信息
    tts.tts(text)  # 调用TTS服务进行语音合成和播放


# --- 2. “按需”视觉工具函数 ---
def capture_single_frame():
    """
    函数功能：临时打开摄像头，捕获一帧图像，然后立即关闭。
    这种“按需”模式可以节省资源，避免摄像头长时间开启。
    :return: 成功则返回捕获到的图像帧，失败则返回None。
    """
    print("  - [视觉模块] 按需启动摄像头...")
    cam = Camera.Camera()  # 创建摄像头对象
    cam.camera_open()  # 打开摄像头
    time.sleep(0.5)  # 等待0.5秒，确保摄像头稳定
    if not cam.opened:
        print("  - [错误] 无法打开摄像头")
        return None
    ret, frame = cam.read()  # 读取一帧图像
    cam.camera_close()  # 关闭摄像头
    print("  - [视觉模块] 捕获完成，摄像头已关闭")
    if ret:
        return frame  # 如果成功读取，返回图像帧
    else:
        print("  - [错误] 无法从摄像头捕获图像")
        return None


def ask_vllm_about_scene(image):
    """
    函数功能：调用VLLM（一个多模态大语言模型）来分析图像内容。
    :param image: 需要分析的图像。
    :return: VLLM返回的场景描述文本。
    """
    # 提示词(Prompt)，指导VLLM如何回应
    prompt = "你是一个机器人，名叫小幻。请用简洁、儿童化的语言，描述你面前看到了什么东西。只描述物体，不要说多余的话。"
    print("正在调用VLLM分析场景...")
    # 调用客户端的vllm接口，传入提示词、图像和模型名称
    response = client.vllm(prompt, image, model=vllm_model)
    print("VLLM场景分析结果:", response)
    return response


# --- 3. MQTT ----
# MQTT配置信息
MQTT_BROKER = "test.mosquitto.org"  # 公共的MQTT代理服务器地址
MQTT_PORT = 1883  # MQTT标准端口
COMMAND_TOPIC = "robot/tonypi/command"  # 机器人接收指令的主题
STATUS_TOPIC = "robot/tonypi/status"  # 机器人发布状态的主题

# --- 全局的追踪器实例 ---
# 这两个全局变量用于在主线程和MQTT回调函数之间共享人脸追踪的控制器实例和线程
tracker_instance = None
tracker_thread = None


def on_message(client, userdata, msg):
    """
    MQTT消息回调函数，当订阅的主题收到消息时，此函数会被调用。
    它负责解析指令并分派相应的任务。
    """
    global tracker_instance  # 声明使用全局变量
    payload = msg.payload.decode()  # 解码收到的消息内容
    print(f"\n[MQTT] 收到指令: {payload}")

    try:
        data = json.loads(payload)  # 将JSON格式的消息字符串解析为Python字典
        command = data.get("command")  # 获取指令内容

        if command == "start_tracking":  # 如果是“启动追踪”指令
            # 检查追踪实例是否未创建或未在运行
            if tracker_instance is None or not tracker_instance.is_running:
                print("[控制] 收到启动指令，正在启动人脸追踪...")
                # 创建人脸追踪控制器实例，并将TTS对象传入
                tracker_instance = face_track.FaceTrackerController(tts)
                # 将MQTT客户端实例和状态主题作为参数传递给start方法，以便追踪模块可以发布状态更新
                threading.Thread(
                    target=tracker_instance.start,
                    args=(client, STATUS_TOPIC),
                ).start()
            else:
                print("[控制] 追踪已在运行中，忽略指令。")

        elif command == "stop_tracking":  # 如果是“停止追踪”指令
            # 检查追踪实例是否存在且正在运行
            if tracker_instance and tracker_instance.is_running:
                print("[控制] 收到停止指令，正在关闭人脸追踪...")
                # 将MQTT客户端和状态主题传入，以便发布最终状态
                threading.Thread(
                    target=tracker_instance.shutdown,
                    args=(client, STATUS_TOPIC),
                ).start()
                tracker_instance = None  # 关闭后，重置全局实例
            else:
                print("[控制] 追踪未运行，忽略指令。")
    except Exception as e:
        print(f"[MQTT] 执行指令时出错: {e}")


# --- 4. “超级意图识别”函数 ---
def get_user_intent_and_actions(user_input, context_data=None):
    """
    一个更强大的LLM调用函数，用于理解用户意图并决定执行何种动作。
    它可以接收上下文数据（如传感器读数）来进行更复杂的两步式推理。
    :param user_input: 用户的原始语音输入文本。
    :param context_data: (可选) 上下文数据，例如上一步传感器函数调用的返回值。
    :return: 一个包含意图、动作列表和回复文本的字典。
    """
    # 动态构建系统提示(system_prompt)。如果存在上下文数据，就将其加入到提示中，引导LLM进行第二步的回答生成。
    context_prompt = ""
    if context_data:
        context_prompt = f"""
        # 上下文数据
        你已经执行了一个函数并获得了以下数据，请根据此数据和用户的原始问题，生成最终的、对用户友好的回答。
        - 已获取的数据: "{context_data}"
        """

    # 非常详细的系统提示，用于指导大语言模型的输出
    system_prompt = (
        """
    # 角色
    你是一个名叫小幻的育儿机器人大脑，能理解高级任务、简单动作序列，并能处理传感器数据。你的任务是分析用户的请求，并决定如何回应。
    
    # 解析规则
    - 你必须精确地将用户的指令解析为以下五种类别之一，并严格遵循对应的JSON输出格式，不要有任何多余的文字。
    - 对于简单的、单一的物理动作，直接输出其在“标准动作组列表”中的**名称字符串**。
    - 对于需要判断或调用传感器的复杂动作，输出其在“SensorManager 对象方法”中的**函数调用**。

    ## 类别一：启动复杂应用
    - 描述：如果用户的指令是启动一个复杂的、持续性的任务，请识别出这个意图。
    - 意图：
        1. "describe_scene": 当用户想知道你看到了什么时。
        2. "tell_story": 当用户明确要求你讲一个故事时。
        3. "dance": 当用户明确要求你跳一支舞时。
        4. "kungfu": 当用户明确要求你教他打一套功夫时。
        5. "play_game": 当用户明确要求玩“一二三木头人”或类似游戏时。
        6. "kick_ball": 当用户要求你踢球或提到足球时。
        7. "start_fan": 当用户觉得热，或者明确要求你启动风扇时。
    - 格式：
        {"intent": "识别出的高层意图 (如 tell_story, play_game 等)", "action": [], "response_text": "你准备对用户说的第一句话"}
        
    ## 类别二：执行简单动作序列
    - 描述：如果用户的指令是关于一连串具体的、简单的身体动作，请将其识别为 "execute_action_sequence" 意图，并解析出动作函数列表。
    - 意图: "execute_action_sequence"
    - 格式：
        {"intent": "execute_action_sequence", "action": ["解析出的函数名称字符串列表，如 forward"], "response_text": "一句风趣的、表示要开始执行动作的回复"}
    
    ## 类别三：传感器查询
    - 描述: 当用户的问题需要读取传感器才能回答时（如“你躺着吗？”或“现在几度？”）。
    - 意图: "execute_action_sequence" (因为需要先执行一个获取数据的动作)
    - 格式: {"intent": "execute_action_sequence", "action": ["函数调用字符串，如 sensor_manager.is_lying_down()"], "response_text": "一句风趣的、表示要开始查询的回复"}

    ## 类别四：数据解释 - 内部使用
    - 描述: 当接收到来自传感器的数据时，根据数据生成最终回复。
    - 格式: {"intent": "final_response", "action": [], "response_text": "基于数据生成的、对用户友好的最终回答"}
    
    ## 类别五：通用聊天与联网查询
    - 描述: 其他所有类型的对话、问题、闲聊或查询外部信息。
    - 意图: "general_chat"
    - 格式: {"intent": "general_chat", "action": [], "response_text": "联网搜索或闲聊的回答"}

    # 特别规则
    - 两步式查询: 当用户的问题需要传感器数据才能回答时（如“你冷吗？”、“你摔倒了吗？”），第一步先调用`sensor_manager`对象方法。将函数返回的数据作为`上下文数据`进行第二步调用，以生成最终回复。
    - 联网规则: 只有对于意图为`general_chat`，如查询城市天气等问题，才利用联网能力直接在`response_text`中给出答案。其他意图的问题**不需要联网**，也**不要参考联网结果**。
    - 保持简洁: 所有回复都应简洁、儿童化，避免复杂的句子结构和专业术语。
    
    # 函数与动作库
    ## 1. 标准动作组列表 (直接输出名称字符串)
    - 站立: "stand"
    - 前进/后退: "go_forward", "back_fast"
    - 平移: "left_move_fast", "right_move_fast"
    - 转向: "turn_left", "turn_right"
    - 姿态: "bow", "wave", "twist", "chest" (庆祝), "squat", "lie_down"
    - 踢脚: "right_shot_fast", "left_shot_fast"
    - 武术: "wing_chun"

    ## 2. `sensor_manager` 对象方法 (用于传感器查询)
    - is_lying_down(): 检查是否躺着，返回 True 或 False。
    - get_temperature(): 获取室内温度，返回一个数字。
    - get_humidity(): 获取室内湿度，返回一个数字。
    - get_temperature_and_humidity(): 同时获取温湿度，返回一个元组 (温度, 湿度)。
    - init_pose(): 初始化机器人姿态，无返回值。
    - stand_up(): 自动检测并智能站立，无返回值。
    
    # 示例
    - 用户输入: “你看到了什么？”，输出：
      {"intent": "describe_scene", "action": [], "response_text": "好的，让我睁开眼睛看一看。"}
    - 用户输入：“给我讲个故事吧”，输出：
      {"intent": "tell_story", "action": [], "response_text": "太棒了，我可以讲一个《乌鸦喝水》的故事。"}
    - 用户输入：“跳一支舞”，输出：
      {"intent": "dance", "action": [], "response_text": "太棒了！我可以跳一支舞。"}
    - 用户输入：“教我打一套功夫”，输出：
      {"intent": "kungfu", "action": [], "response_text": "太棒了！我可以教你打一套功夫。"}
    - 用户输入：“我们来玩木头人游戏吧”，输出：
      {"intent": "play_game", "action": [], "response_text": "好啊！我们来玩一二三木头人！你准备好了吗？"}
    - 用户输入：“你会踢足球吗？”，输出：
      {"intent": "kick_ball", "action": [], "response_text": "当然！我最喜欢踢足球了！"}
    - 用户输入：“我好热啊”，输出：
      {"intent": "start_fan", "action": [], "response_text": "天气这么热，就让我来为你吹吹风吧！"}
    - 用户输入：“你好吗？”或“中国的首都是哪里？”，输出：
      {"intent": "general_chat", "action": [], "response_text": "我舒服得很！中国的首都是北京。"}
    - 用户输入：“向前走两步，然后右转，接着挥手”，输出：
      {"intent": "execute_action_sequence", "action": ["go_forward", "go_forward", "turn_right", "wave"], "response_text": "遵命！看我大步流星，再跟您打个招呼！"}
    - 用户输入: "我好像把你推倒了，快站起来"，输出:
      {"intent": "execute_action_sequence", "action": ["sensor_manager.stand_up()"], "response_text": "哎呀，别担心，我这就表演一个鲤鱼打挺！"}
    - 用户输入: “你现在躺着吗？”
      第一步输出: {"intent": "execute_action_sequence", "action": ["sensor_manager.is_lying_down()"], "response_text": ""}
        - (假设 is_lying_down() 返回 "True")
        第二步输入: 用户="你现在躺着吗？", 上下文="True"
        第二步输出: {"intent": "final_response", "action": [], "response_text": "是的，我正舒服地躺着呢！"}
    - 用户输入: “现在室内多少度？”
      输出: {"intent": "execute_action_sequence", "action": ["sensor_manager.get_temperature()"], "response_text": "好的，我来帮你测一下。"}
        - (假设 get_temperature() 返回 "25")
        第二步输入: 用户="现在室内多少度？", 上下文="25"
        第二步输出: {"intent": "final_response", "action": [], "response_text": "现在室内温度是25摄氏度。"}
    - 用户输入: “北京市今天天气怎么样？”
      输出: {"intent": "general_chat", "action": [], "response_text": "查询到北京市今天晴天，温度大约28摄氏度。"}
"""
        + context_prompt  # 将上下文提示附加到主提示之后
    )

    # 根据是否存在上下文数据，选择不同的LLM调用方式
    if context_data:
        # 第二步调用
        final_input = f"用户的原始问题是 '{user_input}'"
        params = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": final_input},
            ],
        }
        print("正在调用LLM分析用户意图...")
        response_str = client.llm_origin(params).choices[0].message.content.strip()
    else:
        # 第一步调用，需要联网能力来处理天气等一般性问题
        params = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input},
            ],
            "extra_body": {"enable_search": True},  # 启用联网搜索功能
        }
        print("正在调用LLM分析用户意图...")
        response_str = client.llm_origin(params).choices[0].message.content.strip()
    print("LLM意图分析结果:", response_str)

    try:
        # 解析LLM返回的JSON字符串
        response_json = json.loads(response_str)
        return response_json
    except json.JSONDecodeError as e:
        print(f"LLM返回格式错误: {e}")
        # 如果LLM没有按要求返回JSON，则提供一个备用方案，避免程序崩溃
        return {
            "intent": "general_chat",
            "action": [],
            "response_text": "我好像没听懂。请再说一遍？",
        }


def main():
    """
    主函数，程序的入口点。
    """
    # 创建唯一的SensorManager实例，用于管理所有传感器
    sensor_manager = sensors.SensorManager()
    sensor_manager.open_resources()  # 打开并初始化传感器资源

    # 初始化机器人姿态和音量
    sensor_manager.init_pose()  # 执行机器人初始姿态校准
    speech.set_volume(60)  # 设置语音播放音量

    # 启动后台光线监测服务
    light_service = light_monitor.AmbientLightMonitor(tts)  # 创建光线监测器实例
    light_service.start()  # 启动监测线程
    time.sleep(1)

    # --- 启动MQTT客户端 ---
    mqtt_client = mqtt.Client()  # 创建MQTT客户端实例
    mqtt_client.on_message = on_message  # 绑定消息回调函数
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)  # 连接到MQTT代理
        mqtt_client.subscribe(COMMAND_TOPIC)  # 订阅指令主题
        mqtt_client.loop_start()  # 在后台线程中处理网络通信和消息回调
        print(f"[MQTT] 已连接到代理并订阅命令频道: {COMMAND_TOPIC}")
    except Exception as e:
        print(f"[错误] 无法连接到MQTT: {e}")

    speech.play_audio(start_audio_path)  # 播放开机提示音
    print("机器人剧场已准备就绪...")

    try:
        # 主循环，持续监听用户指令
        while True:
            # 监听并获取用户语音输入
            user_input = listen_and_transcribe()
            if user_input:
                # 获取AI对用户意图的判断结果
                result_data = get_user_intent_and_actions(user_input)

                intent = result_data.get("intent")  # 提取意图
                action_list = result_data.get("action", [])  # 提取动作列表
                response_text = result_data.get("response_text", "")  # 提取回复文本

                # 检查追踪任务是否正在运行。如果是，则礼貌地拒绝执行其他需要身体控制的动作
                if tracker_instance and tracker_instance.is_running:
                    if intent != "general_chat":  # 如果不是通用聊天（不涉及动作）
                        tts.tts("抱歉，我现在正在执行远程监控任务，无法分心哦。")
                        continue  # 跳过本次循环，继续监听

                # 播报AI准备说的第一句话
                if response_text:
                    text_to_speech(response_text)

                # 创建一个线程停止事件，可用于在其他模块中中断当前任务
                stop_event = threading.Event()

                # 根据不同的意图执行相应的任务流
                if intent == "execute_action_sequence" and action_list:
                    sensor_data_context = None  # 用于存储传感器返回的数据
                    # 遍历动作列表并执行
                    for act_str in action_list:
                        print(f"  - [执行] 正在处理: '{act_str}'")

                        # 检查动作字符串是否是函数调用（即包含'('）
                        if "(" in act_str:
                            # 这是一个需要调用SensorManager的复杂函数
                            print("    - 类型: SensorManager函数")
                            try:
                                # 使用eval动态执行字符串表示的函数调用
                                returned_value = eval(act_str)
                                if returned_value is not None:
                                    sensor_data_context = str(
                                        returned_value
                                    )  # 保存返回值
                                    break  # 获取到数据后，通常就中断后续动作，进入第二步处理
                            except Exception as e:
                                print(
                                    f"    - 执行SensorManager函数 '{act_str}' 时出错: {e}"
                                )
                        else:
                            # 这是一个简单的标准动作组名称
                            print(f"    - 类型: 标准动作组, 名称: '{act_str}'")
                            try:
                                AGC.runActionGroup(act_str)  # 调用动作组控制器执行动作
                            except Exception as e:
                                print(f"    - 执行标准动作组 '{act_str}' 时出错: {e}")
                    AGC.runAction("stand_slow")  # 所有动作执行完毕后，让机器人缓慢站立

                    # 第二步：如果在此过程中获取到了传感器数据，则需要再次调用LLM生成最终的自然语言回复
                    if sensor_data_context:
                        print(
                            f"  - [二次处理] 获取到传感器数据: '{sensor_data_context}', 正在生成最终回复..."
                        )
                        # 再次调用意图识别函数，但这次传入了上下文数据
                        final_result = get_user_intent_and_actions(
                            user_input, context_data=sensor_data_context
                        )
                        final_response = final_result.get(
                            "response_text", "我好像不知道该怎么说。"
                        )
                        text_to_speech(final_response)  # 播报最终的回复
                    continue  # 处理完动作序列后，直接进入下一次循环

                if intent == "describe_scene":
                    # 捕获一帧图像用于分析
                    frame_to_analyze = capture_single_frame()
                    if frame_to_analyze is None:
                        text_to_speech("抱歉，我的摄像头好像有点问题。")
                        continue  # 如果没有捕获到图像，跳过此次循环
                    # 调用VLLM分析图像并获取描述
                    description = ask_vllm_about_scene(frame_to_analyze)
                    text_to_speech(description)  # 播报描述

                elif intent == "tell_story":
                    # 启动讲故事流程，传入TTS对象和停止事件
                    story_by_script.start_story_performance(tts, stop_event)

                elif intent == "dance":
                    # 启动跳舞流程
                    dance.start_dance_performance(tts)

                elif intent == "kungfu":
                    # 启动功夫流程
                    kungfu.start_kungfu_performance(tts, client)

                elif intent == "play_game":
                    # 启动“一二三木头人”游戏
                    game.start_freeze_game_task(tts)

                elif intent == "kick_ball":
                    # 将控制权完全交给踢球模块
                    kickball.start_kickball_task(tts)

                elif intent == "start_fan":
                    # 启动风扇任务，将需要的核心对象（tts, asr, sensor_manager）传入
                    fan.start_fan_task(tts, asr, sensor_manager)

                elif intent == "execute_action_sequence" or intent == "general_chat":
                    # 这两种意图的回复已经在第一步LLM调用时处理并播报了，所以这里什么都不用做
                    pass

                else:
                    print("  - [警告] 未识别的意图")
                    text_to_speech("我好像理解错了。请再说一遍？")

    except KeyboardInterrupt:
        # 捕获Ctrl+C中断信号，准备退出程序
        print("接收到退出指令...")

    # --- 程序清理 ---
    print("正在执行清理...")
    kws.exit()  # 停止唤醒词服务
    # 如果退出时人脸追踪仍在运行，则关闭它
    if tracker_instance and tracker_instance.is_running:
        print("正在关闭正在运行的追踪任务...")
        tracker_instance.shutdown(mqtt_client, STATUS_TOPIC)
    mqtt_client.loop_stop()  # 停止MQTT后台线程
    mqtt_client.disconnect()  # 断开MQTT连接
    light_service.stop()  # 停止光线监测服务
    sensor_manager.init_pose()  # 让机器人恢复初始姿态
    sensor_manager.close_resources()  # 关闭并释放传感器资源
    print("程序已结束")


if __name__ == "__main__":
    main()
