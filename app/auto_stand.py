"""
简要:
    智能摔倒自动站立系统。优先使用IMU进行低延迟跌倒检测，必要时以摄像头+多模态视觉大模型（VLM）做语义确认，
    自动判定跌倒状态（前摔/后摔/站立）并执行对应的站起动作，同时提供语音提示与安全执行保护。

功能:
    - IMU优先检测：实时读取惯性传感器判断是否跌倒并初步区分方向（前/后）。
    - 视觉备援与二次确认：当IMU不可用或需提高鲁棒性时，调用VLM分析图像并返回结构化JSON结果（含置信度与描述）。
    - 状态机驱动：使用明确状态（STANDING、FALLEN_FORWARD、FALLEN_BACK、GETTING_UP）管理行为流程与动作切换。
    - 线程化摄像头采集：摄像头在独立守护线程中运行，通过锁安全共享最新帧，主线程负责决策与动作执行。
    - 语音反馈与错误容错：跌倒与站起过程通过TTS提示用户，动作执行通过封装函数（safe_run_action）捕获异常。
    - 资源清理：支持平滑退出，释放摄像头、线程与板卡资源。

创新点:
    - 传感器融合策略：将IMU的低延迟优势与VLM的高语义理解结合，兼顾实时性与判断鲁棒性。
    - 可解释结构化输出：VLM返回的JSON包含置信度与文字描述，便于决策融合、日志分析和在线调参。
    - 亮度先验校验：使用图像亮度作为快速先验增强视觉判断的可靠性，降低误报/误判概率。
    - 安全优先设计：对动作调用与硬件交互进行异常处理，保证在单次动作失败时系统仍能稳定运行。
"""

import time
import hiwonder.ros_robot_controller_sdk as rrc  # 机器人ROS控制器SDK，用于IMU通信
import hiwonder.ActionGroupControl as AGC  # 预设动作组控制模块
import cv2  # OpenCV库，用于图像处理
import threading  # 多线程库，用于将摄像头读取与主逻辑分离
import os
import sys
import json
import re  # 正则表达式库，用于从文本中提取JSON

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from speech import speech  # 导入语音合成模块
from config import *  # 导入配置文件中的API密钥等信息

# --- 1. 参数定义与状态初始化 ---

# 状态机变量，用于追踪机器人的当前状态
# 可能的状态: 'STANDING' (站立), 'FALLEN_FORWARD' (前倾摔倒), 'FALLEN_BACK' (后仰摔倒), 'GETTING_UP' (正在站起)
current_state = "STANDING"
# IMU摔倒检测阈值：Z轴加速度的绝对值小于此值，可能表示摔倒
FALL_THRESHOLD_Z = 0.5
# IMU前后摔倒判断阈值：当满足Z轴条件时，X轴加速度超过此值表示前摔，小于负此值表示后摔
FRONT_BACK_THRESHOLD_X = 0.8
# 站起动作的预估持续时间（秒），在此期间暂停检测，防止误判
STAND_UP_DURATION = 5

# 视觉识别相关变量
use_imu = True  # 优先使用IMU的标志，如果IMU初始化失败，会自动变为False
latest_frame = [
    None
]  # 用于存储最新摄像头画面的列表（使用列表是为了在线程间可变地传递）
frame_lock = threading.Lock()  # 线程锁，用于安全地读写latest_frame
running = [True]  # 程序运行状态标志，用于通知子线程退出

# 语音模块初始化
# 从环境变量获取语言设置，默认为英语
language = os.environ.get("ASR_LANGUAGE", "English")
if language == "Chinese":
    tts = speech.RealTimeTTS()  # 初始化中文实时语音合成
    client = speech.OpenAIAPI(api_key, base_url)
    print("使用中文语音合成服务")
else:
    tts = speech.RealTimeOpenAITTS()  # 初始化英文实时语音合成
    client = speech.OpenAIAPI(vllm_api_key, vllm_base_url)
    print("使用英文语音合成服务")


def camera_thread():
    """
    函数功能：这是一个在后台独立运行的线程，负责持续从摄像头捕获图像，
    并将其更新到全局变量 latest_frame 中，供主线程随时调用。
    """
    global latest_frame, running
    cap = cv2.VideoCapture(-1)  # 打开默认摄像头
    while running[0]:
        ret, frame = cap.read()
        if ret:
            # 使用线程锁确保写入操作的原子性，防止主线程读到不完整的图像
            with frame_lock:
                latest_frame[0] = frame.copy()
            # 可以在这里显示图像用于调试，但主逻辑不再依赖它
            cv2.imshow("Camera Feed", frame)
            # 按'q'键可以手动停止程序
            if cv2.waitKey(1) & 0xFF == ord("q"):
                running[0] = False
        else:
            time.sleep(0.01)  # 读取失败时稍作等待
    cap.release()  # 释放摄像头资源
    cv2.destroyAllWindows()  # 关闭所有OpenCV窗口
    print("摄像头线程已停止。")


def get_latest_frame():
    """
    函数功能：提供一个线程安全的方式来获取最新的摄像头帧。
    :return: 返回最新的图像帧副本，如果还没有图像则返回None。
    """
    with frame_lock:  # 使用锁来保证读取操作的安全性
        return latest_frame[0].copy() if latest_frame[0] is not None else None


def extract_json_from_text(text):
    """
    函数功能：从可能包含额外文本的字符串中提取并解析JSON对象。
    LLM的返回有时不稳定，可能会在JSON前后添加"```json"或其他说明文字。
    :param text: 包含JSON的原始字符串。
    :return: 解析后的Python字典。
    :raises: 如果找不到或无法解析JSON，则抛出JSONDecodeError。
    """
    try:
        # 首先尝试直接将整个文本作为JSON解析
        return json.loads(text)
    except json.JSONDecodeError:
        # 如果直接解析失败，则使用正则表达式查找被'{'和'}'包裹的JSON部分
        json_match = re.search(
            r"\{.*\}", text, re.DOTALL
        )  # re.DOTALL让'.'可以匹配换行符
        if json_match:
            json_str = json_match.group()
            return json.loads(json_str)  # 解析提取出的字符串
        else:
            # 如果连JSON的结构都找不到，则主动抛出异常
            raise json.JSONDecodeError("未找到有效的JSON格式", text, 0)


def analyze_image_brightness(frame):
    """
    函数功能：分析图像的平均亮度。
    这是一个简单的辅助函数，用于判断跌倒方向的辅助依据。
    例如，摄像头朝向地面通常很暗，朝向天花板通常很亮。
    :param frame: 输入的图像。
    :return: 0-255之间的平均亮度值。
    """
    if frame is None:
        return 0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # 转换为灰度图
    brightness = cv2.mean(gray)  # 计算灰度图的平均值
    return brightness


def analyze_fall_state_with_vision():
    """
    函数功能：使用多模态视觉大模型（VLM）来分析机器人是否跌倒以及跌倒的方向。
    这是当IMU不可用时的核心检测逻辑。
    :return: 一个元组(direction, description)。
             direction可以是 "forward", "backward", "standing", 或 None。
             description是VLM返回的描述文本。
    """
    frame = get_latest_frame()
    if frame is None:
        return None, "无法获取图像"

    # 首先分析图像亮度作为先验知识
    brightness = analyze_image_brightness(frame)
    print(f"图像亮度: {brightness:.2f}")

    # 构建一个详细的Prompt，指导VLM如何分析图像并以特定JSON格式返回结果
    prompt = f"""
    请分析这张图像中机器人的姿态，判断机器人是否跌倒以及跌倒的方向。
    
    图像信息：
    - 图像平均亮度: {brightness:.2f} (0-255，数值越高越亮)
    - 如果图像很暗(亮度<50)或接近黑色，可能是向前跌倒(摄像头对着地面)
    - 如果图像很亮，可能是向后跌倒(摄像头对着天花板)
    - 如果可以看到室内场景，例如桌子、椅子、人的腿或身体等，则说明机器人正常站立，机器人摄像头高度大约为30cm
    
    请严格按照以下JSON格式回答：
    {{
        "is_fallen": true/false,
        "fall_direction": "forward/backward/none",
        "confidence": 0.0-1.0,
        "description": "对当前姿态的简短描述",
        "brightness_analysis": "基于亮度的分析结果"
    }}
    
    判断标准：
    - 如果机器人正常站立，is_fallen为false
    - 如果机器人向前倾斜或趴下，或图像很暗/黑色，fall_direction为"forward"
    - 如果机器人向后倾斜或仰倒，或图像很亮(天花板)，fall_direction为"backward"
    - 如果机器人侧倒，fall_direction为"backward"（默认按向后处理）
    
    请结合图像内容和亮度信息进行综合判断。
    """

    try:
        print("正在使用视觉识别分析跌倒状态...")
        # 调用VLM API，传入Prompt和图像
        response = client.vllm(prompt, frame, model=vllm_model)
        print(f"视觉识别原始结果: {response}")

        # 从返回结果中提取并解析JSON
        result = extract_json_from_text(response)
        print(f"解析后的JSON: {result}")

        # 根据解析结果进行逻辑判断
        if result.get("is_fallen", False):
            direction = result.get("fall_direction", "backward")
            confidence = result.get("confidence", 0.5)
            description = result.get("description", "")
            brightness_analysis = result.get("brightness_analysis", "")

            print(f"视觉识别检测到跌倒: {direction}")
            print(f"置信度: {confidence}")
            print(f"描述: {description}")
            print(f"亮度分析: {brightness_analysis}")

            # 结合亮度信息进行二次验证，提高判断的鲁棒性
            if brightness < 50 and direction == "forward":
                confidence = min(confidence + 0.2, 1.0)  # 提高置信度
                print("亮度验证：图像很暗，确认为向前跌倒")
            elif brightness > 150 and direction == "backward":
                confidence = min(confidence + 0.2, 1.0)  # 提高置信度
                print("亮度验证：图像很亮，确认为向后跌倒")

            # 只有当置信度高于阈值时才采纳结果
            if confidence > 0.5:
                return direction, f"{description} (亮度:{brightness:.0f})"
            else:
                return None, f"置信度不足: {description}"
        else:
            # VLM判断机器人是站立状态
            return "standing", result.get("description", "机器人正常站立")

    except json.JSONDecodeError as e:
        print(f"JSON解析失败: {e}")
        print(f"原始响应: {response}")
        return None, "JSON解析失败"
    except Exception as e:
        print(f"视觉识别失败: {e}")
        return None, f"视觉识别错误: {e}"


def text_to_speech(text):
    """将文本转换为语音并播放的简单封装"""
    print("正在合成语音:", text)
    tts.tts(text)


def safe_run_action(action_name):
    """
    安全地执行一个指定的动作组。
    包含了异常处理，防止因动作执行失败导致整个程序崩溃。
    """
    try:
        print(f"执行动作: {action_name}")
        AGC.runActionGroup(action_name)
        return True
    except Exception as e:
        print(f"执行动作 {action_name} 失败: {e}")
        return False


# --- 2. 主逻辑 ---

# 初始化IMU
board = None
try:
    board = rrc.Board()  # 尝试连接机器人主控板
    board.enable_reception()  # 开启数据接收
    print("IMU初始化成功")
except Exception as e:
    print(f"IMU初始化失败: {e}")
    use_imu = False  # 如果失败，则将IMU使用标志设为False，程序将自动切换到视觉模式

# 启动后台摄像头线程
cam_thread = threading.Thread(target=camera_thread, daemon=True)
cam_thread.start()
time.sleep(2)  # 等待2秒，确保摄像头稳定并已捕获到第一帧图像

print("智能摔倒检测系统已启动，当前状态: STANDING")
if use_imu:
    print("使用IMU检测模式")
else:
    print("使用视觉识别模式")

# 主循环
try:
    while running:
        try:
            fall_detected = False
            fall_direction = None

            # --- 检测阶段 ---
            # 策略：优先使用IMU进行检测，因为它更快速、更直接。
            if use_imu and board is not None:
                try:
                    res = board.get_imu()  # 获取IMU数据
                    if res is not None:
                        # IMU数据：res是Z轴加速度, res是X轴加速度
                        accel_z = res
                        accel_x = res

                        # 核心判断逻辑：当Z轴加速度接近0（失重或平躺），则认为可能摔倒
                        if abs(accel_z) < FALL_THRESHOLD_Z:
                            # 进一步根据X轴加速度判断是前摔还是后摔
                            if accel_x > FRONT_BACK_THRESHOLD_X:
                                fall_detected = True
                                fall_direction = "forward"
                                print(
                                    f"IMU检测到向前摔倒！(accel_z: {accel_z:.2f}, accel_x: {accel_x:.2f})"
                                )
                            elif accel_x < -FRONT_BACK_THRESHOLD_X:
                                fall_detected = True
                                fall_direction = "backward"
                                print(
                                    f"IMU检测到向后摔倒！(accel_z: {accel_z:.2f}, accel_x: {accel_x:.2f})"
                                )
                    else:
                        print("IMU数据获取失败，切换到视觉识别模式...")
                        use_imu = False  # 如果获取数据失败，则切换到视觉模式

                except Exception as e:
                    print(f"IMU检测出错: {e}，切换到视觉识别模式...")
                    use_imu = False  # 如果检测过程中出错，也切换到视觉模式

            # 如果IMU不可用，或者IMU没有检测到摔倒，则使用视觉识别作为补充或主要检测手段
            if not use_imu or (not fall_detected and latest_frame is not None):
                direction, description = analyze_fall_state_with_vision()
                if direction in ["forward", "backward"]:
                    fall_detected = True
                    fall_direction = direction
                    print(f"视觉识别检测到摔倒: {description}")
                elif direction == "standing":
                    # 视觉确认站立时，不需要做任何事，可以用于未来更复杂的状态确认
                    pass

            # --- 状态机逻辑处理 ---
            if current_state == "STANDING":
                if fall_detected:
                    if fall_direction == "forward":
                        current_state = "FALLEN_FORWARD"  # 切换到前摔状态
                    else:  # 包括向后和侧向
                        current_state = "FALLEN_BACK"  # 切换到后摔状态

            elif current_state == "FALLEN_FORWARD":
                print("正在执行向前站起动作...")
                text_to_speech("哎呀，我好像向前摔倒了，别担心，我这就站起来！")
                safe_run_action("stand_up_front")  # 执行向前站起的动作组
                current_state = "GETTING_UP"  # 切换到“正在站起”状态
                print(f"进入“正在站起”状态，将暂停检测 {STAND_UP_DURATION} 秒。")

            elif current_state == "FALLEN_BACK":
                print("正在执行向后站起动作...")
                text_to_speech("哎呀，我摔了个仰面朝天，看我表演一个鲤鱼打挺！")
                safe_run_action("stand_up_back")  # 执行向后站起的动作组
                current_state = "GETTING_UP"  # 切换到“正在站起”状态
                print(f"进入“正在站起”状态，将暂停检测 {STAND_UP_DURATION} 秒。")

            elif current_state == "GETTING_UP":
                # 在此状态下等待一段时间，让站立动作完成
                time.sleep(STAND_UP_DURATION)
                current_state = "STANDING"  # 动作完成后，恢复到正常的站立检测状态
                print("站立完成！已恢复正常站立检测状态。")
                text_to_speech("我站起来啦！")

            # 主循环的延时，避免CPU占用过高
            time.sleep(1)

        except Exception as e:
            print(f"主循环中出现错误: {e}")
            time.sleep(3)  # 出现未知错误时，等待一下再继续

except KeyboardInterrupt:
    print("接收到退出指令...")
    running = False  # 通知后台线程退出

# --- 3. 清理资源 ---
if board:
    try:
        board.close()  # 关闭与主控板的连接
    except:
        pass
cam_thread.join()  # 等待摄像头线程完全退出
print("程序已结束。")
