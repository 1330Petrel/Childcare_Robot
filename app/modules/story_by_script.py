"""
简要:
    基于固定剧本的故事表演模块，实现《乌鸦喝水》完整流程的旁白与动作驱动控制。
    通过预定义的剧本序列（旁白+动作名列表）自动地、按顺序地完成整个故事的讲述和表演。

功能:
    - 定义固定剧本（场景、旁白、动作序列），便于维护与复用。
    - 按序播报旁白（通过外部 TTS 模块）并执行对应动作组（AGC）。
    - 支持外部停止事件以中断表演并进行安全收尾。
    - 提供动作分发器 perform_action_scripted，将脚本动作名映射为具体动作组调用。

创新点:
    - 剧本与动作解耦：以数据化剧本驱动行为，便于快速替换剧目或扩展新场景而不改执行逻辑。
    - 可复用表演流水线：模块化接口（start_story_performance）便于主程序集成与远程控制。
"""

import time
import sys
import os
import hiwonder.ActionGroupControl as AGC

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# =================================================================================
# --- SECTION 1: CONFIGURATION (固定剧本) ---
# 这是故事的核心部分，一个名为 "story_script_by_flow" 的列表。
# 列表中的每一个元素都是一个字典，代表故事的一个步骤或一幕。
# 每个字典包含:
#   - "scene": 幕的名称，用于调试和理解流程。
#   - "narration": 机器人需要通过TTS（文本转语音）说出的旁白。
#   - "actions": 一个包含动作名称字符串的列表，机器人会按顺序执行这些动作。
# =================================================================================

story_script_by_flow = [
    {
        "scene": "第一幕: 焦渴的乌鸦",
        "narration": "在一个炎热的夏天，有一只小乌鸦，他的名字叫小幻。他又热又渴，到处找水喝。",
        "actions": [
            "turn_left",  # 连续左转，模拟四处张望
            "turn_left",
            "turn_left",
            "turn_left",
            "turn_left",
            "turn_left",
            "pause_1s",  # 暂停1秒
            "turn_right",  # 连续右转，向另一个方向张望
            "turn_right",
            "turn_right",
            "turn_right",
            "turn_right",
            "turn_right",
        ],
    },
    {
        "scene": "第二幕: 发现与难题",
        "narration": "找啊找，小幻突然发现了一个水杯! 他高兴极了, 赶紧跑了过去!",
        "actions": [
            "wave",  # 挥手表示高兴
            "stand",  # 站好
            "go_forward",  # 向前走，靠近水杯
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "go_forward",
            "turn_right",  # 稍微转身，对准水杯
        ],
    },
    {
        "scene": "第二幕: 发现与难题",
        "narration": "可是, 杯子里的水太少了, 它的嘴怎么也够不着。这可怎么办呢？",
        "actions": [
            "squat_drink_fail",
            "back_fast",
            "squat_drink_fail",
        ],  # 尝试喝水失败的动作
    },
    {
        "scene": "第三幕: 灵光一闪",
        "narration": "就在小幻快要放弃的时候, 他看到了旁边地上的小石子。一个绝妙的主意涌上了心头！",
        "actions": [
            "right_move_40",  # 向右平移，走向石子
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "right_move_40",
            "go_forward",  # 前进一步
        ],
    },
    {
        "scene": "第四幕: 不懈的努力",
        "narration": "他要把石子一颗一颗地放进杯子里。",
        "actions": [],  # 这一步只有旁白，没有动作，用于情节过渡
    },
    {
        "scene": "第四幕: 循环放石子",
        "narration": "一颗...两颗...",
        "actions": [
            "pick_up_stone",  # 捡起一个石子（模拟动作）
            "left_move_with_box",  # 拿着东西向左平移，回到水杯旁
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "left_move_with_box",
            "place_on",  # 将石子放入杯中（模拟动作）
            "back_fast",  # 后退一步，准备下一次
        ],
    },
    {
        "scene": "第五幕: 成功的喜悦",
        "narration": "看！水位真的升高了！现在，小幻终于能喝到水了！",
        "actions": [
            "stand",
            "squat_drink_success",
            "back_fast",
            "back_fast",
        ],  # 成功喝到水的动作
    },
    {
        "scene": "第五幕: 庆祝",
        "narration": "喝饱水的小幻开心极了！让我们为聪明的他鼓掌！",
        "actions": ["wave", "bow"],  # 挥手和鞠躬，表示感谢和庆祝
    },
]

# =================================================================================
# --- SECTION 2: CORE SYSTEMS (动作执行器) ---
# =================================================================================


def perform_action_scripted(action_name, stop_event):
    """
    函数功能：动作执行器。它接收一个动作名称字符串，并将其映射到实际的机器人控制指令。
    这是一个简单的“命令分发器”，根据传入的字符串执行不同的动作组。
    :param action_name: 从剧本中获取的动作名称字符串。
    :param stop_event: 一个线程事件，用于在外部需要时中断表演（当前版本中未完全利用）。
    """
    print(f"  - 执行固定动作: {action_name}")

    # --- 将字符串映射到函数调用 ---
    if action_name == "turn_left":
        AGC.runActionGroup("turn_left")
    elif action_name == "turn_right":
        AGC.runActionGroup("turn_right")
    elif action_name == "pause_1s":
        time.sleep(1)
    elif action_name == "go_forward":
        AGC.runActionGroup("go_forward")
    elif action_name == "back_fast":
        AGC.runActionGroup("back_fast")
    elif action_name == "squat_drink_fail":
        AGC.runActionGroup("squat_drink_fail")
    elif action_name == "squat_drink_success":
        # 注意：这里可能是一个笔误，成功和失败都用了同一个动作组，可根据实际情况修改
        AGC.runActionGroup("squat_drink_fail")
    elif action_name == "left_move_40":
        AGC.runActionGroup("left_move_40")
    elif action_name == "right_move_40":
        AGC.runActionGroup("right_move_40")
    # 被注释掉的动态导航部分，可以扩展为更复杂的表演
    # elif action_name == "navigate_to_tag_1":
    #     navigate_to_apriltag(1, camera_provider, stop_event)
    # elif action_name == "navigate_to_tag_2":
    #     navigate_to_apriltag(2, camera_provider, stop_event)
    elif action_name == "pick_up_stone":
        AGC.runActionGroup("pick_up_new")  # 捡拾动作
    elif action_name == "left_move_with_box":
        AGC.runActionGroup("left_move_with_box")  # 带着物体平移
    elif action_name == "place_on":
        AGC.runActionGroup("place_on")  # 放置动作
    elif action_name == "wave":
        AGC.runActionGroup("wave")  # 挥手
    elif action_name == "bow":
        AGC.runActionGroup("bow")  # 鞠躬
    else:
        # 如果剧本中的动作名在这里没有定义，就打印一个警告
        print(f"警告: 脚本中的动作 '{action_name}' 未定义！")

    # 在每个动作执行后稍作停顿，让表演节奏更自然，也给机器人硬件反应的时间
    time.sleep(0.5)


# =================================================================================
# --- SECTION 3: MAIN FUNCTION (主函数) ---
# =================================================================================


def start_story_performance(tts_module, stop_event):
    """
    函数功能：这是从外部调用的主入口函数，用于启动整个故事表演流程。
    它会按顺序遍历剧本，先播报旁白，然后执行相应的动作序列。
    :param tts_module: 外部传入的TTS（文本转语音）模块实例，用于说话。
    :param stop_event: 外部传入的停止事件，用于中断表演。
    """
    print("\n>>> 开始执行《乌鸦喝水》故事表演 <<<")

    # 开场白
    tts_module.tts("大家好，我将为大家表演《乌鸦喝水》。")

    # 核心循环：遍历剧本中的每一个步骤
    for step in story_script_by_flow:
        print(f"\n--- 表演幕: {step['scene']} ---")

        # 步骤1: 播报旁白
        # 检查当前步骤是否有旁白
        if step.get("narration"):
            tts_module.tts(step["narration"])

        # 步骤2: 执行动作序列
        # 遍历当前步骤的动作列表
        for action_name in step["actions"]:
            # 如果收到了外部的停止信号，则立即中断表演
            if stop_event.is_set():
                print("表演被外部中断！")
                tts_module.tts("哦，我的表演好像被打断了")
                return
            # 调用动作执行器执行单个动作
            perform_action_scripted(action_name, stop_event)

    # 结束语
    tts_module.tts("我的表演结束了，谢谢大家！")
    print(">>> 故事表演执行完毕 <<<")
