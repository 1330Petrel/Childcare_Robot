"""
简要:
    定义并控制机器人执行一套完整的功夫教学表演，采用“先完整演示，后逐招分解教学”的流程。
    通过动作组驱动物理演示，并使用大语言模型生成简短生动的口头讲解，面向儿童教学场景设计。

功能:
    - 定义套路序列（动作名与中文显示名），可方便增删与重排。
    - 完整演示阶段：按顺序执行整套动作，让学员先整体感知套路。
    - 分解教学阶段：逐招调用AI生成一句话讲解、示范动作并鼓励学员练习。
    - 对外提供 start_kungfu_performance(tts, client) 作为统一入口，便于主程序调用。

创新点:
    - 语言与动作解耦：将动作执行与AI生成的教学语言分离，实现了“先完整演示，后分解教学”的互动模式。
    - 面向儿童的高聚焦Prompt：为每招生成“一句生动讲解”，降低认知负担并提高趣味性。
    - 可扩展教学流水线：模块化设计支持增加评估、纠正或实时反馈环节而不改动作逻辑。
"""

import time
import json
import hiwonder.ActionGroupControl as AGC

# =================================================================================
# --- SECTION 1: 定义功夫表演的具体内容和顺序 ---
# =================================================================================

# 定义一个完整的武术套路，增加、删除或调整招式顺序非常容易。
XIAOHUAN_HERO_FORM = [
    # "name": 动作的机器名称，用于程序调用。
    # "display_name": 招式的中文名称，用于生成AI讲解和与用户交互。
    {"name": "bow", "display_name": "起手礼：鞠躬"},
    {"name": "wing_chun", "display_name": "第一式：咏春桩"},
    {"name": "left_uppercut", "display_name": "第二式：左勾拳"},
    {"name": "right_uppercut", "display_name": "第三式：右勾拳"},
    {"name": "left_kick", "display_name": "第四式：左鞭腿"},
    {"name": "right_kick", "display_name": "第五式：右鞭腿"},
    {"name": "bow", "display_name": "收手礼：鞠躬"},
]

# =================================================================================
# --- SECTION 2: AI语言生成模块 (与动作解耦) ---
# 本区域负责调用大语言模型（LLM）为每个武术招式生成生动的讲解词。
# 只负责语言，不涉及任何物理动作。
# =================================================================================


def get_ai_explanation_for_move(move_name_cn, client):
    """
    函数功能：为单个武术招式调用AI，生成一句生动有趣的口头讲解。
    这是实现“语言”与“动作”分离的核心函数。它只关心如何描述一个动作，而不关心如何执行它。

    :param move_name_cn: 招式的中文名称（例如 "第一式：咏春桩"）。
    :param client: 用于调用AI服务的客户端实例。
    :return: AI生成的讲解文本字符串。
    """
    print(f"  - 正在为动作 '{move_name_cn}' 请求AI生成讲解...")

    # 构建一个高度聚焦的Prompt（提示），指导AI扮演“机器人武术教练”的角色。
    prompt = f"""
    # 角色任务
    你是一个风趣幽默的机器人武术教练。你的任务是只用一句话，为小朋友生动地讲解接下来的武术动作。

    # 讲解要求
    - 语言必须简单、易懂、充满鼓励性。
    - 描述动作的形态或作用。
    - 不要包含任何动作指令，如“跟着我做”或“请看示范”。

    # 当前需要讲解的动作
    '{move_name_cn}'

    # 回应格式 (严格JSON)
    {{"explanation": "你生成的一句话讲解词。"}}
    """

    try:
        # 调用AI模型获取结果
        result_str = client.llm(
            f"请为'{move_name_cn}'生成讲解", prompt=prompt, model="qwen-max"
        )
        # 从可能包含额外文本的返回结果中，精确地提取出JSON部分
        json_part = result_str[result_str.find("{") : result_str.rfind("}") + 1]
        data = json.loads(json_part)
        # 从解析后的JSON中获取讲解词
        explanation = data.get(
            "explanation", f"现在是{move_name_cn}！"
        )  # 提供一个默认值
        print(f"  - AI已生成讲解: {explanation}")
        return explanation
    except Exception as e:
        # 异常处理：如果AI调用失败或JSON解析失败，返回一个简单的默认句子，保证程序不会中断。
        print(f"  - AI生成讲解失败: {e}")
        return f"接下来，我们练习{move_name_cn}。"


# =================================================================================
# --- SECTION 3: 统一的教学流程控制器 ---
# 编排整个功夫教学的流程，是供外部（如 main.py）调用的主入口。
# =================================================================================


def start_kungfu_performance(tts, client):
    """
    函数功能：启动一个完整的“先演示，后分解”的功夫教学流程。
    这是供主程序调用的标准入口函数。

    :param tts: 语音合成（Text-To-Speech）的实例，用于播报文本。
    :param client: 用于调用AI服务的客户端实例。
    """
    print("\n>>> 开始功夫教学表演：小幻基础拳法 <<<")

    # --- 阶段一: 完整演示 ---
    # 首先，机器人会进行一次完整的套路演示，让学习者有一个整体印象。
    tts.tts(
        "你好！我是小幻教练。今天我们要学习的是‘小幻基础拳法’！首先，我会把整套拳法完整地给你演示一遍，请仔细看哦！"
    )
    time.sleep(2)  # 留出时间给用户准备

    print("  - [阶段一] 开始完整套路演示...")
    # 遍历预定义的武术套路列表
    for move in XIAOHUAN_HERO_FORM:
        action_name = move["name"]
        print(f"    - 演示: {action_name}")
        AGC.runActionGroup(action_name)  # 执行对应的动作组
        time.sleep(1.5)  # 每个动作之间留出短暂的停顿
    print("  - [阶段一] 演示结束")

    # --- 阶段二: 分解教学 ---
    # 完整演示后，进入逐个招式的分解教学环节。
    tts.tts(
        "怎么样，很酷吧！别担心，接下来，我会一招一式地把它们全部教给你。让我们从第一招开始！"
    )
    time.sleep(2)

    print("  - [阶段二] 开始分解教学...")
    # 再次遍历套路列表，这次是逐一教学
    for i, move in enumerate(XIAOHUAN_HERO_FORM):
        action_name = move["name"]
        display_name = move["display_name"]

        print(f"    - 正在教学第 {i+1} 招: {display_name} ({action_name})")

        # 1. AI讲解：为当前招式生成并播报生动的讲解
        explanation = get_ai_explanation_for_move(display_name, client)
        tts.tts(explanation)
        time.sleep(1)

        # 2. 机器人示范：明确告诉用户要开始做动作，然后执行
        tts.tts("请看我的标准动作！")
        AGC.runActionGroup(action_name)
        time.sleep(2)

        # 3. 学员练习：鼓励用户自己尝试，并留出练习时间
        tts.tts("现在，你可以自己试一试！")
        time.sleep(3)  # 给用户3秒钟的时间模仿练习

    # --- 课程结束 ---
    # 所有招式教学完毕后，给予鼓励并结束课程。
    tts.tts(
        "太棒了！你已经完成了今天‘小幻基础拳法’的全部学习内容！你真是个有天赋的功夫小子！我们下次再见！"
    )
    AGC.runActionGroup("chest")
    print(">>> 功夫教学表演结束 <<<")
