# 舞蹈表演模块
# 通过协调播放背景音乐和执行预设的机器人动作组，来实现一段完整的舞蹈表演。

from speech import speech
import hiwonder.ActionGroupControl as AGC
import os
import time


# 定义存放音频文件的目录路径
AUDIO_DIR = "/home/pi/Speech_module/resources/audio"


def _play_audio(audio_id: str, volume: int = None):
    """
    一个内部辅助函数，用于播放指定ID的音频文件。

    :param audio_id: 音频文件的名称（不带.wav后缀）。
    :param volume: (可选) 需要设置的播放音量。
    """
    path = os.path.join(AUDIO_DIR, f"{audio_id}.wav")
    if volume is not None:
        speech.set_volume(volume)

    # 播放音频。参数 block=False 表示“非阻塞”播放。
    # 这意味着程序会立即开始播放音频，然后继续执行下一行代码（即跳舞动作），
    # 而不是等待音频播放完毕。这实现了音乐和舞蹈动作的近似同步。
    speech.play_audio(path, block=False)


def start_dance_performance(tts_module):
    """
    舞蹈表演的主流程函数。
    这个函数是外部模块（如 main.py）调用的入口，用于启动整个舞蹈表演。

    :param tts_module: 传入的文本转语音（TTS）实例，用于让机器人说话。
    """
    tts_module.tts("音乐，起！让我来跳一段舞。")
    speech.set_volume(60)

    _play_audio("18")
    # 在音乐开始播放的同时，立即执行动作组
    AGC.runActionGroup(str(16))

    time.sleep(0.5)
    tts_module.tts("我的舞蹈结束啦，谢谢大家！")
