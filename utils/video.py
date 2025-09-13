# 视频流模块。捕获摄像头帧，并通过 Flask 提供 MJPEG (/video_feed) 实时推流。
# 使用线程与锁保证帧读写安全，适用于远程监视、调试与在线演示。

import cv2
import threading
import time
from flask import Flask, Response
import hiwonder.Camera as Camera

# ################################# 视频流全局变量 ###################################
# 全局变量来存储要推流的最新图像帧
output_frame = None
# 一个线程锁，确保在多线程读写 output_frame 时数据安全，防止数据损坏
lock = threading.Lock()
# #####################################################################################


# ############################ Flask Web服务器设置 #################################
# 初始化一个Flask Web应用实例
app = Flask(__name__)


def generate_frames():
    """
    一个生成器函数，用于持续生成视频帧
    它会不断地从全局变量 output_frame 中读取最新图像，
    并将其编码为JPEG格式，然后通过HTTP流式传输给客户端
    """
    global output_frame, lock

    while True:
        # 等待0.02秒，控制帧率，避免CPU占用过高
        time.sleep(0.02)

        with lock:  # 使用线程锁来安全地读取全局变量
            # 如果 output_frame 中没有图像，则跳过此次循环
            if output_frame is None:
                continue

            # 将图像帧编码为JPEG格式
            (flag, encoded_image) = cv2.imencode(".jpg", output_frame)

            # 确保图像成功编码
            if not flag:
                continue

        # 使用 yield 语句将编码后的图像作为字节流输出
        # 'multipart/x-mixed-replace' 是一种特殊的MIME类型，允许服务器持续推送新的内容来替换旧内容，
        # 从而在浏览器端形成连续的视频流。
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + bytearray(encoded_image) + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    """
    当浏览器访问 http://<机器人IP>:5000/video_feed 时，
    Flask会调用这个函数，并返回由 generate_frames() 生成的流式响应
    """
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# #####################################################################################


def capture_camera_feed():
    """
    在独立线程中运行的摄像头捕获函数
    """
    global output_frame, lock

    # 初始化并打开摄像头
    my_camera = Camera.Camera()
    my_camera.camera_open()
    print("摄像头已开启")

    while True:
        # 从摄像头读取一帧图像
        ret, img = my_camera.read()
        if ret:
            # 如果成功读取到图像，就通过线程锁安全地更新全局变量
            with lock:
                output_frame = img.copy()
        else:
            # 如果读取失败，短暂休眠后重试
            time.sleep(0.01)

    my_camera.camera_close()


if __name__ == "__main__":
    # 1. 启动摄像头捕获线程
    camera_thread = threading.Thread(target=capture_camera_feed, daemon=True)
    camera_thread.start()

    # 2. 启动Flask Web服务器
    # `host='0.0.0.0'` 表示服务器将监听所有网络接口，局域网内的任何设备都可以通过机器人的IP地址访问它
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
