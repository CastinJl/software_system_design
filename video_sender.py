#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音视频发送端（集成：DCT数字水印嵌入 + gmalg SM4国密加密传输）
"""

import cv2
import socket
import struct
import pickle
import time
import pyaudio
import threading
from sm4_utils import SM4Crypto
from watermark_utils import DCTWatermark  # 👈 导入水印引擎
from config import STUDENT_ID

class AudioVideoServer:
    def __init__(self, host='0.0.0.0', video_port=9999, audio_port=9998, camera_id=0):
        self.host = host
        self.video_port = video_port
        self.audio_port = audio_port
        self.camera_id = camera_id
        self.running = False
        
        self.cap = None
        self.audio = None
        self.video_server = None
        self.audio_server = None
        
        # 初始化加解密与水印引擎
        self.sm4 = SM4Crypto()
        self.watermark_engine = DCTWatermark()
        self.watermark_text = STUDENT_ID  # 溯源水印内容：你的学号

    def setup_camera(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"错误: 无法打开摄像头 {self.camera_id}")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("✓ 摄像头已打开")
        return True

    def setup_audio(self):
        try:
            self.audio = pyaudio.PyAudio()
            print("✓ 音频已初始化")
            return True
        except Exception as e:
            print(f"错误: 无法初始化音频 - {e}")
            return False

    def setup_servers(self):
        try:
            self.video_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.video_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.video_server.bind((self.host, self.video_port))
            self.video_server.listen(5)

            self.audio_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.audio_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.audio_server.bind((self.host, self.audio_port))
            self.audio_server.listen(5)

            print(f"✓ 视频服务器(水印+SM4加密已就绪): {self.host}:{self.video_port}")
            print(f"✓ 音频服务器(SM4加密已就绪): {self.host}:{self.audio_port}")
            return True
        except Exception as e:
            print(f"错误: 无法启动服务器 - {e}")
            return False

    def send_audio(self, audio_conn):
        try:
            stream = self.audio.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                input=True, frames_per_buffer=1024
            )
            while self.running:
                data = stream.read(1024, exception_on_overflow=False)
                encrypted_audio = self.sm4.encrypt(data)
                size = struct.pack("<L", len(encrypted_audio))
                audio_conn.sendall(size + encrypted_audio)
            stream.stop_stream()
            stream.close()
        except Exception as e:
            if self.running:
                print(f"音频发送错误: {e}")

    def run(self):
        if not self.setup_camera() or not self.setup_audio() or not self.setup_servers():
            return

        self.running = True
        print(f"\n等待客户端连接（已开启: DCT水印[{self.watermark_text}] + SM4国密加密）...")

        try:
            video_conn, video_addr = self.video_server.accept()
            print(f"✓ 视频客户端已连接: {video_addr[0]}:{video_addr[1]}")

            audio_conn, audio_addr = self.audio_server.accept()
            print(f"✓ 音频客户端已连接: {audio_addr[0]}:{audio_addr[1]}")

            threading.Thread(target=self.send_audio, args=(audio_conn,), daemon=True).start()

            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break

                # 🏷️ 1. 嵌入频域隐形溯源水印 (学号)
                watermarked_frame = self.watermark_engine.embed(frame, self.watermark_text)

                # 2. 图像压缩编码
                _, encoded_frame = cv2.imencode('.jpg', watermarked_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                raw_bytes = pickle.dumps(encoded_frame)

                # 🔒 3. SM4 算法加密
                encrypted_video = self.sm4.encrypt(raw_bytes)

                size = struct.pack("<L", len(encrypted_video))
                video_conn.sendall(size + encrypted_video)
                time.sleep(0.03)

        except KeyboardInterrupt:
            print("\n服务器正在关闭...")
        except Exception as e:
            print(f"发送错误: {e}")
        finally:
            self.cleanup()

    def cleanup(self):
        self.running = False
        if self.cap:
            self.cap.release()
        if self.audio:
            self.audio.terminate()
        if self.video_server:
            self.video_server.close()
        if self.audio_server:
            self.audio_server.close()
        print("✓ 服务器已关闭")

if __name__ == "__main__":
    server = AudioVideoServer()
    server.run()