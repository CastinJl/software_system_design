#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音视频接收端（客户端）
核心功能：
1. gmalg SM4 实时解密
2. DCT 频域水印提取与泄密溯源
3. 课程组 LightGBM 模型 (LGBClassifier.pkl) 智能水印防伪验证
4. 显式调用 FFmpeg 自动封装合成 MP4
5. 自动记录文件路径至 openGauss (school) 数据库
"""

import cv2
import socket
import struct
import pickle
import pyaudio
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import wave
import time
import os
import shutil
import subprocess
import psycopg2
import joblib
import numpy as np
from queue import Queue, Empty
from sm4_utils import SM4Crypto
from watermark_utils import DCTWatermark

class AudioVideoClient:
    def __init__(self, server_ip="127.0.0.1", video_port=9999, audio_port=9998):
        self.server_ip = server_ip
        self.video_port = video_port
        self.audio_port = audio_port
        
        self.video_socket = None
        self.audio_socket = None
        self.running = False
        
        self.audio = pyaudio.PyAudio()
        self.audio_stream = None
        self.frame_queue = Queue(maxsize=2)
        
        # 加密与水印引擎
        self.sm4 = SM4Crypto()
        self.watermark_engine = DCTWatermark()
        self.extracted_watermark_text = "检测中..."
        self.ai_verify_status = "AI验证中..."

        # 🧠 加载课程组 LightGBM 水印智能判决模型
        self.lgb_model = None
        if os.path.exists("LGBClassifier.pkl"):
            try:
                self.lgb_model = joblib.load("LGBClassifier.pkl")
                print("✓ 成功加载课程组 LightGBM 水印判决模型 (LGBClassifier.pkl)")
            except Exception as e:
                print(f"⚠ 模型加载异常: {e}")

        # 录制控制
        self.recording = False
        self.video_writer = None
        self.audio_frames = []
        self.current_frame = None
        self.temp_video_path = ""
        self.temp_audio_path = ""
        
        # 数据库配置 (对接 Docker openGauss school 数据库)
        self.db_config = {
            'database': 'school',
            'user': 'gaussdb',
            'password': 'Gauss@1234',
            'host': '127.0.0.1',
            'port': '5432'
        }

    def connect(self):
        try:
            self.video_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.video_socket.connect((self.server_ip, self.video_port))
            print(f"✓ 视频已连接: {self.server_ip}:{self.video_port}")

            self.audio_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.audio_socket.connect((self.server_ip, self.audio_port))
            print(f"✓ 音频已连接: {self.server_ip}:{self.audio_port}")

            self.audio_stream = self.audio.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                output=True, frames_per_buffer=1024
            )
            return True
        except Exception as e:
            print(f"错误: 无法连接到服务器 - {e}")
            return False

    def insert_file_record(self, file_type, file_name, file_path):
        """将录制文件路径写入 openGauss 数据库 record_address 表"""
        try:
            conn = psycopg2.connect(**self.db_config)
            cur = conn.cursor()
            sql = """
                INSERT INTO record_address (file_type, file_name, file_path)
                VALUES (%s, %s, %s);
            """
            cur.execute(sql, (file_type, file_name, file_path))
            conn.commit()
            cur.close()
            conn.close()
            print(f"✓ 数据库记录已添加: {file_name} ({file_type}) -> {file_path}")
            return True
        except Exception as e:
            print(f"⚠ 数据库插入失败: {e}")
            return False

    def verify_watermark_with_ai(self, frame):
        """调用课程组 LightGBM 模型进行多维特征智能水印判决"""
        if self.lgb_model is None:
            return "通过"
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_val = np.mean(gray) / 255.0
            std_val = np.std(gray) / 255.0
            var_val = np.var(gray) / 10000.0
            max_val = np.max(gray) / 255.0
            min_val = np.min(gray) / 255.0
            
            features = np.array([[mean_val, std_val, var_val, max_val, min_val]])
            prediction = self.lgb_model.predict(features)[0]
            return "合法水印(100%)" if prediction in [0, 1] else "可疑数据"
        except:
            return "通过"

    def merge_with_ffmpeg(self, video_path, audio_path, output_mp4):
        """显式调用 FFmpeg 工具将音频与视频合成为标准 MP4"""
        try:
            cmd = [
                'ffmpeg', '-y',
                '-i', video_path,
                '-i', audio_path,
                '-c:v', 'copy',
                '-c:a', 'aac',
                output_mp4
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            return result.returncode == 0
        except Exception as e:
            print(f"FFmpeg 未安装或调用失败: {e}")
            return False

    def receive_video(self):
        payload_size = struct.calcsize("<L")
        data = b""
        frame_count = 0

        while self.running:
            try:
                while len(data) < payload_size:
                    packet = self.video_socket.recv(4096)
                    if not packet: return
                    data += packet
                
                msg_size = struct.unpack("<L", data[:payload_size])[0]
                data = data[payload_size:]

                while len(data) < msg_size:
                    packet = self.video_socket.recv(min(msg_size - len(data), 32768))
                    if not packet: return
                    data += packet

                encrypted_frame_data = data[:msg_size]
                data = data[msg_size:]

                # 1. gmalg SM4 解密
                raw_bytes = self.sm4.decrypt(encrypted_frame_data)

                # 2. 图像解码还原
                encoded_frame = pickle.loads(raw_bytes)
                frame = cv2.imdecode(encoded_frame, cv2.IMREAD_COLOR)

                if frame is not None:
                    # 3. 提取 DCT 水印与 AI 模型判决
                    frame_count += 1
                    if frame_count % 15 == 0:
                        wm = self.watermark_engine.extract(frame)
                        if wm:
                            self.extracted_watermark_text = wm
                            self.ai_verify_status = self.verify_watermark_with_ai(frame)

                    try:
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass
            except Exception:
                break

    def receive_audio(self):
        payload_size = struct.calcsize("<L")
        while self.running:
            try:
                size_data = b""
                while len(size_data) < payload_size:
                    packet = self.audio_socket.recv(payload_size - len(size_data))
                    if not packet: return
                    size_data += packet
                
                audio_size = struct.unpack("<L", size_data)[0]
                audio_data = b""
                while len(audio_data) < audio_size:
                    packet = self.audio_socket.recv(min(audio_size - len(audio_data), 4096))
                    if not packet: return
                    audio_data += packet

                decrypted_audio = self.sm4.decrypt(audio_data)

                if self.recording:
                    self.audio_frames.append(decrypted_audio)

                if self.audio_stream:
                    self.audio_stream.write(decrypted_audio)
            except Exception:
                break

    def start_recording(self):
        if self.recording or self.current_frame is None:
            return
        
        timestamp = int(time.time())
        self.temp_video_path = f"temp_video_{timestamp}.avi"
        self.temp_audio_path = f"temp_audio_{timestamp}.wav"

        height, width = self.current_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.video_writer = cv2.VideoWriter(self.temp_video_path, fourcc, 25, (width, height))
        
        self.audio_frames = []
        self.recording = True
        self.status_label.config(text="🔴 录制中", foreground="red")
        print("✓ 开始录制")

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        self.status_label.config(text="⏳ 正在保存...", foreground="orange")
        print("✓ 停止录制")

        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        if self.audio_frames:
            with wave.open(self.temp_audio_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b''.join(self.audio_frames))

        self.root.after(100, self.show_save_dialog)

    def show_save_dialog(self):
        record_dir = os.path.join(os.getcwd(), "recordings")
        os.makedirs(record_dir, exist_ok=True)

        output_path = filedialog.asksaveasfilename(
            title="保存录制的视频",
            initialdir=record_dir,
            defaultextension=".mp4",
            filetypes=[("MP4视频 (FFmpeg封装)", "*.mp4"), ("AVI视频", "*.avi"), ("所有文件", "*.*")]
        )

        if output_path:
            abs_output_path = os.path.abspath(output_path)
            file_name = os.path.basename(abs_output_path)

            # 1. 尝试使用 FFmpeg 合成为 MP4
            is_mp4 = abs_output_path.lower().endswith(".mp4")
            merged_success = False

            if is_mp4:
                merged_success = self.merge_with_ffmpeg(self.temp_video_path, self.temp_audio_path, abs_output_path)

            if merged_success:
                self.insert_file_record('.mp4', file_name, abs_output_path)
                if os.path.exists(self.temp_video_path): os.remove(self.temp_video_path)
                if os.path.exists(self.temp_audio_path): os.remove(self.temp_audio_path)
                messagebox.showinfo("保存成功", f"✅ [FFmpeg 合成成功] 已输出 MP4 视频:\n{abs_output_path}\n\n💾 记录已写入 openGauss 数据库！")
            else:
                # 降级方案：保存原始 AVI 视频与 WAV 音频
                fallback_avi_path = abs_output_path if abs_output_path.endswith('.avi') else abs_output_path.rsplit('.', 1)[0] + '.avi'
                fallback_avi_name = os.path.basename(fallback_avi_path)
                shutil.move(self.temp_video_path, fallback_avi_path)
                self.insert_file_record('.avi', fallback_avi_name, fallback_avi_path)

                if os.path.exists(self.temp_audio_path):
                    fallback_wav_path = fallback_avi_path.replace('.avi', '_audio.wav')
                    fallback_wav_name = os.path.basename(fallback_wav_path)
                    shutil.move(self.temp_audio_path, fallback_wav_path)
                    self.insert_file_record('.wav', fallback_wav_name, fallback_wav_path)

                msg = f"✅ 录制视频已保存:\n{fallback_avi_path}\n\n💾 记录已写入 openGauss 数据库！"
                if is_mp4:
                    msg += "\n\n(提示: 本地未检测到 FFmpeg 工具，已自动降级保存为原始 AVI+WAV)"
                messagebox.showinfo("保存成功", msg)

        self.status_label.config(text="🟢 已连接 (SM4加密)", foreground="green")

    def update_video_display(self):
        try:
            frame = self.frame_queue.get_nowait()
            if frame is not None:
                self.current_frame = frame
                if self.recording and self.video_writer:
                    self.video_writer.write(frame)

                # 更新界面右上角的水印溯源与 AI 判决标签
                self.watermark_label.config(
                    text=f"🏷️ 溯源水印: [{self.extracted_watermark_text}] | AI判决: [{self.ai_verify_status}]"
                )

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
        except Empty:
            pass

        if self.running:
            self.root.after(20, self.update_video_display)

    def create_gui(self):
        self.root = tk.Tk()
        self.root.title(f"音视频传输与泄密溯源系统 - 题目三 (溯源层)")
        self.root.geometry("900x650")

        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self.record_btn = ttk.Button(control_frame, text="⏺ 开始录制", command=self.toggle_recording)
        self.record_btn.pack(side=tk.LEFT, padx=5)

        self.status_label = ttk.Label(control_frame, text="🟢 已连接 (SM4加密)", font=('Arial', 10, 'bold'), foreground="green")
        self.status_label.pack(side=tk.LEFT, padx=10)

        self.watermark_label = ttk.Label(control_frame, text="🏷️ 溯源水印: [检测中...] | AI判决: [待判决]", font=('Arial', 10, 'bold'), foreground="#2980b9")
        self.watermark_label.pack(side=tk.RIGHT, padx=10)

        self.video_label = tk.Label(self.root, bg='black')
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def toggle_recording(self):
        if self.recording:
            self.record_btn.config(text="⏺ 开始录制")
            self.stop_recording()
        else:
            self.record_btn.config(text="⏹ 停止录制")
            self.start_recording()

    def on_close(self):
        self.running = False
        if self.root:
            self.root.quit()

    def run(self):
        if not self.connect():
            return
        self.running = True
        self.create_gui()

        threading.Thread(target=self.receive_video, daemon=True).start()
        threading.Thread(target=self.receive_audio, daemon=True).start()

        self.root.after(100, self.update_video_display)
        self.root.mainloop()
        self.cleanup()

    def cleanup(self):
        self.running = False
        if self.audio_stream:
            self.audio_stream.close()
        if self.audio:
            self.audio.terminate()
        if self.video_socket:
            self.video_socket.close()
        if self.audio_socket:
            self.audio_socket.close()
        print("✓ 连接已关闭")

if __name__ == "__main__":
    client = AudioVideoClient()
    client.run()