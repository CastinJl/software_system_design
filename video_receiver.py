#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
音视频接收端（集成：SM4国密解密 + DCT水印提取与泄密溯源 + openGauss数据库存储）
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
import psycopg2
from queue import Queue, Empty
from sm4_utils import SM4Crypto
from watermark_utils import DCTWatermark  # 👈 导入水印引擎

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
        
        # 初始化解密器与水印提取器
        self.sm4 = SM4Crypto()
        self.watermark_engine = DCTWatermark()
        self.extracted_watermark_text = "检测中..."

        # 录制相关
        self.recording = False
        self.video_writer = None
        self.audio_frames = []
        self.current_frame = None
        
        # 数据库配置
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
            print(f"✓ 数据库记录已添加: {file_name} ({file_type})")
            return True
        except Exception as e:
            print(f"⚠ 数据库插入失败: {e}")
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

                # 🔓 1. SM4 解密
                raw_bytes = self.sm4.decrypt(encrypted_frame_data)

                # 2. 图像解码
                encoded_frame = pickle.loads(raw_bytes)
                frame = cv2.imdecode(encoded_frame, cv2.IMREAD_COLOR)

                if frame is not None:
                    # 🔍 3. 每 15 帧提取一次水印 (降低 CPU 开销并保持流畅)
                    frame_count += 1
                    if frame_count % 15 == 0:
                        wm = self.watermark_engine.extract(frame)
                        if wm:
                            self.extracted_watermark_text = wm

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
            defaultextension=".avi",
            filetypes=[("AVI视频", "*.avi"), ("所有文件", "*.*")]
        )

        if output_path:
            abs_video_path = os.path.abspath(output_path)
            video_name = os.path.basename(abs_video_path)

            import shutil
            shutil.move(self.temp_video_path, abs_video_path)
            self.insert_file_record('.avi', video_name, abs_video_path)

            if os.path.exists(self.temp_audio_path):
                abs_audio_path = abs_video_path.replace('.avi', '_audio.wav')
                audio_name = os.path.basename(abs_audio_path)
                shutil.move(self.temp_audio_path, abs_audio_path)
                self.insert_file_record('.wav', audio_name, abs_audio_path)

            messagebox.showinfo("保存成功", f"✅ 录制文件已存入专属文件夹:\n{abs_video_path}\n\n💾 已记录到数据库")

        self.status_label.config(text="🟢 已连接 (SM4加密)", foreground="green")

    def update_video_display(self):
        try:
            frame = self.frame_queue.get_nowait()
            if frame is not None:
                self.current_frame = frame
                if self.recording and self.video_writer:
                    self.video_writer.write(frame)

                # 更新界面上的水印溯源标签
                self.watermark_label.config(text=f"🏷️ 溯源水印: [{self.extracted_watermark_text}]")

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
        self.root.geometry("850x650")

        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self.record_btn = ttk.Button(control_frame, text="⏺ 开始录制", command=self.toggle_recording)
        self.record_btn.pack(side=tk.LEFT, padx=5)

        self.status_label = ttk.Label(control_frame, text="🟢 已连接 (SM4加密)", font=('Arial', 10, 'bold'), foreground="green")
        self.status_label.pack(side=tk.LEFT, padx=15)

        # 🏷️ 水印泄密溯源显示标签
        self.watermark_label = ttk.Label(control_frame, text="🏷️ 溯源水印: [检测中...]", font=('Arial', 10, 'bold'), foreground="#2980b9")
        self.watermark_label.pack(side=tk.RIGHT, padx=15)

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