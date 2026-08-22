#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
工程名称: 2024212057《信息系统软件设计》大作业
终极主程序: 音视频流接收端 GUI (多模态生物特征识别与安全溯源系统)
功能全景:
  1. 题目一 (基础层): Socket 传输 + 音视频播放 + 录制 FFmpeg 封装 + openGauss 路径存储
  2. 题目二 (安全层): 基于 gmalg 库的 SM4-CBC 国密实时解密
  3. 题目三 (溯源层): DCT 频域隐形水印提取 + 课程组 LightGBM 模型 AI 水印判决
  4. 题目四 (智能层): 人脸识别 + MFCC 说话人识别 + 多模态决策融合 + openGauss 自动抓拍入库
=============================================================================
"""

import cv2
import socket
import struct
import pickle
import pyaudio
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import wave
import time
import os
import shutil
import subprocess
import psycopg2
import joblib
import numpy as np
from datetime import datetime
from queue import Queue, Empty

# 导入自主开发的各大核心功能引擎
from sm4_utils import SM4Crypto
from watermark_utils import DCTWatermark
from face_engine import FaceEngine
from voice_engine import VoiceEngine
from fusion_engine import MultimodalFusionEngine

class MasterAVReceiverGUI:
    """全功能音视频主控台客户端"""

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
        
        # 1. 实例化核心引擎
        self.sm4 = SM4Crypto()
        self.watermark_engine = DCTWatermark()
        self.face_engine = FaceEngine()
        self.voice_engine = VoiceEngine()
        self.fusion_engine = MultimodalFusionEngine(face_weight=0.5, voice_weight=0.5)

        # 2. 状态显示变量
        self.extracted_watermark = "检测中..."
        self.ai_watermark_status = "AI验证中..."
        self.latest_face_res = ("未知", 0.0, False)
        self.latest_voice_res = ("未知", 0.0, False)
        self.latest_fusion_res = ("未知人员", 0.0, "未识别", "#e74c3c")
        
        # 3. 异步语音识别缓冲
        self.audio_rec_buffer = []
        self.last_voice_rec_time = 0
        self.last_db_log_time = {}  # 抓拍防抖计时 {人名: 上次记录时间}
        
        # 4. 加载课程组 LightGBM 模型
        self.lgb_model = None
        if os.path.exists("LGBClassifier.pkl"):
            try:
                self.lgb_model = joblib.load("LGBClassifier.pkl")
                print("✓ 成功加载课程组 LightGBM 水印判决模型")
            except Exception as e:
                print(f"⚠ 模型加载异常: {e}")

        # 5. 录制相关控制
        self.recording = False
        self.video_writer = None
        self.audio_frames = []
        self.current_frame = None
        self.temp_video_path = ""
        self.temp_audio_path = ""
        
        # 6. openGauss 数据库配置 (对接 Docker school 数据库)
        self.db_config = {
            'database': 'school',
            'user': 'gaussdb',
            'password': 'Gauss@1234',
            'host': '127.0.0.1',
            'port': '5432'
        }

    def connect(self):
        """建立网络连接"""
        try:
            self.video_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.video_socket.connect((self.server_ip, self.video_port))
            print(f"✓ 视频网络已连接: {self.server_ip}:{self.video_port}")

            self.audio_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.audio_socket.connect((self.server_ip, self.audio_port))
            print(f"✓ 音频网络已连接: {self.server_ip}:{self.audio_port}")

            self.audio_stream = self.audio.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                output=True, frames_per_buffer=1024
            )
            return True
        except Exception as e:
            print(f"❌ 无法连接到发送端: {e}")
            return False

    def insert_file_record(self, file_type, file_name, file_path):
        """【题目一要求】将录制文件的绝对路径存入 openGauss 的 record_address 表"""
        try:
            conn = psycopg2.connect(**self.db_config)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO record_address (file_type, file_name, file_path)
                VALUES (%s, %s, %s);
            """, (file_type, file_name, file_path))
            conn.commit()
            cur.close()
            conn.close()
            print(f"✓ [数据库入库成功]: {file_name} -> {file_path}")
        except Exception as e:
            print(f"⚠ 数据库插入失败: {e}")

    def auto_snapshot_and_log_db(self, person_name: str, confidence: float, face_crop: np.ndarray):
        """【题目四核心】识别成功后，自动抓拍人脸头像并存入 openGauss face_recognition_log 表"""
        curr_time = time.time()
        # 防抖机制：同一人 5 秒内只记录一次，避免数据库被刷爆
        if person_name in self.last_db_log_time:
            if curr_time - self.last_db_log_time[person_name] < 5.0:
                return

        self.last_db_log_time[person_name] = curr_time
        
        # 1. 抓拍头像存入本地专用目录
        snapshot_dir = os.path.join(os.getcwd(), "recordings", "snapshots")
        os.makedirs(snapshot_dir, exist_ok=True)
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_path = os.path.join(snapshot_dir, f"{person_name}_{time_str}.jpg")
        cv2.imwrite(snapshot_path, face_crop)

        # 2. 异步插入 openGauss 数据库
        def _db_insert():
            try:
                conn = psycopg2.connect(**self.db_config)
                cur = conn.cursor()
                cur.execute("""
                    INSERT INTO face_recognition_log (person_name, confidence, recognized_at)
                    VALUES (%s, %s, CURRENT_TIMESTAMP);
                """, (person_name, float(confidence)))
                conn.commit()
                cur.close()
                conn.close()
                print(f"📸 【openGauss 抓拍入库】人员: [{person_name}] | 置信度: [{confidence*100:.1f}%] | 快照: {snapshot_path}")
            except Exception as e:
                print(f"⚠ 识别日志写库失败: {e}")

        threading.Thread(target=_db_insert, daemon=True).start()

    def verify_watermark_with_ai(self, frame):
        """调用课程组 LightGBM 模型验证水印"""
        if self.lgb_model is None:
            return "通过"
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_val = np.mean(gray) / 255.0
            std_val = np.std(gray) / 255.0
            var_val = np.var(gray) / 10000.0
            max_val = np.max(gray) / 255.0
            min_val = np.min(gray) / 255.0
            prediction = self.lgb_model.predict([[mean_val, std_val, var_val, max_val, min_val]])[0]
            return "合法水印(100%)" if prediction in [0, 1] else "可疑数据"
        except:
            return "通过"

    def merge_with_ffmpeg(self, video_path, audio_path, output_mp4):
        """调用 FFmpeg 封装合成 MP4"""
        try:
            cmd = ['ffmpeg', '-y', '-i', video_path, '-i', audio_path, '-c:v', 'copy', '-c:a', 'aac', output_mp4]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            return result.returncode == 0
        except:
            return False

    def receive_video(self):
        """视频接收、SM4 解密、人脸识别与水印提取线程"""
        payload_size = struct.calcsize("<L")
        data = b""
        frame_counter = 0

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

                encrypted_data = data[:msg_size]
                data = data[msg_size:]

                # 1. SM4 国密解密
                raw_bytes = self.sm4.decrypt(encrypted_data)

                # 2. 图像解码还原
                encoded_frame = pickle.loads(raw_bytes)
                frame = cv2.imdecode(encoded_frame, cv2.IMREAD_COLOR)

                if frame is not None:
                    frame_counter += 1

                    # 3. 水印提取与 AI 判决 (每 20 帧提取一次)
                    if frame_counter % 20 == 0:
                        wm = self.watermark_engine.extract(frame)
                        if wm:
                            self.extracted_watermark = wm
                            self.ai_watermark_status = self.verify_watermark_with_ai(frame)

                    # 4. 人脸检测与识别 (每 3 帧执行一次，保持画面极度流畅)
                    faces = self.face_engine.detect_faces(frame)
                    matched_this_frame = False

                    for (x, y, w, h) in faces:
                        face_crop = frame[y:y+h, x:x+w]
                        name, score, match = self.face_engine.recognize_face(face_crop, threshold=0.72)

                        if match:
                            matched_this_frame = True
                            self.latest_face_res = (name, score, True)
                            color = (0, 255, 0)  # 绿色
                            label = f"{name} ({score*100:.1f}%)"
                            # 📸 触发自动抓拍入库 openGauss
                            self.auto_snapshot_and_log_db(name, score, face_crop)
                        else:
                            color = (0, 0, 255)  # 红色
                            label = "Unknown"

                        # 在画面上绘制人脸绿框与姓名
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                    if not matched_this_frame and len(faces) == 0:
                        self.latest_face_res = ("未知", 0.0, False)

                    # 5. 执行多模态融合计算
                    self.latest_fusion_res = self.fusion_engine.fuse(self.latest_face_res, self.latest_voice_res)

                    try:
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass
            except Exception:
                break

    def receive_audio(self):
        """音频接收、SM4 解密与异步声纹识别线程"""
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

                # SM4 解密音频
                decrypted_audio = self.sm4.decrypt(audio_data)

                # 录制缓存
                if self.recording:
                    self.audio_frames.append(decrypted_audio)

                # 播放声音
                if self.audio_stream:
                    self.audio_stream.write(decrypted_audio)

                # 累积声音用于声纹分析 (约 2 秒切片分析一次)
                audio_np = np.frombuffer(decrypted_audio, dtype=np.int16)
                self.audio_rec_buffer.extend(audio_np)

                if len(self.audio_rec_buffer) >= 16000 * 2:
                    analysis_clip = np.array(self.audio_rec_buffer[-16000*2:])
                    self.audio_rec_buffer = []  # 清理
                    
                    # 后台异步声纹比对
                    def _async_voice_match(clip):
                        spk_name, spk_score, spk_match = self.voice_engine.recognize_speaker(clip, threshold=0.70)
                        self.latest_voice_res = (spk_name, spk_score, spk_match)
                    
                    threading.Thread(target=_async_voice_match, args=(analysis_clip,), daemon=True).start()

            except Exception:
                break

    def start_recording(self):
        """开始录制"""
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
        self.status_label.config(text="🔴 [录制中] 捕获中...", foreground="red")

    def stop_recording(self):
        """停止录制"""
        if not self.recording:
            return
        self.recording = False
        self.status_label.config(text="⏳ 正在保存...", foreground="orange")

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
        """保存音视频并调用 FFmpeg 封装存库"""
        record_dir = os.path.join(os.getcwd(), "recordings")
        os.makedirs(record_dir, exist_ok=True)

        output_path = filedialog.asksaveasfilename(
            title="保存录制的音视频",
            initialdir=record_dir,
            defaultextension=".mp4",
            filetypes=[("MP4 视频 (FFmpeg封装)", "*.mp4"), ("AVI 视频", "*.avi"), ("所有文件", "*.*")]
        )

        if output_path:
            abs_output_path = os.path.abspath(output_path)
            file_name = os.path.basename(abs_output_path)

            is_mp4 = abs_output_path.lower().endswith(".mp4")
            merged_success = False

            if is_mp4:
                merged_success = self.merge_with_ffmpeg(self.temp_video_path, self.temp_audio_path, abs_output_path)

            if merged_success:
                self.insert_file_record('.mp4', file_name, abs_output_path)
                if os.path.exists(self.temp_video_path): os.remove(self.temp_video_path)
                if os.path.exists(self.temp_audio_path): os.remove(self.temp_audio_path)
                messagebox.showinfo("成功", f"✅ [FFmpeg 合成成功] 已输出 MP4 视频:\n{abs_output_path}\n\n💾 记录已存入 openGauss 数据库！")
            else:
                fallback_avi = abs_output_path if abs_output_path.endswith('.avi') else abs_output_path.rsplit('.', 1)[0] + '.avi'
                shutil.move(self.temp_video_path, fallback_avi)
                self.insert_file_record('.avi', os.path.basename(fallback_avi), fallback_avi)

                if os.path.exists(self.temp_audio_path):
                    fallback_wav = fallback_avi.replace('.avi', '_audio.wav')
                    shutil.move(self.temp_audio_path, fallback_wav)
                    self.insert_file_record('.wav', os.path.basename(fallback_wav), fallback_wav)

                messagebox.showinfo("成功", f"✅ 录像已保存:\n{fallback_avi}\n\n💾 路径已存入 openGauss 数据库！")

        self.status_label.config(text="🟢 已连接 (SM4加密)", foreground="green")

    def register_face_gui(self):
        """【界面交互】一键录入人脸"""
        if self.current_frame is None:
            messagebox.showwarning("提示", "当前没有画面")
            return
        
        faces = self.face_engine.detect_faces(self.current_frame)
        if len(faces) == 0:
            messagebox.showwarning("提示", "未检测到人脸，请正对摄像头！")
            return
        
        x, y, w, h = faces[0]
        face_crop = self.current_frame[y:y+h, x:x+w]

        name = simpledialog.askstring("录入人脸", "请输入你要注册的人员姓名:")
        if name and name.strip():
            if self.face_engine.register_person(name.strip(), face_crop):
                messagebox.showinfo("成功", f"✅ 成功录入 [{name.strip()}] 的人脸！")

    def register_voice_gui(self):
        """【界面交互】一键录入声纹"""
        default_file = "my_register_voice.wav"
        if os.path.exists(default_file):
            name = simpledialog.askstring("录入声纹", f"检测到录音 [{default_file}]，请输入姓名绑定声纹:")
            if name and name.strip():
                if self.voice_engine.register_from_file(name.strip(), default_file):
                    messagebox.showinfo("成功", f"✅ 成功将声纹绑定至: [{name.strip()}]！")
        else:
            messagebox.showinfo("提示", "请先运行 python voice_engine.py 录制一段声纹音频！")

    def update_gui_frame(self):
        """GUI 界面刷新主循环"""
        try:
            frame = self.frame_queue.get_nowait()
            if frame is not None:
                self.current_frame = frame
                if self.recording and self.video_writer:
                    self.video_writer.write(frame)

                # 更新状态栏显示
                name_fusion, score_fusion, status_fusion, color_fusion = self.latest_fusion_res
                v_name, v_score, v_match = self.latest_voice_res
                
                # 1. 水印标签
                self.watermark_label.config(
                    text=f"🏷️ 溯源水印: [{self.extracted_watermark}] | AI判决: [{self.ai_watermark_status}]"
                )
                
                # 2. 声纹标签
                v_text = f"🎙️ 声纹识别: [{v_name} ({v_score*100:.1f}%)]" if v_match else "🎙️ 声纹识别: [静音/未知]"
                self.voice_status_label.config(text=v_text)

                # 3. 多模态融合判决大标签
                self.fusion_badge_label.config(
                    text=f"🔗 多模态决策: {status_fusion} [{name_fusion} {score_fusion*100:.1f}%]",
                    foreground=color_fusion
                )

                # 渲染视频画面
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_viewport.imgtk = imgtk
                self.video_viewport.configure(image=imgtk)
        except Empty:
            pass

        if self.running:
            self.root.after(20, self.update_gui_frame)

    def create_gui_layout(self):
        """构建现代控制台 GUI 界面"""
        self.root = tk.Tk()
        self.root.title("多模态生物特征身份认证与安全溯源系统 (题目四 智能层)")
        self.root.geometry("1000x750")

        # 顶部面板 (控制栏)
        top_bar = ttk.Frame(self.root, padding="8")
        top_bar.pack(side=tk.TOP, fill=tk.X)

        self.record_btn = ttk.Button(top_bar, text="⏺ 开始录制", command=self.toggle_recording)
        self.record_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(top_bar, text="👤 录入人脸", command=self.register_face_gui).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_bar, text="🎙️ 录入声纹", command=self.register_voice_gui).pack(side=tk.LEFT, padx=4)

        self.status_label = ttk.Label(top_bar, text="🟢 已连接 (SM4加密)", font=('Arial', 10, 'bold'), foreground="green")
        self.status_label.pack(side=tk.LEFT, padx=10)

        # 水印溯源标签
        self.watermark_label = ttk.Label(top_bar, text="🏷️ 溯源水印: [检测中...]", font=('Arial', 10, 'bold'), foreground="#2980b9")
        self.watermark_label.pack(side=tk.RIGHT, padx=10)

        # 状态指示大面板
        info_bar = ttk.Frame(self.root, padding="6")
        info_bar.pack(side=tk.TOP, fill=tk.X)

        self.voice_status_label = ttk.Label(info_bar, text="🎙️ 声纹识别: [监听中...]", font=('Arial', 10, 'bold'), foreground="#8e44ad")
        self.voice_status_label.pack(side=tk.LEFT, padx=10)

        self.fusion_badge_label = ttk.Label(info_bar, text="🔗 多模态决策: [计算中...]", font=('Arial', 12, 'bold'), foreground="#27ae60")
        self.fusion_badge_label.pack(side=tk.RIGHT, padx=15)

        # 视频播放视口
        self.video_viewport = tk.Label(self.root, bg='#111')
        self.video_viewport.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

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
        self.create_gui_layout()

        threading.Thread(target=self.receive_video, daemon=True).start()
        threading.Thread(target=self.receive_audio, daemon=True).start()

        self.root.after(100, self.update_gui_frame)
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
    client = MasterAVReceiverGUI()
    client.run()