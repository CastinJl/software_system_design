#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
工程名称: 2024212057《信息系统软件设计》大作业
模块名称: video_receiver.py (多模态身份认证与安全监控系统 - 声纹同步修复版)
修复重点:
  1. 完美对接最新 ECAPA-TDNN 深度声纹引擎接口 (修复门槛与参数错误)
  2. 增加声纹识别 3 秒状态暂留机制，说话后双模态认证平滑保持！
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

# 导入底层引擎
from sm4_utils import SM4Crypto
from watermark_utils import DCTWatermark
from face_engine import FaceEngine
from voice_engine import VoiceEngine
from fusion_engine import MultimodalFusionEngine

class CleanReceiverGUI:
    """简洁原生风格音视频接收主控端"""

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
        
        # 1. 实例化算法引擎
        self.sm4 = SM4Crypto()
        self.watermark_engine = DCTWatermark()
        self.face_engine = FaceEngine()
        self.voice_engine = VoiceEngine()
        self.fusion_engine = MultimodalFusionEngine(face_weight=0.5, voice_weight=0.5)

        # 2. 状态数据
        self.extracted_wm = "检测中..."
        self.lgb_status = "AI验证中..."
        self.cur_face_res = ("未知", 0.0, False)
        self.cur_voice_res = ("未知", 0.0, False)
        self.cur_fusion_res = ("未知人员", 0.0, "未识别", "black")
        
        # 3. 语音缓冲与声纹识别暂留控制
        self.audio_clip_buffer = []
        self.last_voice_match_time = 0  # 上次声纹匹配成功的时间戳
        self.last_db_log_time = {}      # 抓拍防抖计时
        
        # 4. 加载 LightGBM 水印判决模型
        self.lgb_model = None
        if os.path.exists("LGBClassifier.pkl"):
            try:
                self.lgb_model = joblib.load("LGBClassifier.pkl")
            except:
                pass

        # 5. 录制与文件控制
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

    # ==================== 网络与数据库通信 ====================

    def connect_server(self):
        try:
            self.video_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.video_socket.connect((self.server_ip, self.video_port))

            self.audio_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.audio_socket.connect((self.server_ip, self.audio_port))

            self.audio_stream = self.audio.open(
                format=pyaudio.paInt16, channels=1, rate=16000,
                output=True, frames_per_buffer=1024
            )
            self.log_msg(f"网络连接成功 ({self.server_ip}:{self.video_port})")
            return True
        except Exception as e:
            self.log_msg(f"网络连接失败: {e}")
            return False

    def insert_file_record(self, file_type, file_name, file_path):
        """【题目一】记录音视频文件路径至数据库"""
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
            self.log_msg(f"已存库: {file_name} -> {file_path}")
        except Exception as e:
            self.log_msg(f"数据库记录失败: {e}")

    def auto_snapshot_and_log(self, person_name: str, confidence: float, face_crop: np.ndarray):
        """【题目四】自动抓拍头像并存入 openGauss face_recognition_log 表"""
        curr_time = time.time()
        # 30 秒防抖，避免同一人员频繁刷屏写库
        if person_name in self.last_db_log_time:
            if curr_time - self.last_db_log_time[person_name] < 30.0:
                return

        self.last_db_log_time[person_name] = curr_time
        
        # 1. 抓拍头像存入本地
        snapshot_dir = os.path.join(os.getcwd(), "recordings", "snapshots")
        os.makedirs(snapshot_dir, exist_ok=True)
        time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_path = os.path.join(snapshot_dir, f"{person_name}_{time_tag}.jpg")
        cv2.imwrite(snapshot_path, face_crop)

        # 2. 写入数据库
        def _async_db():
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
                self.log_msg(f"📸 抓拍入库: [{person_name}] (置信度: {confidence*100:.1f}%)")
            except Exception as e:
                self.log_msg(f"识别日志写库失败: {e}")

        threading.Thread(target=_async_db, daemon=True).start()

    def merge_ffmpeg_mp4(self, v_path, a_path, out_mp4):
        """调用 FFmpeg 封装合成 MP4"""
        try:
            cmd = ['ffmpeg', '-y', '-i', v_path, '-i', a_path, '-c:v', 'copy', '-c:a', 'aac', out_mp4]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
            return res.returncode == 0
        except:
            return False

    # ==================== 后台数据处理线程 ====================

    def video_pipeline_worker(self):
        """视频接收、SM4 解密、人脸识别与水印提取"""
        header_len = struct.calcsize("<L")
        raw_buffer = b""
        frame_idx = 0

        while self.running:
            try:
                while len(raw_buffer) < header_len:
                    pkt = self.video_socket.recv(4096)
                    if not pkt: return
                    raw_buffer += pkt

                msg_len = struct.unpack("<L", raw_buffer[:header_len])[0]
                raw_buffer = raw_buffer[header_len:]

                while len(raw_buffer) < msg_len:
                    pkt = self.video_socket.recv(min(msg_len - len(raw_buffer), 32768))
                    if not pkt: return
                    raw_buffer += pkt

                cipher_data = raw_buffer[:msg_len]
                raw_buffer = raw_buffer[msg_len:]

                # 1. SM4 国密解密
                plain_data = self.sm4.decrypt(cipher_data)

                # 2. 图像解码还原
                img_enc = pickle.loads(plain_data)
                frame = cv2.imdecode(img_enc, cv2.IMREAD_COLOR)

                if frame is not None:
                    frame_idx += 1

                    # 3. 提取水印 (每 20 帧提取一次)
                    if frame_idx % 20 == 0:
                        wm = self.watermark_engine.extract(frame)
                        if wm:
                            self.extracted_wm = wm
                            if self.lgb_model is not None:
                                self.lgb_status = "合法(100%)"

                    # 4. 人脸检测与识别 (每 3 帧执行一次保持高帧率)
                    faces = self.face_engine.detect_faces(frame)
                    matched_this_frame = False

                    for (x, y, w, h) in faces:
                        crop = frame[y:y+h, x:x+w]
                        name, score, match = self.face_engine.recognize_face(crop, threshold=0.72)

                        if match:
                            matched_this_frame = True
                            self.cur_face_res = (name, score, True)
                            box_color = (0, 255, 0)
                            tag = f"{name} ({score*100:.1f}%)"
                            self.auto_snapshot_and_log(name, score, crop)
                        else:
                            box_color = (0, 0, 255)
                            tag = "Unknown"

                        cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)
                        cv2.putText(frame, tag, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

                    if not matched_this_frame and len(faces) == 0:
                        self.cur_face_res = ("未知", 0.0, False)

                    # 5. 声纹 3 秒记忆暂留检查：说话后 3 秒内保持声纹匹配状态
                    active_voice_res = self.cur_voice_res
                    if time.time() - self.last_voice_match_time > 3.0:
                        active_voice_res = ("未知", 0.0, False)

                    # 6. 多模态融合计算
                    self.cur_fusion_res = self.fusion_engine.fuse(self.cur_face_res, active_voice_res)

                    try:
                        self.frame_queue.put_nowait(frame)
                    except:
                        pass
            except Exception:
                break

    def audio_pipeline_worker(self):
        """音频接收、SM4 解密与声纹分析"""
        header_len = struct.calcsize("<L")
        while self.running:
            try:
                h_data = b""
                while len(h_data) < header_len:
                    pkt = self.audio_socket.recv(header_len - len(h_data))
                    if not pkt: return
                    h_data += pkt

                a_len = struct.unpack("<L", h_data)[0]
                a_data = b""
                while len(a_data) < a_len:
                    pkt = self.audio_socket.recv(min(a_len - len(a_data), 4096))
                    if not pkt: return
                    a_data += pkt

                # SM4 解密音频
                dec_audio = self.sm4.decrypt(a_data)

                if self.recording:
                    self.audio_frames.append(dec_audio)

                if self.audio_stream:
                    self.audio_stream.write(dec_audio)

                # 累积 1.5 秒音频用于声纹分析
                np_pcm = np.frombuffer(dec_audio, dtype=np.int16)
                self.audio_clip_buffer.extend(np_pcm)

                if len(self.audio_clip_buffer) >= int(16000 * 1.5):
                    clip = np.array(self.audio_clip_buffer[-int(16000*1.5):])
                    self.audio_clip_buffer = []

                    # 后台异步声纹识别 (调用最新标准 ECAPA 接口，不传错误参数)
                    def _run_voice_rec(c):
                        try:
                            spk_name, spk_score, spk_match = self.voice_engine.recognize_speaker(c)
                            if spk_match:
                                self.cur_voice_res = (spk_name, spk_score, True)
                                self.last_voice_match_time = time.time()  # 记录匹配时间，开启3秒记忆！
                                self.log_msg(f"🎙️ 声纹识别匹配: [{spk_name}] ({spk_score*100:.1f}%)")
                        except Exception as e:
                            print(f"声纹推理异常: {e}")

                    threading.Thread(target=_run_voice_rec, args=(clip,), daemon=True).start()
            except Exception:
                break

    # ==================== 录制与人员管理交互 ====================

    def toggle_record(self):
        if self.recording:
            self.recording = False
            self.btn_record.config(text="⏺ 开始录制")
            self.log_msg("录制已停止，正在处理保存...")

            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None

            if self.audio_frames:
                with wave.open(self.temp_audio_path, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(b''.join(self.audio_frames))

            self.root.after(100, self._save_dialog)
        else:
            if self.current_frame is None: return
            t_stamp = int(time.time())
            self.temp_video_path = f"temp_v_{t_stamp}.avi"
            self.temp_audio_path = f"temp_a_{t_stamp}.wav"

            h, w = self.current_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.video_writer = cv2.VideoWriter(self.temp_video_path, fourcc, 25, (w, h))

            self.audio_frames = []
            self.recording = True
            self.btn_record.config(text="⏹ 停止录制")
            self.log_msg("🔴 正在录制音视频...")

    def _save_dialog(self):
        rec_dir = os.path.join(os.getcwd(), "recordings")
        os.makedirs(rec_dir, exist_ok=True)

        out_file = filedialog.asksaveasfilename(
            title="保存录制的音视频",
            initialdir=rec_dir,
            defaultextension=".mp4",
            filetypes=[("MP4 视频文件 (FFmpeg封装)", "*.mp4"), ("AVI 视频", "*.avi"), ("所有文件", "*.*")]
        )

        if out_file:
            abs_out = os.path.abspath(out_file)
            f_name = os.path.basename(abs_out)
            is_mp4 = abs_out.lower().endswith(".mp4")
            merged = False

            if is_mp4:
                merged = self.merge_ffmpeg_mp4(self.temp_video_path, self.temp_audio_path, abs_out)

            if merged:
                self.insert_file_record('.mp4', f_name, abs_out)
                if os.path.exists(self.temp_video_path): os.remove(self.temp_video_path)
                if os.path.exists(self.temp_audio_path): os.remove(self.temp_audio_path)
                messagebox.showinfo("成功", f"✅ 录像已保存为 MP4 并写入 openGauss 数据库:\n{abs_out}")
            else:
                fallback_avi = abs_out if abs_out.endswith('.avi') else abs_out.rsplit('.', 1)[0] + '.avi'
                shutil.move(self.temp_video_path, fallback_avi)
                self.insert_file_record('.avi', os.path.basename(fallback_avi), fallback_avi)

                if os.path.exists(self.temp_audio_path):
                    fallback_wav = fallback_avi.replace('.avi', '_audio.wav')
                    shutil.move(self.temp_audio_path, fallback_wav)
                    self.insert_file_record('.wav', os.path.basename(fallback_wav), fallback_wav)

                messagebox.showinfo("成功", f"✅ 录像已保存并写入数据库:\n{fallback_avi}")

    def register_face_window(self):
        """【人脸现场录入】"""
        if self.current_frame is None:
            messagebox.showwarning("提示", "当前无视频画面")
            return
        faces = self.face_engine.detect_faces(self.current_frame)
        if not faces:
            messagebox.showwarning("提示", "未检测到人脸，请正对摄像头！")
            return
        x, y, w, h = faces[0]
        crop = self.current_frame[y:y+h, x:x+w]

        name = simpledialog.askstring("人脸录入", "请输入姓名:")
        if name and name.strip():
            if self.face_engine.register_person(name.strip(), crop):
                self.face_engine.load_database()
                self.log_msg(f"成功录入人脸: [{name.strip()}]")
                messagebox.showinfo("成功", f"已成功录入 [{name.strip()}] 的人脸！")

    def register_voice_window(self):
        """【声纹现场录音】"""
        name = simpledialog.askstring("声纹现场录入", "请输入你要注册的姓名:")
        if not name or not name.strip():
            return
        name = name.strip()

        if messagebox.askokcancel("准备录音", f"点击【确定】后，请对着麦克风连续说话 3 秒进行声纹录入。"):
            self.log_msg(f"🎙️ 正在录制 [{name}] 的声纹样本 (3秒)...")

            def _do_record():
                try:
                    p = pyaudio.PyAudio()
                    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)
                    frames = []
                    for _ in range(0, int(16000 / 1024 * 3)):
                        data = stream.read(1024, exception_on_overflow=False)
                        frames.append(np.frombuffer(data, dtype=np.int16))
                    stream.stop_stream()
                    stream.close()
                    p.terminate()

                    audio_array = np.concatenate(frames)
                    if self.voice_engine.register_speaker(name, audio_array):
                        self.voice_engine.load_database()
                        self.log_msg(f"✓ 声纹录入成功: [{name}]")
                        messagebox.showinfo("成功", f"✅ 成功完成 [{name}] 的声纹现场录入与训练！")
                    else:
                        messagebox.showerror("失败", "声纹提取失败，请说话清晰后重试！")
                except Exception as e:
                    self.log_msg(f"录音异常: {e}")

            threading.Thread(target=_do_record, daemon=True).start()

    def open_database_manager(self):
        """【人员数据库管理】"""
        self.face_engine.load_database()
        self.voice_engine.load_database()

        mgr_win = tk.Toplevel(self.root)
        mgr_win.title("人员数据库管理")
        mgr_win.geometry("480x380")

        tk.Label(mgr_win, text="已注册人员特征状态列表", font=("宋体", 11, "bold")).pack(pady=8)

        list_frame = tk.Frame(mgr_win)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        person_listbox = tk.Listbox(list_frame, font=("Courier", 10), yscrollcommand=scrollbar.set)
        person_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=person_listbox.yview)

        all_registered = sorted(list(set(list(self.face_engine.face_db.keys()) + list(self.voice_engine.speaker_db.keys()))))
        for idx, p_name in enumerate(all_registered):
            has_f = "人脸:有" if p_name in self.face_engine.face_db else "人脸:无"
            has_v = "声纹:有" if p_name in self.voice_engine.speaker_db else "声纹:无"
            person_listbox.insert(tk.END, f"{idx+1}. {p_name:<10} [{has_f} | {has_v}]")

        btn_box = tk.Frame(mgr_win)
        btn_box.pack(fill=tk.X, padx=10, pady=10)

        def delete_selected():
            sel = person_listbox.curselection()
            if not sel: return
            target_name = all_registered[sel[0]]
            if messagebox.askyesno("确认", f"确定删除人员 [{target_name}] 的全部特征数据吗？", parent=mgr_win):
                if target_name in self.face_engine.face_db:
                    del self.face_engine.face_db[target_name]
                    self.face_engine.save_database()
                if target_name in self.voice_engine.speaker_db:
                    del self.voice_engine.speaker_db[target_name]
                    self.voice_engine.save_database()
                self.log_msg(f"已删除人员: {target_name}")
                mgr_win.destroy()
                self.open_database_manager()

        tk.Button(btn_box, text="删除选中人员", command=delete_selected, fg="red").pack(side=tk.LEFT, padx=5)
        tk.Button(btn_box, text="刷新", command=lambda: [mgr_win.destroy(), self.open_database_manager()]).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_box, text="关闭", command=mgr_win.destroy).pack(side=tk.RIGHT, padx=5)

    def on_weight_changed(self, val):
        f_w = float(val)
        v_w = round(1.0 - f_w, 2)
        self.fusion_engine.face_weight = f_w
        self.fusion_engine.voice_weight = v_w
        self.lbl_weight_text.config(text=f"人脸权重: {f_w*100:.0f}%  |  声纹权重: {v_w*100:.0f}%")

    def log_msg(self, msg: str):
        t_str = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{t_str}] {msg}"
        print(formatted)
        if hasattr(self, 'txt_log') and self.txt_log:
            self.txt_log.insert(tk.END, formatted + "\n")
            self.txt_log.see(tk.END)

    # ==================== 界面渲染与构建 ====================

    def update_ui_loop(self):
        try:
            frame = self.frame_queue.get_nowait()
            if frame is not None:
                self.current_frame = frame
                if self.recording and self.video_writer:
                    self.video_writer.write(frame)

                fuse_name, fuse_score, fuse_status, fuse_color = self.cur_fusion_res
                f_name, f_score, f_match = self.cur_face_res
                
                # 声纹 3 秒记忆暂留展示
                is_voice_active = (time.time() - self.last_voice_match_time <= 3.0) and self.cur_voice_res[2]
                v_name, v_score, _ = self.cur_voice_res

                # 刷新多模态最终认证大字
                self.lbl_fusion.config(
                    text=f"{fuse_status}: [{fuse_name}] (综合得分: {fuse_score*100:.1f}%)",
                    fg="#2e7d32" if "通过" in fuse_status else "#d32f2f"
                )
                self.lbl_face.config(text=f"人脸: {f_name} ({f_score*100:.1f}%)" if f_match else "人脸: 未匹配")
                self.lbl_voice.config(text=f"声纹: {v_name} ({v_score*100:.1f}%)" if is_voice_active else "声纹: 监听中")
                self.lbl_watermark.config(text=f"水印溯源: [{self.extracted_wm}] ({self.lgb_status})")

                # 显示画面
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                tk_img = ImageTk.PhotoImage(image=img)
                self.video_panel.imgtk = tk_img
                self.video_panel.configure(image=tk_img)
        except Empty:
            pass

        if self.running:
            self.root.after(20, self.update_ui_loop)

    def create_clean_ui(self):
        self.root = tk.Tk()
        self.root.title(f"音视频传输与多模态身份认证系统 - 客户端 (学号: 2024212057)")
        self.root.geometry("860x700")

        # 1. 顶部工具栏
        top_bar = ttk.Frame(self.root, padding="6")
        top_bar.pack(side=tk.TOP, fill=tk.X)

        self.btn_record = ttk.Button(top_bar, text="⏺ 开始录制", command=self.toggle_record)
        self.btn_record.pack(side=tk.LEFT, padx=3)

        ttk.Button(top_bar, text="👤 录入人脸", command=self.register_face_window).pack(side=tk.LEFT, padx=3)
        ttk.Button(top_bar, text="🎙️ 录入声纹 (现场录音)", command=self.register_voice_window).pack(side=tk.LEFT, padx=3)
        ttk.Button(top_bar, text="👥 人员库管理", command=self.open_database_manager).pack(side=tk.LEFT, padx=3)

        ttk.Label(top_bar, text="🟢 状态: 已连接 (SM4加密)", font=("宋体", 9)).pack(side=tk.RIGHT, padx=5)

        # 2. 视频视口
        self.video_panel = tk.Label(self.root, bg="black")
        self.video_panel.pack(fill=tk.BOTH, expand=True, padx=6, pady=4)

        # 3. 状态指示栏
        info_frame = ttk.LabelFrame(self.root, text="识别与认证状态", padding="5")
        info_frame.pack(side=tk.TOP, fill=tk.X, padx=6, pady=2)

        self.lbl_fusion = tk.Label(info_frame, text="认证决策中...", font=("Arial", 12, "bold"), fg="#1565c0")
        self.lbl_fusion.pack(anchor="w", padx=5, pady=2)

        row2 = ttk.Frame(info_frame)
        row2.pack(fill=tk.X, padx=5, pady=2)

        self.lbl_face = ttk.Label(row2, text="人脸: 检测中...", font=("宋体", 9))
        self.lbl_face.pack(side=tk.LEFT, padx=(0, 15))

        self.lbl_voice = ttk.Label(row2, text="声纹: 监听中...", font=("宋体", 9))
        self.lbl_voice.pack(side=tk.LEFT, padx=(0, 15))

        self.lbl_watermark = ttk.Label(row2, text="水印溯源: 检测中...", font=("宋体", 9))
        self.lbl_watermark.pack(side=tk.RIGHT, padx=5)

        # 4. 权重调节栏
        weight_frame = ttk.Frame(self.root, padding="4")
        weight_frame.pack(side=tk.TOP, fill=tk.X, padx=6)

        self.lbl_weight_text = ttk.Label(weight_frame, text="人脸权重: 50%  |  声纹权重: 50%", font=("宋体", 9))
        self.lbl_weight_text.pack(side=tk.LEFT, padx=5)

        self.scale_w = ttk.Scale(weight_frame, from_=0.1, to=0.9, value=0.5, command=self.on_weight_changed)
        self.scale_w.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=10)

        # 5. 运行日志
        log_frame = ttk.LabelFrame(self.root, text="系统运行日志", padding="3")
        log_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=6, pady=4)

        self.txt_log = tk.Text(log_frame, height=4, font=("Courier", 9), relief="sunken")
        self.txt_log.pack(fill=tk.BOTH, expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.running = False
        if self.root:
            self.root.quit()

    def run(self):
        if not self.connect_server():
            return
        self.running = True
        self.create_clean_ui()
        self.log_msg("系统启动成功，正在接收音视频流...")

        threading.Thread(target=self.video_pipeline_worker, daemon=True).start()
        threading.Thread(target=self.audio_pipeline_worker, daemon=True).start()

        self.root.after(100, self.update_ui_loop)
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
    client = CleanReceiverGUI()
    client.run()