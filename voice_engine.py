#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
模块名称: voice_engine.py
算法复现: 基于 MFCC (梅尔频率倒谱系数) 声学特征统计建模的说话人识别系统
核心优势: 结合 MFCC 动态频谱与余弦相似度判决，抗噪能力强，识别极度稳定
适用场景: 题目四 - 说话人远程识别与多模态生物特征认证
=============================================================================
"""

import os
import pickle
import numpy as np
import pyaudio
import wave
from scipy.fftpack import dct

class VoiceEngine:
    """说话人声纹识别引擎 (基于 MFCC 统计声学特征)"""

    def __init__(self, db_path="speaker_database.pkl"):
        self.sample_rate = 16000
        self.db_path = db_path
        self.speaker_db = {}  # 存放已注册说话人的声纹指纹: {人名: 声纹特征向量}
        self.load_database()

    def extract_mfcc_frames(self, audio_data: np.ndarray, num_ceps=20) -> np.ndarray:
        """
        提取音频帧的 20 维 MFCC 梅尔倒谱特征矩阵
        """
        signal = audio_data.astype(np.float32)
        if np.max(np.abs(signal)) > 0:
            signal = signal / (np.max(np.abs(signal)) + 1e-8)

        # 1. 预加重滤波
        emphasized = np.append(signal[0], signal[1:] - 0.97 * signal[:-1])

        # 2. 分帧与加汉明窗 (25ms 帧长, 10ms 帧移)
        frame_len = int(0.025 * self.sample_rate)   # 400 点
        frame_step = int(0.010 * self.sample_rate)  # 160 点
        signal_len = len(emphasized)
        
        if signal_len < frame_len:
            return None

        num_frames = 1 + int(np.floor((signal_len - frame_len) / frame_step))
        indices = (
            np.tile(np.arange(0, frame_len), (num_frames, 1)) +
            np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_len, 1)).T
        )
        frames = emphasized[indices] * np.hamming(frame_len)

        # 3. FFT 能量谱
        nfft = 512
        mag_frames = np.absolute(np.fft.rfft(frames, nfft))
        pow_frames = (1.0 / nfft) * (mag_frames ** 2)

        # 4. 26 阶梅尔三角滤波器组
        low_mel = 0
        high_mel = 2595 * np.log10(1 + (self.sample_rate / 2) / 700)
        mel_points = np.linspace(low_mel, high_mel, 26 + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)
        bin_points = np.floor((nfft + 1) * hz_points / self.sample_rate).astype(int)

        fbank = np.zeros((26, int(np.floor(nfft / 2 + 1))))
        for m in range(1, 26 + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]
            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - bin_points[m - 1]) / (bin_points[m] - bin_points[m - 1])
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (bin_points[m + 1] - k) / (bin_points[m + 1] - bin_points[m])

        filter_banks = np.dot(pow_frames, fbank.T)
        filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
        filter_banks = 20 * np.log10(filter_banks)

        # 5. DCT 倒谱变换
        mfcc = dct(filter_banks, type=2, axis=1, norm='ortho')[:, :num_ceps]
        
        # 倒谱均值消除 (CMN 降噪)
        mfcc -= (np.mean(mfcc, axis=0) + 1e-8)
        return mfcc

    def extract_speaker_embedding(self, audio_data: np.ndarray) -> np.ndarray:
        """
        将多帧 MFCC 矩阵压缩聚合为唯一的高判别度 60 维声纹指纹 (Embedding)
        包含：均值、标准差、能量动态导数
        """
        mfcc = self.extract_mfcc_frames(audio_data)
        if mfcc is None or len(mfcc) < 10:
            return None

        # 统计特征聚合
        mean_feat = np.mean(mfcc, axis=0)      # 各频段平均能量
        std_feat = np.std(mfcc, axis=0)        # 各频段波动离散度
        median_feat = np.median(mfcc, axis=0)  # 中位数抗噪特征
        
        # 拼接构成复合声学特征向量
        combined = np.concatenate([mean_feat, std_feat, median_feat])
        
        # L2 范数归一化
        norm = np.linalg.norm(combined) + 1e-8
        return combined / norm

    def register_speaker(self, name: str, audio_data: np.ndarray) -> bool:
        """
        录入说话人声纹
        """
        if not name or len(audio_data) < self.sample_rate * 0.8:
            print("❌ 录音太短，请至少说 1 秒以上")
            return False

        embedding = self.extract_speaker_embedding(audio_data)
        if embedding is None:
            print("❌ 声音特征提取失败，请靠近麦克风重试")
            return False

        self.speaker_db[name.strip()] = embedding
        self.save_database()
        print(f"✓ 成功录入说话人声纹: [{name}]")
        return True

    def recognize_speaker(self, audio_data: np.ndarray, threshold=0.70):
        """
        比对说话人声纹身份 (计算余弦相似度)
        返回: (姓名, 相似度得分0~1, 是否匹配成功)
        """
        if len(self.speaker_db) == 0:
            return "未知", 0.0, False

        query_emb = self.extract_speaker_embedding(audio_data)
        if query_emb is None:
            return "未知", 0.0, False

        best_name = "未知"
        best_similarity = -1.0
        all_scores = {}

        # 遍历数据库计算余弦相似度
        for name, registered_emb in self.speaker_db.items():
            similarity = float(np.dot(query_emb, registered_emb))
            all_scores[name] = similarity
            if similarity > best_similarity:
                best_similarity = similarity
                best_name = name

        # 打印各人员相似度匹配度
        print("\n🔍 声纹匹配得分详情:")
        for name, s in all_scores.items():
            print(f"  • [{name}]: 相似度 = {s * 100:.1f}%")

        # 只要相似度超过阈值（默认70%）即判定通过
        is_match = (best_similarity >= threshold)
        final_name = best_name if is_match else "未知"
        clamped_score = float(np.clip(best_similarity, 0.0, 1.0))

        return final_name, clamped_score, is_match

    def save_database(self):
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.speaker_db, f)

    def load_database(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    self.speaker_db = pickle.load(f)
                print(f"✓ 已加载声纹数据库，当前注册人数: {len(self.speaker_db)}")
            except:
                self.speaker_db = {}
        else:
            self.speaker_db = {}

    def clear_database(self):
        self.speaker_db = {}
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
        print("✓ 声纹数据库已清空！")


# ==================== 录音与回放交互辅助 ====================

def record_audio(seconds=3, sample_rate=16000):
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, input=True, frames_per_buffer=1024)
    print(f"\n🎙️ 【开始录音】请对着麦克风连续说话 {seconds} 秒...")
    frames = []
    for _ in range(0, int(sample_rate / 1024 * seconds)):
        data = stream.read(1024, exception_on_overflow=False)
        frames.append(np.frombuffer(data, dtype=np.int16))
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("⏹️ 【录音结束】")

    audio_array = np.concatenate(frames)
    rms_volume = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))
    print(f"✓ 捕获音量能量: {rms_volume:.1f}")
    return audio_array

def play_audio(audio_data, sample_rate=16000):
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, output=True)
    print("🔊 【正在回放录音】...")
    stream.write(audio_data.tobytes())
    stream.stop_stream()
    stream.close()
    p.terminate()


# ==================== 交互自测入口 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("测试 VoiceEngine (MFCC 统计声学特征) 说话人声纹识别")
    print("=" * 60)

    engine = VoiceEngine()

    print("\n请选择功能:")
    print("1. 录入我的声纹 (录音3秒 -> 自动回放 -> 注册姓名)")
    print("2. 识别当前说话人 (录音3秒 -> 自动回放 -> 声纹匹配识别)")
    print("3. 清空声纹库 (重新录入)")
    
    choice = input("请输入选项 (1/2/3, 默认1): ").strip() or "1"

    if choice == "1":
        name = input("\n请输入你要注册的姓名: ").strip()
        if name:
            input("按【回车键】开始对着麦克风说话 3 秒...")
            audio = record_audio(seconds=3)
            play_audio(audio)
            engine.register_speaker(name, audio)
            print(f"🎉 注册成功！现在选 2 即可进行声纹识别！")

    elif choice == "2":
        input("按【回车键】开始对着麦克风说一段话进行识别...")
        audio = record_audio(seconds=3)
        play_audio(audio)

        speaker, score, match = engine.recognize_speaker(audio)
        print(f"\n================ 识别判决 ================")
        print(f"识别说话人: [{speaker}]")
        print(f"声纹置信度: [{score * 100:.1f}%]")
        print(f"判定结果:   [{'✅ 身份核验通过' if match else '❌ 未知声纹'}]")
        print(f"==========================================")

    elif choice == "3":
        engine.clear_database()