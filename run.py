#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
工程名称: 2024212057《信息系统软件设计》大作业
模块名称: run_app.py (一键自启动与进程守护主程序)
功能: 自动按序启动发送端与接收端，单指令运行全套系统，退出时自动回收所有进程。
=============================================================================
"""

import subprocess
import sys
import time
import os

def main():
    # 获取当前 Conda 环境正在使用的 Python 解释器路径
    python_exe = sys.executable

    print("=" * 60)
    print("🚀 正在一键启动《信息系统软件设计》多模态身份认证系统...")
    print(f"当前 Python 环境: {python_exe}")
    print("=" * 60)

    # 1. 在后台拉起发送端
    print("\n[1/2] 正在启动音视频发送端 (video_sender.py)...")
    sender_proc = subprocess.Popen(
        [python_exe, "video_sender.py"],
        cwd=os.getcwd()
    )

    # 缓冲等待 1.5 秒，确保发送端 Socket 服务与硬件就绪
    time.sleep(1.5)

    # 2. 拉起接收端主控制台 GUI
    print("[2/2] 正在拉起接收端 GUI 主控制台 (video_receiver.py)...")
    try:
        receiver_proc = subprocess.Popen(
            [python_exe, "video_receiver.py"],
            cwd=os.getcwd()
        )
        # 阻塞等待，直到用户关掉接收端界面
        receiver_proc.wait()
        
    except KeyboardInterrupt:
        print("\n检测到用户中断指令...")
    finally:
        # 3. 接收端关闭后，自动安全回收发送端子进程
        print("\n正在安全关闭后台发送端进程并释放端口...")
        if sender_proc.poll() is None:
            sender_proc.terminate()
            try:
                sender_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                sender_proc.kill()
        print("✓ 全套系统已安全退出！")

if __name__ == "__main__":
    main()