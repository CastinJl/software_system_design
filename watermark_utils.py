#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块名称: watermark_utils.py
算法复现: 基于分块 DCT (离散余弦变换) 的数字图像鲁棒隐形水印
适用场景: 题目三 - 泄密溯源 (Traceability) 与版权保护
"""

import cv2
import numpy as np

class DCTWatermark:
    def __init__(self, block_size=8, q_scale=25.0):
        self.block_size = block_size
        self.q_scale = q_scale

    def _text_to_bits(self, text: str) -> list:
        """文本转二进制比特流"""
        bits = []
        for char in text:
            bin_str = bin(ord(char))[2:].zfill(8)
            bits.extend([int(b) for b in bin_str])
        bits.extend([0] * 8)  # 终止符
        return bits

    def _bits_to_text(self, bits: list) -> str:
        """二进制比特流还原为文本"""
        chars = []
        for i in range(0, len(bits) - 7, 8):
            byte_bits = bits[i:i+8]
            val = int("".join(str(b) for b in byte_bits), 2)
            if val == 0:
                break
            if 32 <= val <= 126:
                chars.append(chr(val))
        return "".join(chars)

    def embed(self, frame: np.ndarray, watermark_text: str) -> np.ndarray:
        """在视频帧 Y 亮度通道嵌入 DCT 频域水印"""
        if frame is None or not watermark_text:
            return frame

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y = np.float32(y)

        bits = self._text_to_bits(watermark_text)
        h, w = y.shape
        bit_idx = 0
        total_bits = len(bits)

        for row in range(0, h - self.block_size + 1, self.block_size):
            for col in range(0, w - self.block_size + 1, self.block_size):
                if bit_idx >= total_bits:
                    break

                block = y[row:row+self.block_size, col:col+self.block_size]
                dct_block = cv2.dct(block)

                if bits[bit_idx] == 1:
                    dct_block[4, 3] = self.q_scale
                else:
                    dct_block[4, 3] = -self.q_scale

                idct_block = cv2.idct(dct_block)
                y[row:row+self.block_size, col:col+self.block_size] = idct_block
                bit_idx += 1

            if bit_idx >= total_bits:
                break

        y = np.uint8(np.clip(y, 0, 255))
        watermarked = cv2.merge([y, cr, cb])
        return cv2.cvtColor(watermarked, cv2.COLOR_YCrCb2BGR)

    def extract(self, frame: np.ndarray, max_chars=20) -> str:
        """从视频帧中提取隐形水印"""
        if frame is None:
            return ""

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, _, _ = cv2.split(ycrcb)
        y = np.float32(y)

        h, w = y.shape
        bits = []
        max_bits = max_chars * 8

        for row in range(0, h - self.block_size + 1, self.block_size):
            for col in range(0, w - self.block_size + 1, self.block_size):
                if len(bits) >= max_bits:
                    break

                block = y[row:row+self.block_size, col:col+self.block_size]
                dct_block = cv2.dct(block)
                bits.append(1 if dct_block[4, 3] > 0 else 0)

            if len(bits) >= max_bits:
                break

        return self._bits_to_text(bits)

if __name__ == "__main__":
    wm = DCTWatermark()
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    e = wm.embed(img, "2024212057")
    res = wm.extract(e)
    print(f"✓ DCT水印提取测试结果: [{res}]")