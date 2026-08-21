#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块名称: sm4_utils.py
算法实现: 国密 SM4 分组密码算法 (基于课程组指定 gmalg 库复现)
工作模式: SM4-CBC 模式 + PKCS7 填充
"""

import gmalg
from gmalg import utils
from gmalg.bcmode import BlockCipherModeCBC

# 预设 16 字节(128位) SM4 密钥与初始化向量 IV
SM4_KEY = bytes.fromhex("0123456789ABCDEFFEDCBA9876543210")
SM4_IV  = bytes.fromhex("FEDCBA98765432100123456789ABCDEF")

class SM4Crypto:
    def __init__(self, key=SM4_KEY, iv=SM4_IV):
        """初始化基于 gmalg 的 SM4-CBC 加密器"""
        self.key = key
        self.iv = iv
        self.padder = utils.DataPadder(16, utils.PADDING_MODE.PKCS7)

    def encrypt(self, data: bytes) -> bytes:
        """SM4-CBC 加密"""
        cipher_cbc = BlockCipherModeCBC(gmalg.SM4(self.key), iv=self.iv)
        padded_data = self.padder.pad(data)
        return cipher_cbc.encrypt(padded_data)

    def decrypt(self, encrypted_data: bytes) -> bytes:
        """SM4-CBC 解密"""
        cipher_cbc = BlockCipherModeCBC(gmalg.SM4(self.key), iv=self.iv)
        decrypted_padded = cipher_cbc.decrypt(encrypted_data)
        return self.padder.unpad(decrypted_padded)

if __name__ == "__main__":
    sm4 = SM4Crypto()
    test_bytes = b"Test SM4 Encryption"
    c = sm4.encrypt(test_bytes)
    p = sm4.decrypt(c)
    assert p == test_bytes
    print("✓ gmalg SM4 单元测试通过！")