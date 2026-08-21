#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===================================================
模块名称: sm4_utils.py
算法实现: 国密 SM4 分组密码算法 (基于课程组指定 gmalg 库复现)
参考开源: https://github.com/ww-rm/gmalg
模式标准: SM4-CBC 工作模式 + PKCS7 填充
===================================================
"""

import gmalg
from gmalg import utils
from gmalg.bcmode import BlockCipherModeCBC

# 预设 16 字节(128位) SM4 密钥与初始化向量 IV (完全符合 gmalg 标准)
SM4_KEY = bytes.fromhex("0123456789ABCDEFFEDCBA9876543210")
SM4_IV  = bytes.fromhex("FEDCBA98765432100123456789ABCDEF")

class SM4Crypto:
    def __init__(self, key=SM4_KEY, iv=SM4_IV):
        """初始化基于 gmalg 库的 SM4-CBC 加密器"""
        self.key = key
        self.iv = iv
        self.padder = utils.DataPadder(16, utils.PADDING_MODE.PKCS7)

    def encrypt(self, data: bytes) -> bytes:
        """SM4 加密 (带 PKCS7 填充)"""
        # 实例化 SM4-CBC 模式
        cipher_cbc = BlockCipherModeCBC(gmalg.SM4(self.key), iv=self.iv)
        # 填充后加密
        padded_data = self.padder.pad(data)
        return cipher_cbc.encrypt(padded_data)

    def decrypt(self, encrypted_data: bytes) -> bytes:
        """SM4 解密 (带 PKCS7 去填充)"""
        cipher_cbc = BlockCipherModeCBC(gmalg.SM4(self.key), iv=self.iv)
        decrypted_padded = cipher_cbc.decrypt(encrypted_data)
        return self.padder.unpad(decrypted_padded)


# ================== 单元测试 ==================
if __name__ == "__main__":
    print("=" * 60)
    print("测试基于课程组开源库 gmalg 的 SM4-CBC 加解密...")
    print("=" * 60)

    sm4 = SM4Crypto()
    test_data = b"Hello, this is confidential multimedia stream data!"
    print(f"1. 原始明文: {test_data}")

    # 加密
    cipher = sm4.encrypt(test_data)
    print(f"2. gmalg-SM4 加密密文: {cipher.hex()[:40]}... (共{len(cipher)}字节)")

    # 解密
    plain = sm4.decrypt(cipher)
    print(f"3. gmalg-SM4 解密明文: {plain}")

    if plain == test_data:
        print("\n🎉【验证成功】完全基于课程组 gmalg 库复现 SM4 国密传输！")
    else:
        print("\n❌ 解密验证失败")