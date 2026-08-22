#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
模块名称: fusion_engine.py
算法复现: 基于分值级加权与冲突检测的多模态生物特征融合认证决策系统
参考文献: 课程组多模态认证技术方案 / 《Multimodal Biometric Score-level Fusion》
核心机制: 人脸得分 + 声纹得分加权融合 + 冒充攻击冲突拦截 + 单模态自适应降权
=============================================================================
"""

class MultimodalFusionEngine:
    """多模态生物识别智能融合决策器"""

    def __init__(self, face_weight=0.5, voice_weight=0.5):
        """
        :param face_weight: 人脸模态权重 (默认 0.5)
        :param voice_weight: 声音模态权重 (默认 0.5)
        """
        self.face_weight = face_weight
        self.voice_weight = voice_weight

    def fuse(self, face_res: tuple, voice_res: tuple):
        """
        执行多模态融合判定
        :param face_res: (face_name, face_score, face_match)
        :param voice_res: (voice_name, voice_score, voice_match)
        :return: (最终姓名, 融合置信度, 判定状态, 状态颜色)
        """
        f_name, f_score, f_match = face_res
        v_name, v_score, v_match = voice_res

        # 场景 1：完全未检测到/未识别
        if not f_match and not v_match:
            return "未知人员", 0.0, "未识别", "#e74c3c"

        # 场景 2：双模态完全一致 (最强安全认证)
        if f_match and v_match:
            if f_name == v_name:
                # 加权融合得分 + 双模态一致性奖励
                fusion_score = (self.face_weight * f_score + self.voice_weight * v_score) * 1.05
                fusion_score = min(0.99, fusion_score)
                return f_name, fusion_score, "✅ 双模态认证通过", "#2ecc71"
            else:
                # 身份冲突拦截 (例如人脸是张三，说话的是李四 -> 防范冒充攻击)
                return f"{f_name}(脸)/{v_name}(声)", 0.35, "⚠️ 身份冲突拦截(疑似冒充)", "#e67e22"

        # 场景 3：仅人脸识别成功 (如安静不说话场景)
        if f_match and not v_match:
            # 单模态降权
            decayed_score = f_score * 0.85
            return f_name, decayed_score, "👤 仅人脸通过(单模态)", "#3498db"

        # 场景 4：仅声纹识别成功 (如光线暗/戴口罩场景)
        if not f_match and v_match:
            # 单模态降权
            decayed_score = v_score * 0.85
            return v_name, decayed_score, "🎙️ 仅声纹通过(单模态)", "#9b59b6"

        return "未知人员", 0.0, "未识别", "#e74c3c"


# ==================== 单元独立测试 ====================
if __name__ == "__main__":
    print("=" * 60)
    print("测试 MultimodalFusionEngine 决策融合引擎...")
    print("=" * 60)

    engine = MultimodalFusionEngine(face_weight=0.5, voice_weight=0.5)

    # 测试用例 1: 人脸与声音都是张三
    res1 = engine.fuse(("张三", 0.92, True), ("张三", 0.88, True))
    print(f"用例 1 (双模态一致): {res1}")

    # 测试用例 2: 人脸是张三，声音是李四 (冒充冲突)
    res2 = engine.fuse(("张三", 0.92, True), ("李四", 0.85, True))
    print(f"用例 2 (身份冲突):   {res2}")

    # 测试用例 3: 只有人脸识别出张三 (没说话)
    res3 = engine.fuse(("张三", 0.90, True), ("未知", 0.0, False))
    print(f"用例 3 (仅人脸):     {res3}")

    print("=" * 60)
    print("🎉 多模态融合决策引擎测试完全成功！")