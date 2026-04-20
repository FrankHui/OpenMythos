"""
最小可运行示例（新手说明）
========================

这个脚本演示如何：
1) 构建一个小尺寸 `MythosConfig`；
2) 执行一次前向得到 logits；
3) 执行一次自回归生成；
4) 读取循环注入矩阵 A 的稳定性指标（最大谱半径分量）。

建议先跑这个文件，确认环境可用，再尝试训练脚本。

References:
- PyTorch quickstart: https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
- OpenMythos README: https://github.com/kyegomez/OpenMythos
"""

import torch
from open_mythos.main import OpenMythos, MythosConfig


attn_type = "mla"  # or "gqa"

# 先设置一份公共基础配置，再按注意力类型补充差异参数。
base = {
    "vocab_size": 1000,
    "dim": 256,
    "n_heads": 8,
    "max_seq_len": 128,
    "max_loop_iters": 4,
    "prelude_layers": 1,
    "coda_layers": 1,
    "n_experts": 8,
    "n_shared_experts": 1,
    "n_experts_per_tok": 2,
    "expert_dim": 64,
    "lora_rank": 8,
    "attn_type": attn_type,
}

if attn_type == "gqa":
    cfg = MythosConfig(**base, n_kv_heads=2)
else:
    cfg = MythosConfig(
        **base,
        n_kv_heads=8,
        kv_lora_rank=32,
        q_lora_rank=64,
        qk_rope_head_dim=16,
        qk_nope_head_dim=16,
        v_head_dim=16,
    )

model = OpenMythos(cfg)
total = sum(p.numel() for p in model.parameters())
print(f"\n[{attn_type.upper()}] Parameters: {total:,}")

# 模拟一批 token 输入，走一次前向。
ids = torch.randint(0, cfg.vocab_size, (2, 16))
logits = model(ids, n_loops=4)
print(f"[{attn_type.upper()}] Logits shape: {logits.shape}")

# 生成时可增大 n_loops，观察“推理深度扩展”效果。
out = model.generate(ids, max_new_tokens=8, n_loops=8)
print(f"[{attn_type.upper()}] Generated shape: {out.shape}")

A = model.recurrent.injection.get_A()
print(
    f"[{attn_type.upper()}] Spectral radius ρ(A) max: {A.max().item():.4f} (must be < 1)"
)
