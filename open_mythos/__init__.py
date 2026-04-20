"""
OpenMythos 包导出入口（新手说明）
==============================

这个文件决定了用户执行 `from open_mythos import ...` 时能拿到哪些符号。
常见用途：
- 统一对外 API（避免用户直接依赖内部文件路径）
- 隐藏暂不稳定的内部实现细节
- 让文档示例更简洁

如果你是初学者，建议优先从这里导出的以下对象开始：
- `MythosConfig`
- `OpenMythos`
- `mythos_1b` / `mythos_3b`
- `MythosTokenizer`
"""

from open_mythos.main import (
    ACTHalting,
    Expert,
    GQAttention,
    LoRAAdapter,
    LTIInjection,
    MLAttention,
    MoEFFN,
    MythosConfig,
    OpenMythos,
    RecurrentBlock,
    RMSNorm,
    TransformerBlock,
    apply_rope,
    loop_index_embedding,
    precompute_rope_freqs,
)
from open_mythos.tokenizer import MythosTokenizer
from open_mythos.variants import (
    mythos_1b,
    mythos_1t,
    mythos_3b,
    mythos_10b,
    mythos_50b,
    mythos_100b,
    mythos_500b,
)

# __all__ 明确声明对外稳定 API，避免用户误用内部实现细节。
__all__ = [
    "MythosConfig",
    "RMSNorm",
    "GQAttention",
    "MLAttention",
    "Expert",
    "MoEFFN",
    "LoRAAdapter",
    "TransformerBlock",
    "LTIInjection",
    "ACTHalting",
    "RecurrentBlock",
    "OpenMythos",
    "precompute_rope_freqs",
    "apply_rope",
    "loop_index_embedding",
    "mythos_1b",
    "mythos_3b",
    "mythos_10b",
    "mythos_50b",
    "mythos_100b",
    "mythos_500b",
    "mythos_1t",
    "load_tokenizer",
    "get_vocab_size",
    "MythosTokenizer",
]
