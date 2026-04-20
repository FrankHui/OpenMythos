"""
预设配置示例（新手说明）
======================

这个脚本展示“如何直接使用预设模型配置”：
- 通过 `mythos_1b()` 获取完整 `MythosConfig`
- 用配置实例化 `OpenMythos`
- 统计参数规模

适合用来快速理解：同一个模型类如何通过不同配置扩展到不同参数量级。

References:
- Dataclass usage: https://docs.python.org/3/library/dataclasses.html
- OpenMythos variants: https://github.com/kyegomez/OpenMythos
"""

from open_mythos import (
    mythos_1b,
    OpenMythos,
)

# 直接取预设配置，避免手动填一长串超参数。
cfg = mythos_1b()
model = OpenMythos(cfg)

# 参数量是判断模型规模最直观的指标之一。
total = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total:,}")
