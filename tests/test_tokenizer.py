"""
Tokenizer 测试（新手说明）
========================

本测试文件主要验证三件事：
1) tokenizer 能正常加载；
2) `encode/decode/vocab_size` 接口行为稳定；
3) 基础 round-trip（文本 -> token -> 文本）可用。

这些测试不是为了追求“语义完全一致”，而是做接口与回归保护：
一旦 tokenizer 模型或封装方式变化，能够第一时间发现兼容性问题。

References:
- HuggingFace tokenizer guide:
  https://huggingface.co/docs/transformers/main_classes/tokenizer
- PyTest fixtures:
  https://docs.pytest.org/en/stable/how-to/fixtures.html
"""

import pytest
from open_mythos.tokenizer import MythosTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    # fixture 只初始化一次，减少重复加载 tokenizer 的开销。
    tok = MythosTokenizer()
    print(f"\nLoaded tokenizer: {tok.tokenizer.name_or_path}")
    return tok


def test_loads(tokenizer):
    assert tokenizer is not None
    print(f"Tokenizer: {tokenizer}")


def test_vocab_size(tokenizer):
    size = tokenizer.vocab_size
    print(f"Vocab size: {size:,}")
    assert size > 0


def test_encode_returns_list_of_ints(tokenizer):
    ids = tokenizer.encode("Hello, world!")
    print(f"encode('Hello, world!') → {ids}")
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert len(ids) > 0


def test_encode_empty_string(tokenizer):
    ids = tokenizer.encode("")
    print(f"encode('') → {ids}")
    assert isinstance(ids, list)


def test_decode_returns_string(tokenizer):
    ids = tokenizer.encode("Hello, world!")
    text = tokenizer.decode(ids)
    print(f"decode({ids}) → '{text}'")
    assert isinstance(text, str)


def test_roundtrip(tokenizer):
    original = "The quick brown fox jumps over the lazy dog."
    ids = tokenizer.encode(original)
    recovered = tokenizer.decode(ids)
    print(f"original:  '{original}'")
    print(f"token ids: {ids}")
    print(f"recovered: '{recovered}'")
    # 不强求逐字完全相同，主要验证 encode/decode 基本可逆与接口稳定。
    assert original in recovered or recovered in original


def test_encode_long_text(tokenizer):
    text = "OpenMythos is a recurrent depth transformer. " * 100
    ids = tokenizer.encode(text)
    print(f"Long text ({len(text)} chars) → {len(ids)} tokens")
    assert len(ids) > 100


def test_custom_model_id():
    tok = MythosTokenizer(model_id="openai/gpt-oss-20b")
    print(f"Custom model_id vocab size: {tok.vocab_size:,}")
    assert tok.vocab_size > 0


def test_vocab_size_consistent(tokenizer):
    outer = tokenizer.vocab_size
    inner = tokenizer.tokenizer.vocab_size
    print(f"vocab_size property: {outer:,}  |  inner tokenizer.vocab_size: {inner:,}")
    assert outer == inner


if __name__ == "__main__":
    pytest.main([__file__, "--verbose", "-s"])
