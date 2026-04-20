"""
Tokenizer 封装模块（新手说明）
===========================

这个文件只有一个目标：把 HuggingFace 的 `AutoTokenizer` 包一层，
提供 OpenMythos 训练/推理会用到的最小接口：
- `encode(text) -> list[int]`
- `decode(token_ids) -> str`
- `vocab_size`

为什么要封装？
1) 降低主训练脚本对第三方 API 的耦合；
2) 后续替换 tokenizer 时，只改这一处即可；
3) 让测试代码更统一。

References:
- HuggingFace AutoTokenizer docs:
  https://huggingface.co/docs/transformers/main_classes/tokenizer
"""

from transformers import AutoTokenizer

DEFAULT_MODEL_ID = "openai/gpt-oss-20b"


class MythosTokenizer:
    """
    HuggingFace tokenizer wrapper for OpenMythos.

    Args:
        model_id (str): The HuggingFace model ID or path to use with AutoTokenizer.
            Defaults to "openai/gpt-oss-20b".

    Attributes:
        tokenizer: An instance of HuggingFace's AutoTokenizer.

    Example:
        >>> tok = MythosTokenizer()
        >>> ids = tok.encode("Hello world")
        >>> s = tok.decode(ids)
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID):
        """
        Initialize the MythosTokenizer.

        Args:
            model_id (str): HuggingFace model identifier or path to tokenizer files.
        """
        # 统一在这里创建底层 tokenizer，外部训练/推理代码无需关心实现细节。
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

    @property
    def vocab_size(self) -> int:
        """
        Return the size of the tokenizer vocabulary.

        Returns:
            int: The number of unique tokens in the tokenizer vocabulary.
        """
        return self.tokenizer.vocab_size

    def encode(self, text: str) -> list[int]:
        """
        Encode input text into a list of token IDs.

        Args:
            text (str): The input text string to tokenize.

        Returns:
            list[int]: List of integer token IDs representing the input text.
        """
        # 训练场景常用“纯文本 token”而不是额外特殊符号，因此默认关闭 special tokens。
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids: list[int]) -> str:
        """
        Decode a list of token IDs back into a text string.

        Args:
            token_ids (list[int]): A list of integer token IDs to decode.

        Returns:
            str: Decoded string representation of the token IDs.
        """
        # 解码时跳过特殊符号，得到更接近自然文本的可读输出。
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)
