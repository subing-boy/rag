"""
LLM 与 Embedding 提供商工厂模块
"""

import os
from typing import Optional
from light_rag.llm.base_provider import BaseLLMProvider
from light_rag.llm.deepseek_provider import DeepSeekProvider
from light_rag.llm.embeddings import BaseEmbeddingProvider, PurePythonEmbeddingProvider


def get_llm_provider(
    provider_type: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    timeout: int = 60,
    max_retries: int = 3
) -> BaseLLMProvider:
    """
    根据配置实例化 LLM 提供商对象
    """
    p_type = (provider_type or os.getenv("DEFAULT_LLM_PROVIDER", "deepseek")).lower()

    if p_type == "deepseek":
        return DeepSeekProvider(
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY", ""),
            base_url=base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model_name=model_name or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            timeout=timeout,
            max_retries=max_retries
        )
    else:
        raise ValueError(f"暂不支持的 LLM 提供商类型: {p_type}")


def get_embedding_provider(dimension: int = 128) -> BaseEmbeddingProvider:
    """
    获取默认的嵌入式轻量向量模型 (纯 Python 零依赖 N-gram 哈希投影)
    """
    return PurePythonEmbeddingProvider(dimension=dimension)
