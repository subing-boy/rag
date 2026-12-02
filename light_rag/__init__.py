"""
LightRAG - 轻量级、嵌入式、纯 Python 高性能 RAG 与文档解析引擎
"""

from light_rag.engine import LightRagEngine
from light_rag.parsers.base_parser import BaseParser, DocumentChunk, ParsedDocument
from light_rag.parsers import (
    DOCXParser,
    PPTXParser,
    ExcelParser,
    MSGParser,
    MarkdownParser,
    get_parser_for_file
)
from light_rag.storage.metadata_db import MetadataDB
from light_rag.storage.vector_store import BaseVectorStore, EmbeddedVectorStore
from light_rag.llm import (
    get_llm_provider,
    get_embedding_provider,
    BaseLLMProvider,
    BaseEmbeddingProvider,
    PurePythonEmbeddingProvider,
    DeepSeekProvider
)

__version__ = "0.1.0"

__all__ = [
    "LightRagEngine",
    "BaseParser",
    "DocumentChunk",
    "ParsedDocument",
    "DOCXParser",
    "PPTXParser",
    "ExcelParser",
    "MSGParser",
    "MarkdownParser",
    "get_parser_for_file",
    "MetadataDB",
    "BaseVectorStore",
    "EmbeddedVectorStore",
    "get_llm_provider",
    "get_embedding_provider",
    "BaseLLMProvider",
    "BaseEmbeddingProvider",
    "PurePythonEmbeddingProvider",
    "DeepSeekProvider",
]
