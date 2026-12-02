"""
==============================================================================
模块名称: light_rag/engine.py
功能描述: 独立 RAG 引擎高层门面类 (LightRagEngine)
          整合以下核心能力：
          1. 多格式文档结构化解析 (DOCX, PPTX, Excel, MSG, Markdown, TXT)
          2. SQLite 关系持久化与嵌入式向量落库
          3. 双路混合检索 (Dense 50% + Sparse 50%)、概念去重与交集奖励 (Intersection Bonus)
          4. 4 轮 Agent Loop 自主深度筛查 (deep_keyword_grep + expand_adjacent_chunks)
          5. 严格带出处的 Prompt 组装与大模型问答生成
          6. 文档指纹与相似度快速比对工具 (用于跨格式版本归纳)
==============================================================================
"""

import re
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple

from light_rag.parsers import get_parser_for_file
from light_rag.parsers.base_parser import BaseParser, DocumentChunk, ParsedDocument
from light_rag.storage.metadata_db import MetadataDB
from light_rag.storage.vector_store import BaseVectorStore, EmbeddedVectorStore
from light_rag.llm import get_llm_provider, get_embedding_provider
from light_rag.llm.base_provider import BaseLLMProvider
from light_rag.llm.embeddings import BaseEmbeddingProvider


class LightRagEngine:
    """
    轻量化嵌入式 RAG 核心引擎
    """
    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        llm: Optional[BaseLLMProvider] = None,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        metadata_db: Optional[MetadataDB] = None,
        vector_store: Optional[BaseVectorStore] = None,
        max_agent_loops: int = 4
    ) -> None:
        self.llm = llm or get_llm_provider()
        self.embedding = embedding_provider or get_embedding_provider()
        self.metadata_db = metadata_db or MetadataDB(db_path=Path(db_path) if db_path else None)
        self.vector_store = vector_store or EmbeddedVectorStore(
            metadata_db=self.metadata_db,
            embedding_provider=self.embedding
        )
        self.max_agent_loops = max_agent_loops

    def parse_document(self, file_path: Union[str, Path], doc_id: Optional[str] = None) -> ParsedDocument:
        """根据文件后缀分发专属解析器并输出结构化切片"""
        p = Path(file_path).resolve()
        parser = get_parser_for_file(p)
        return parser.parse(p, doc_id=doc_id)

    def index_chunks(self, chunks: Union[List[DocumentChunk], List[Dict[str, Any]]]) -> None:
        """为切片计算 128 维特征向量并持久化至 SQLite 及内存缓存"""
        chunks_data = [c.to_dict() if hasattr(c, "to_dict") else c for c in chunks]
        self.vector_store.add_chunks(chunks_data)

    def delete_document_chunks(self, doc_id: str) -> int:
        """级联清除指定文档的历史切片与向量缓存"""
        count = self.metadata_db.delete_chunks_by_doc_id(doc_id)
        self.vector_store._reload_cache()
        return count

    @staticmethod
    def clean_query_and_extract_keywords(raw_query: str) -> Tuple[str, List[str]]:
        """纯本地提问停用词过滤与英文/核心专有名词提取"""
        query = raw_query.strip()
        stop_patterns = [
            r"帮我查一下", r"查一下", r"帮我看看", r"找一下", r"寻找", r"请问",
            r"在知识库中", r"知识库中", r"相关的内容", r"具体内容", r"具体实现",
            r"有哪些", r"是什么", r"怎么样", r"详细说明", r"核心内容", r"介绍一下",
            r"请写出一个具体的需求文档", r"写出一个需求文档", r"写一个需求方案",
            r"生成技术方案", r"制作需求方案", r"需求方案", r"技术方案"
        ]
        cleaned = query
        for pat in stop_patterns:
            cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)

        cleaned = re.sub(r"[？?！!，,。；;]+", " ", cleaned)
        clean_text = " ".join(cleaned.split()).strip()

        english_phrases = re.findall(r"[a-zA-Z0-9]+(?:\s+[a-zA-Z0-9]+)+", query)
        english_words = re.findall(r"[a-zA-Z0-9]+", query)
        all_terms = [p.lower() for p in english_phrases] + [w.lower() for w in english_words]

        kw_stopwords = {"and", "or", "the", "a", "an", "in", "on", "of", "to", "for", "with", "by", "at", "doc", "docx", "pptx", "md", "txt"}
        final_kws = []
        for kw in all_terms:
            if kw not in kw_stopwords and len(kw) >= 2 and kw not in final_kws:
                final_kws.append(kw)

        return (clean_text if clean_text else query, final_kws)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """执行双路混合检索并重排"""
        clean_text, keywords = self.clean_query_and_extract_keywords(query)
        q_vec = self.embedding.embed_text(clean_text)
        return self.vector_store.search(
            query_vector=q_vec,
            top_k=top_k,
            filter_doc_id=filter_doc_id,
            keywords=keywords
        )

    def compute_similarity(self, text1: str, text2: str) -> float:
        """计算两段文本在 128 维特征向量空间下的余弦相似度"""
        v1 = self.embedding.embed_text(text1)
        v2 = self.embedding.embed_text(text2)
        return BaseEmbeddingProvider.cosine_similarity(v1, v2)

    def grep_chunks_by_term(self, term: str, doc_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """全库穿透筛查特定专有名词"""
        return self.metadata_db.grep_chunks_by_term(term, doc_id=doc_id)

    def get_adjacent_chunks(self, doc_id: str, page_or_slide: int, window: int = 1) -> List[Dict[str, Any]]:
        """获取前后邻近连续切片"""
        return self.metadata_db.get_adjacent_chunks(doc_id, page_or_slide, window=window)

    def ask(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_id: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        带精准出处证据的端到端 RAG 问答 (含 4 轮 Agent Loop 自主深度筛查)
        """
        start_time = time.time()
        clean_text, keywords = self.clean_query_and_extract_keywords(query)
        active_chunks = self.search(query, top_k=top_k, filter_doc_id=filter_doc_id)

        # Agent Loop 自主判定与补全证据
        loop_count = 0
        called_tools = []
        searched_terms = set()

        while loop_count < self.max_agent_loops:
            loop_count += 1
            missing_keywords = []
            if keywords:
                for kw in keywords:
                    if kw in searched_terms:
                        continue
                    covered = any(kw in c.get("content", "").lower() or kw in c.get("location_label", "").lower() for c in active_chunks)
                    if not covered:
                        missing_keywords.append(kw)

            if not missing_keywords:
                break

            target_kw = missing_keywords[0]
            searched_terms.add(target_kw)

            grep_hits = self.grep_chunks_by_term(target_kw, doc_id=filter_doc_id)
            called_tools.append({
                "round": loop_count,
                "tool": "deep_keyword_grep",
                "args": {"term": target_kw},
                "hits": len(grep_hits)
            })

            if grep_hits:
                existing_cids = {c.get("chunk_id") for c in active_chunks}
                newly_added = 0
                for hit in grep_hits[:2]:
                    if hit["chunk_id"] not in existing_cids:
                        hit_copy = dict(hit)
                        hit_copy["score"] = 0.85
                        active_chunks.append(hit_copy)
                        existing_cids.add(hit["chunk_id"])
                        newly_added += 1

                if newly_added > 0:
                    first_hit = grep_hits[0]
                    adj_hits = self.get_adjacent_chunks(first_hit["doc_id"], first_hit["page_or_slide"], window=1)
                    called_tools.append({
                        "round": loop_count,
                        "tool": "expand_adjacent_chunks",
                        "args": {"doc_id": first_hit["doc_id"], "page": first_hit["page_or_slide"]},
                        "hits": len(adj_hits)
                    })
                    for adj in adj_hits:
                        if adj["chunk_id"] not in existing_cids:
                            adj_copy = dict(adj)
                            adj_copy["score"] = 0.75
                            active_chunks.append(adj_copy)
                            existing_cids.add(adj["chunk_id"])

        active_chunks.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        final_chunks = active_chunks[:max(top_k, 5)]

        context_parts = []
        sources_meta = []
        for idx, chunk in enumerate(final_chunks, start=1):
            src_file = chunk.get("source_filename", "未知文件")
            location = chunk.get("location_label", f"第{chunk.get('page_or_slide', idx)}部分")
            score = chunk.get("score", 0.0)

            context_parts.append(
                f"【参考材料 {idx}】 (来源: {src_file} | 坐标: {location} | 匹配度: {score:.2f})\n"
                f"{chunk.get('content', '')}\n"
            )
            sources_meta.append({
                "chunk_id": chunk.get("chunk_id"),
                "source_filename": src_file,
                "location_label": location,
                "score": round(score, 4)
            })

        materials_text = "\n".join(context_parts) if context_parts else "（知识库中暂未检索到相关内容）"

        system_prompt = (
            "你是一个严谨的专业文档知识管家问答助手。你的任务是根据提供的知识库材料回答用户的问题。\n\n"
            "【强制遵守的核心规则】:\n"
            "1. 每一个事实、数据、决策或技术方案，必须且只能基于下方的参考材料；\n"
            "2. 每一个关键事实陈述的句末，必须严格附带引用标签: [出处: 文档名, 章节或位置]；\n"
            "3. 如果参考材料中完全没有答案，请明确回答'根据当前文档知识库，未找到关于该问题的确切记录'，严禁产生幻觉或编造事实；\n"
            "4. 保持排版规范、结构清晰、逻辑严密。"
        )

        user_content = f"【参考材料】:\n{materials_text}\n\n【用户提问】: {query}\n\n请给出严谨详尽的带出处解答："

        messages = [{"role": "system", "content": system_prompt}]
        if conversation_history:
            messages.extend(conversation_history[-4:])
        messages.append({"role": "user", "content": user_content})

        answer = self.llm.chat_complete(messages, temperature=0.3)
        elapsed_ms = (time.time() - start_time) * 1000.0

        return {
            "query": query,
            "answer": answer,
            "sources": sources_meta,
            "chunks_count": len(final_chunks),
            "elapsed_ms": round(elapsed_ms, 2),
            "called_tools": called_tools,
            "materials_text": materials_text,
            "system_prompt": system_prompt,
            "messages": messages
        }
