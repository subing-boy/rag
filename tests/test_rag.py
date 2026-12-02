"""
LightRAG 独立引擎全功能自动化自测套件 (沙箱隔离模式)
"""

import sys
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx
import pptx
from pptx.util import Inches

from light_rag import (
    LightRagEngine,
    MetadataDB,
    EmbeddedVectorStore,
    PurePythonEmbeddingProvider,
    DOCXParser,
    PPTXParser,
    ExcelParser,
    MarkdownParser
)
from light_rag.parsers.base_parser import DocumentChunk


def run_standalone_tests():
    print("=" * 65)
    print("🚀 开始执行 LightRAG 独立引擎全链路自测试套件 (沙箱隔离模式)")
    print("=" * 65)

    sandbox_dir = Path("data/rag_test_sandbox")
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True)
    sandbox_db = sandbox_dir / "test_rag.db"
    sandbox_temp = sandbox_dir / "temp"
    sandbox_temp.mkdir(parents=True)

    try:
        # --- 1. 测试 DOCX 解析与 to_markdown() ---
        print("\n[测试 1/6] 验证 Word (.docx) 解析与 to_markdown() 转换...")
        docx_path = sandbox_temp / "测试规范.docx"
        doc = docx.Document()
        doc.add_heading("系统核心架构总览", level=1)
        doc.add_paragraph("本章节描述嵌入式微内核的设计要求。")
        doc.add_heading("通信通道配置", level=2)
        doc.add_paragraph("通道默认波特率设定为 115200。")
        tbl = doc.add_table(rows=2, cols=2)
        tbl.rows[0].cells[0].text = "参数"
        tbl.rows[0].cells[1].text = "数值"
        tbl.rows[1].cells[0].text = "MTU"
        tbl.rows[1].cells[1].text = "512"
        doc.save(str(docx_path))

        parser_docx = DOCXParser()
        parsed_docx = parser_docx.parse(docx_path)
        assert len(parsed_docx.chunks) >= 2
        md_text = parser_docx.to_markdown(docx_path)
        assert "# 系统核心架构总览" in md_text
        assert "## 通信通道配置" in md_text
        assert "| MTU | 512 |" in md_text
        print("  ✔ DOCX 标题层级切片与 Markdown 表格转换验证通过")

        # --- 2. 测试 PPTX 逐页切片与演讲者备注抽取 ---
        print("\n[测试 2/6] 验证 PPTX 幻灯片与演讲者备注提取...")
        pptx_path = sandbox_temp / "架构汇报.pptx"
        prs = pptx.Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        tx = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(8), Inches(1))
        tx.text_frame.text = "系统拓扑全景"
        slide.notes_slide.notes_text_frame.text = "核心潜台词：重点关注网络低时延指标。"
        prs.save(str(pptx_path))

        parser_pptx = PPTXParser()
        parsed_pptx = parser_pptx.parse(pptx_path)
        assert len(parsed_pptx.chunks) == 1
        assert "系统拓扑全景" in parsed_pptx.chunks[0].content
        assert "网络低时延指标" in parsed_pptx.chunks[0].content
        print("  ✔ PPTX 1 Slide = 1 Chunk 与备注提取验证通过")

        # --- 3. 测试 Excel 表头保持的 Markdown 矩阵切片 ---
        print("\n[测试 3/6] 验证 Excel 多 Sheet 与自解释表头切片...")
        import openpyxl
        excel_path = sandbox_temp / "项目预算.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "成本明细"
        ws.append(["科目", "金额", "备注"])
        ws.append(["服务器集群", "50000", "季度核算"])
        wb.save(str(excel_path))

        parser_excel = ExcelParser()
        parsed_excel = parser_excel.parse(excel_path)
        assert len(parsed_excel.chunks) == 1
        assert "工作表: 成本明细" in parsed_excel.chunks[0].location_label
        assert "| 科目 | 金额 | 备注 |" in parsed_excel.chunks[0].content
        print("  ✔ Excel 表头保持切片验证通过")

        # --- 4. 测试 Markdown 标题面包屑切片 ---
        print("\n[测试 4/6] 验证 Markdown 递归标题面包屑维护...")
        md_path = sandbox_temp / "接口规范.md"
        md_path.write_text("""# 1. 协议定义
## 1.1 帧格式
帧起始符固定为 0xAA。
## 1.2 校验和
采用 CRC16-CCITT 校验。
""", encoding="utf-8")

        parser_md = MarkdownParser()
        parsed_md = parser_md.parse(md_path)
        assert len(parsed_md.chunks) == 2
        labels = [c.location_label for c in parsed_md.chunks]
        assert any("1. 协议定义 > 1.1 帧格式" in l for l in labels)
        print("  ✔ Markdown 面包屑栈切片验证通过")

        # --- 5. 测试 LightRagEngine 核心入库与双路混合检索 ---
        print("\n[测试 5/6] 验证 LightRagEngine 嵌入式落库与混合检索加权...")
        mock_llm = MagicMock()
        mock_llm.is_available.return_value = True
        mock_llm.chat_complete.return_value = "根据协议定义，帧起始符为 0xAA。[出处: 接口规范.md, 1. 协议定义 > 1.1 帧格式]"

        engine = LightRagEngine(db_path=sandbox_db, llm=mock_llm)

        # 批量入库所有切片
        all_chunks = parsed_docx.chunks + parsed_pptx.chunks + parsed_excel.chunks + parsed_md.chunks
        engine.index_chunks(all_chunks)

        # 验证双路混合检索
        hits = engine.search("帧起始符是多少？", top_k=3)
        assert len(hits) > 0
        top_hit = hits[0]
        assert any("0xAA" in h["content"] for h in hits)
        print(f"  ✔ 双路混合检索精准命中目标切片: [{top_hit['source_filename']}] (得分: {top_hit['score']})")

        # 验证穿透筛查与章节连续扩展
        grep_res = engine.grep_chunks_by_term("115200")
        assert len(grep_res) >= 1
        adj_res = engine.get_adjacent_chunks(grep_res[0]["doc_id"], grep_res[0]["page_or_slide"], window=1)
        assert len(adj_res) >= 1
        print("  ✔ deep_keyword_grep 穿透筛查与 expand_adjacent_chunks 扩展工具验证正常")

        # 验证文档相似度计算
        sim = engine.compute_similarity("嵌入式微内核设计", "嵌入式微内核的设计要求")
        assert sim > 0.80
        print(f"  ✔ 128维特征向量余弦相似度计算正常 (相似度: {sim:.4f})")

        # --- 6. 验证端到端带出处问答与 Agent Loop ---
        print("\n[测试 6/6] 验证端到端带严格出处问答 (ask) ...")
        ans_res = engine.ask("帧起始符是多少？")
        assert "answer" in ans_res
        assert len(ans_res["sources"]) > 0
        assert any(s["source_filename"] == "接口规范.md" for s in ans_res["sources"])
        print(f"  ✔ 问答生成成功，携带准确出处: {ans_res['sources'][0]['location_label']}")

        # 验证清理
        del_count = engine.delete_document_chunks(parsed_md.chunks[0].doc_id)
        assert del_count == 2
        print("  ✔ delete_document_chunks 级联清理验证正常")

        print("\n" + "=" * 65)
        print("🎉 恭喜！LightRAG 独立引擎全部 6 大自测试用例均 100% 通过！")
        print("=" * 65)

    finally:
        if sandbox_dir.exists():
            shutil.rmtree(sandbox_dir)
            print("🧹 [自动清理] 已彻底销毁沙箱环境，工作区无残留！")


if __name__ == "__main__":
    run_standalone_tests()
