# LightRAG (Lightweight Embedded Pure-Python RAG Engine)

一个极轻量、嵌入式、高性能的纯 Python RAG（检索增强生成）与文档结构化解析引擎 SDK。
专为解决传统 RAG 框架依赖沉重（动辄上百兆、强绑定 C++ 编译库）、Office 切片格式丢失与生僻专有名词检索淹没问题而设计。

---

## 核心特性

1. **六大主流办公与技术格式原生深度解析**
   - **Word (.docx)**：按 Heading 1/2/3 标题层级切片，自动维护章节面包屑路径；支持内置 to_markdown() 无损转录。
   - **PowerPoint (.pptx)**：严格执行 1 Slide = 1 Chunk 原子切片，深度挖掘正文、表格与**演讲者备注（Speaker Notes）**。
   - **Excel 电子表格 (.xlsx)**：多 Sheet 遍历，以数据块维护表头生成自解释 Markdown 表格，出处精准到行号。
   - **Outlook 邮件 (.msg)**：抽取发件人、收件人、时间与主题，置顶作为切片前置上下文。
   - **Markdown / 纯文本 (.md, .txt)**：递归识别 # 标题层级，构建清晰的面包屑栈，支持语义段落自适应分块。

2. **纯 Python 128 维特征向量与余弦几何引擎**
   - 零 PyTorch / CUDA 依赖，基于 N-gram 滑窗哈希投影与 L2 归一化计算 128 维语义特征向量。
   - 在任意跨平台环境（Windows, Linux, macOS, WSL）及 Python 3.9 ~ 3.14 均可秒级启动运行。

3. **双路混合检索与多概念交集加权算法 (Intersection Bonus)**
   - **50% 语义向量余弦夹角 + 50% 稀疏专有名词概念加权**。
   - 内置复合短语防饱和去重、概念覆盖率惩罚（Coverage Ratio）与**多概念交集奖励 (+0.35)**，彻底消除长句通用词淹没核心生僻术语的痛点。

4. **4 轮 Agent Loop 自主深度筛查与上下文自愈**
   - 当初次检索未覆盖核心专有名词时，Agent 自动唤醒维测工具箱：
     - deep_keyword_grep：全库穿透检索目标实体；
     - expand_adjacent_chunks：自动抓取目标章节前后连续上下文；
   - 带有硬编码上限（默认最多 4 轮）与工具调用去重锁，物理级杜绝死循环。

5. **嵌入式双轨制存储（SQLite + RAM Cache）**
   - 单 SQLite 文件持久化落盘，重启不丢失；
   - 启动时自动将切片与向量载入内存缓存，500+ 切片检索延迟控制在 1~2 毫秒 内。

---

## 安装

### 方式 1：直接通过 GitHub 安装
```bash
pip install git+https://github.com/subing-boy/rag.git
```

### 方式 2：本地源码可编辑安装
```bash
git clone https://github.com/subing-boy/rag.git
cd rag
pip install -e .
```

---

## 5 分钟极速上手

```python
from pathlib import Path
from light_rag import LightRagEngine, get_llm_provider

# 1. 初始化 RAG 引擎 (传入 SQLite 存储路径与 LLM 提供商)
engine = LightRagEngine(
    db_path="data/my_knowledge.db",
    llm=get_llm_provider(
        provider_type="deepseek",
        api_key="sk-your-api-key",
        base_url="https://api.deepseek.com",
        model_name="deepseek-chat"
    )
)

# 2. 解析文档并批量建立索引 (支持 .docx, .pptx, .xlsx, .msg, .md, .txt)
parsed_doc = engine.parse_document("系统架构设计规范.docx")
engine.index_chunks(parsed_doc.chunks)

# 3. 带精准出处溯源问答 (内置双路混合检索与 4 轮 Agent Loop)
result = engine.ask("通信通道的默认 MTU 配置是多少？")

print("💡 回答:", result["answer"])
print("📌 知识出处证据列表:")
for s in result["sources"]:
    print(f"  • {s['source_filename']} -> {s['location_label']} (匹配度: {s['score']})")

# 4. Word 文档纯净 Markdown 转录
from light_rag import DOCXParser
md_content = DOCXParser().to_markdown("系统架构设计规范.docx")
Path("系统架构设计规范.md").write_text(md_content, encoding="utf-8")
```

---

## 运行单元测试

项目自带沙箱隔离的端到端自动化测试套件：
```bash
python3 tests/test_rag.py
```
*(自测套件运行在临时沙箱中，测试完成后自动彻底销毁，工作区 0 残留)*

---

## 开源许可证

本项目基于 [MIT License](LICENSE) 开源协议。
