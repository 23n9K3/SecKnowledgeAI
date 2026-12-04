# SecKnowledge AI

**A Cybersecurity Knowledge Assistant with RAG and QLoRA Fine-Tuning**  
基于 RAG 与 QLoRA 微调的网络安全领域知识问答系统。

精简的研究源码项目：RAG 提供可更新的标准文档证据，QLoRA 用于领域表达与指令遵循。两者通过四组对照实验独立评估，不把参数微调当作知识库更新机制。

当前交付是源码与 CPU 验证版本。没有下载模型权重，没有执行真实 GPU 推理、索引构建、微调或正式 Benchmark。所有 GPU 路径状态均为 **Not Run / Pending GPU Validation**，没有报告模型效果或提升比例。

本地验收（2026-12-04）：Python 3.10.9 / 已有 pytest 9.0.3 执行 **17 tests passed**；Python 3.11.18 完成语法编译检查。六个 CLI 的 `--help`、两份 YAML、样例数据分组划分及 Git 忽略规则均已检查。未安装完整 GPU 依赖集合；`requirements.txt` 中的 pytest 固定版本未在本机安装验证。

## 技术设计

- PyMuPDF/TXT 按页解析，基于 BGE tokenizer 的 512-token 窗口与 64-token 重叠；保留文档、页码、来源、内容哈希 Chunk ID。
- BGE-M3 归一化 Dense + 真实 BM25，应用层 RRF 融合；保留专业复合词及组成词，支持中文字符。
- BGE-Reranker CrossEncoder 批量打分，Qdrant Local 持久化，无需数据库服务。
- 引用仅接受当前检索集合 ID，来源字段从 Chunk Metadata 构造；无证据或无效输出拒答。
- Transformers/PEFT/TRL/bitsandbytes 的真实 NF4 QLoRA 路径；BF16、双重量化、模块检查、梯度累积、梯度检查点、Validation Loss、断点续训及 Adapter 导出。
- 最后一个 Assistant 回合计算损失；系统、用户、历史对话、Padding 均为 `-100`。训练和推理共享非思考 Chat Template。模板前缀不一致会立即停止，避免静默训练错误标签。

```mermaid
flowchart LR
  A[官方 PDF / TXT] --> B[解析与 Token 分块]
  B --> C[BGE-M3 / Qdrant Local]
  B --> D[BM25 语料索引]
  Q[问题] --> C
  Q --> D
  C --> E[RRF]
  D --> E
  E --> F[BGE-Reranker]
  F --> G[证据上下文]
  G --> H[Qwen3 基础模型 / LoRA]
  H --> I[JSON 校验与引用映射]
  B --> J[SFT 候选与人工审核]
  J --> K[按文档划分]
  K --> L[NF4 QLoRA / TRL]
  L --> H
```

RRF 使用从 1 开始的名次：`score(d) = Σ 1 / (60 + rank(d))`。默认 Dense/BM25 各 30，融合 20，重排 5。BM25 从持久化 `chunks.json` 重建，避免不安全的 pickle。索引目录已存在时拒绝覆盖；修改 Embedding 或分块配置后使用新目录重建。

## 文件结构

```text
configs/           rag.yaml、qlora.yaml
data/              sample_sft.jsonl、sample_eval.jsonl
src/               ingest、retriever、reranker、rag、model、dataset、trainer、metrics
scripts/           download_data、build_index、build_dataset、train_qlora、inference、evaluate
tests/test_core.py CPU 测试
```

## 环境与安装

目标为 Python 3.11、Linux/WSL2、支持 BF16 的 NVIDIA GPU；4B QLoRA 建议有充足显存的单卡，实际峰值由训练记录，未做容量保证。RTX 5090 应使用支持 Blackwell 的 CUDA 构建及匹配驱动。以下固定版本依据官方 API 文档选择，是待 GPU 集成验证的配套版本，不是已实测的兼容性声明。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'No GPU')"
```

安装命令参考 [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)。接口参考 [Transformers 4.56.2 量化](https://huggingface.co/docs/transformers/v4.56.2/quantization/bitsandbytes)、[PEFT 量化训练](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization)、[TRL 0.23.1 SFT](https://huggingface.co/docs/trl/v0.23.1/en/sft_trainer)、[Qwen3 模型说明](https://huggingface.co/Qwen/Qwen3-4B)。使用 `processing_class`、`SFTConfig.max_length` 及预分词标签，避免依赖自动 Chat Template loss mask 补丁。

本地只做源码检查时，不要安装 GPU requirements：

```bash
python -m compileall -q src scripts tests
# 若已有 pytest：
python -m pytest tests/test_core.py -q
# 若已有 PyYAML，可执行样例数据处理：
python -m scripts.build_dataset
```

所有命令均从仓库根目录运行。所有模型加载为惰性执行，`--help` 和模块导入不会下载权重。

## 数据下载与索引

```bash
python -m scripts.download_data
# 仅下载一个小文档：
python -m scripts.download_data --sources rfc5869
python -m scripts.build_index --config configs/rag.yaml
```

官方来源：

| 文档 | 来源 |
|---|---|
| ML-KEM | [FIPS 203](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf) |
| ML-DSA | [FIPS 204](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf) |
| SLH-DSA | [FIPS 205](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf) |
| TLS 1.3 | [RFC 8446](https://www.rfc-editor.org/rfc/rfc8446.txt) |
| DTLS 1.3 | [RFC 9147](https://www.rfc-editor.org/rfc/rfc9147.txt) |
| HKDF | [RFC 5869](https://www.rfc-editor.org/rfc/rfc5869.txt) |

`data/raw/manifest.json` 保存 URL、名称、下载时间、SHA-256 及许可说明。已有文件检查本地 Manifest 校验值；该校验用于检测本地变更，不代表上游发布者签名验证。下载有 30 秒网络超时、三次尝试及原子文件替换。遵循原文 NIST/IETF 使用条款；仓库不附带全文。

分块以 Embedding tokenizer 计数，按页处理，PDF 页码为从 1 开始的物理页码。生成时另用 LLM tokenizer 限制证据预算。`data/index/` 保存本地 Qdrant 与 BM25 语料；无需 Docker。单进程使用 Local Mode，运行另一进程前需关闭占用索引的程序。

## SFT 数据集

```bash
# 离线处理 12 条人工编写样例，按来源文档划分
python -m scripts.build_dataset
# 从真实索引生成无需 API 的抽取式证据候选
python -m scripts.build_dataset --chunks data/index/chunks.json
```

`sample_sft.jsonl` 包含后量子密码、ML-KEM、ML-DSA、SLH-DSA、TLS、AES-GCM、带证据回答及拒答。它只是格式示例，不足以正式训练。所有问答附官方来源，不伪造未构建的 Chunk ID。`sample_eval.jsonl` 的文档组不进入样例训练集；脚本也会从 SFT 候选中排除评测文档。训练集与验证集再次按文档组互斥，进行规范化问题精确去重，不声称语义去重。

Teacher 是显式可选路径，默认无外部调用。将 `.env.example` 中的三个变量设置到实际环境后，显式运行：

```bash
python -m scripts.build_dataset --chunks data/index/chunks.json --teacher
```

Teacher 可能产生费用；仅在自行同意使用后运行。生成候选标记 `review_status=pending`，必须人工核对证据支持、修正答案并改为 `reviewed` 才能进入训练。抽取式候选只复制来源文本，质量仍需人工检查。没有自动事实审查或大规模自动生成承诺。

## QLoRA 训练与推理

```mermaid
flowchart LR
  A[审核后 messages JSONL] --> B[文档隔离与格式检查]
  B --> C[非思考模板与标签掩码]
  C --> D[Qwen3 NF4 / 双重量化 / BF16]
  D --> E[检查模块并注入 LoRA]
  E --> F[TRL SFT / Validation]
  F --> G[Checkpoint 与 final Adapter]
```

```bash
python -m scripts.train_qlora --config configs/qlora.yaml
python -m scripts.train_qlora --resume outputs/qlora/checkpoint-10
```

`checkpoint-10` 需替换为实际保存的目录。默认 r=16、alpha=32、学习率 2e-4、2 epochs、长度 2048、batch=1、累积=8，是初始实验参数，未验证最优。设置 `quantization.load_in_4bit: false` 可运行 BF16 LoRA 对照。训练前检查 GPU、目标模块、来源隔离和标签；超长样本直接报错，避免截掉答案。输出 `final/`、`trainer_state.json`、真实 `metrics.json`，包括训练/验证 loss、参数统计、耗时和峰值显存。量化权重下参数计数采用 PyTorch 存储参数口径，不等同于原始稠密参数规模。

```bash
python -m scripts.inference --mode base --query "What is ML-KEM?"
python -m scripts.inference --mode rag --query "What is ML-KEM?"
python -m scripts.inference --mode qlora --query "What is ML-KEM?" --adapter outputs/qlora/final
python -m scripts.inference --mode rag_qlora --query "Explain the security assumptions of ML-KEM." --adapter outputs/qlora/final
```

在 `configs/rag.yaml` 修改基础模型、Embedding、Reranker、本地模型路径、4-bit/BF16、device_map 和生成参数；训练模型名在 `configs/qlora.yaml` 配置，推理必须保持相同基础模型。缺 GPU、Adapter 或索引时明确报错。首次实际运行会下载对应模型，CPU 测试不会触发。

RAG 输出 JSON 含 `answer`、`citations`、`refused`、`retrieved_ids`。非法引用和格式错误采用保守拒答，不把失败输出作为成功结构化响应。Prompt 将文档作为不可信证据；ID 白名单能防止伪造来源，不能保证事实完全正确或完全防御 Prompt Injection。

## 对照实验

```bash
python -m scripts.evaluate --adapter outputs/qlora/final
# 自行在评测 JSONL 标注此索引对应的 relevant_chunk_ids 后：
python -m scripts.evaluate --retrieval --data data/labeled_eval.jsonl
```

生成四组：Base、Base+RAG、QLoRA、QLoRA+RAG。使用同一测试文件、基础模型、解码配置和固定 seed=42。两个 RAG 组共享检索配置；默认 greedy 解码。每组顺序加载释放模型，结果输出 `outputs/evaluation/results.json` 和 `results.csv`，包含逐题指标、耗时、配置、数据哈希、Git commit 和软件版本。延迟包含对应问答路径，不包含模型加载；首次检索可能含预热开销，因此不能将小样本延迟视作正式性能结论。

检索对比 BM25、Dense、Hybrid、Hybrid+Reranker，计算 Recall@1/5/10、MRR@10、二值相关性 nDCG@10。样例未伪造相关性标签；未标注时明确拒绝检索评测。默认重排只保留 5 个候选，若比较 @10 可将 `rerank_top_k` 改为 10。

生成指标为规范化 Exact Match、Token F1、Citation Validity、Structured Output Validity 和延迟。EM/F1 仅表示词面匹配，不是事实正确率或忠实度；长答案对比需要人工审核。无引用时 Citation Validity 为 `null`，无 RAG 的结构校验为 `null`。引用合法性只验证是否来自检索集合，不验证该证据是否蕴含答案。

独立评测示例仅 3 题，不能支持统计结论。若添加新评测文档，必须先从 SFT 排除它们，不能依据测试结果调阈值；RAG 知识库可包含评测文档。RFC 5280 示例未列入默认六篇下载源，完整评测时应另行合法导入它，或用自己的已索引独立测试集替换示例。

| 功能 | 状态 |
|---|---|
| 源码语法、CPU 核心测试、CLI 参数、样例划分 | 已本地验证，见交付说明 |
| 官方文档下载实现 | 源码完成，未实际下载 |
| BGE / Qdrant / Reranker 端到端 | Pending GPU Validation |
| 实际 Qwen tokenizer 标签掩码 | Pending GPU Validation；当前测试用轻量替身 |
| QLoRA 训练 / Adapter 推理 | Not Run |
| 四组模型实验 / 正式 Benchmark | Pending GPU Validation |

## 已知限制与 GitHub 使用

当前没有 GPU 集成运行或完整依赖安装验证；迁移 GPU 机器后先运行 `pip check` 和最小数据训练，再扩大数据量。没有 UI、API、Docker、Agent 编排或外部服务。阈值需要开发集校准；分块是固定 Token 窗口，不保证标题、表格和公式完整。不要将此源码版本描述为已获得微调收益的模型产品。

`.gitignore` 排除权重、Adapter、原始/生成数据、索引、日志和虚拟环境，保留两份样例。上传前从根目录执行：

```bash
git init
git add README.md requirements.txt .gitignore .env.example configs src scripts tests data/sample_sft.jsonl data/sample_eval.jsonl
git diff --cached --stat
git commit -m "Add minimal RAG and QLoRA source project"
# 在 GitHub 创建空仓库后设置自己的远程地址，再 push。
```

不要把 GPU 机器上的输出目录强制加入 Git。模型与数据使用许可分别遵循原始发布者；项目未自动创建或推送远程仓库。
