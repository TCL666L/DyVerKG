# DyVerKG

**Dynamic Schema and Dual-Verification Knowledge Graph Generation**

DyVerKG 是一种基于大语言模型的动态知识图谱生成框架。该方法通过动态 Schema 构建、关系扩展、三元组生成、双阶段事实验证和 Schema 清洗等步骤，实现面向特定领域的知识图谱自动构建。

DyVerKG is a dynamic schema-driven and dual-verification-enhanced knowledge graph generation framework based on large language models. It supports domain type discovery, relation expansion, candidate triple generation, factual verification, schema consolidation, and CSV-based result management.

## 项目简介

DyVerKG 面向特定领域知识图谱构建场景，利用大语言模型从领域名称出发自动发现核心实体类型和关系类型，并基于种子三元组进行 DFS 式实体与关系扩展。为降低生成式模型带来的幻觉风险，框架引入双阶段事实验证流程，对候选三元组进行事实一致性判断，再将通过验证的数据写入 CSV 结果文件。

该框架适合用于研究型知识图谱构建实验，包括动态 Schema 生成、Schema 对齐与去重、关系规范化、候选事实验证以及生成结果的结构化管理。

## 核心特性

- 动态领域类型发现：根据目标领域自动生成核心实体类型集合。
- 动态关系生成：面向领域生成类型约束明确的关系 Schema。
- DFS 实体与关系扩展：从种子实体出发迭代扩展候选知识。
- 双阶段事实验证：通过检索式回答与判别式验证增强候选三元组可靠性。
- Schema 对齐与去重：合并同义、反向或重复关系，提升图谱结构一致性。
- CSV 动态结果管理：按关系类型持续写入、合并和维护生成结果。

## 方法流程

```text
Step 1: Domain type discovery
Step 2: Dynamic relation generation
Step 3: Seed triple generation
Step 4: DFS-based graph expansion
Step 5: Dual-stage factual verification
Step 6: Schema cleaning and consolidation
Step 7: CSV result export
```

## 项目结构

```text
DyVerKG/
├── main.py
├── kg_construction/
│   ├── data_generation/          # 动态生成、验证、CSV 写入与 Schema 清洗
│   ├── schema_generation/        # baseline Schema 生成模块
│   ├── cove/                     # Chain-of-Verification 相关组件
│   └── utils/                    # LLM 调用与格式约束工具
├── prompts/                      # Prompt 模板
├── schema/                       # 示例 Schema 文件
├── test_output/                  # 示例/运行输出数据
├── wikidata/                     # Wikidata 抽取与评估工具
├── simple_wikidata_db/           # Wikidata dump 预处理辅助代码
├── requirements.txt
├── .env.example
└── LICENSE.txt
```

## 安装

```bash
conda create --name dyverkg python=3.11
conda activate dyverkg
pip install -r requirements.txt
```

## 配置

运行前请创建本地 `.env` 文件，或在系统环境变量中设置模型服务配置。不要把真实 API Key 写入代码、README 或提交到仓库。

可以参考 `.env.example`：

```env
SILICONFLOW_API_KEYS=your_api_key_1,your_api_key_2
SILICONFLOW_BASE_URL=your_openai_compatible_base_url
DEFAULT_GENERATION_MODEL=deepseek-ai/DeepSeek-V3
DEFAULT_JUDGE_MODEL=Qwen/Qwen2.5-72B-Instruct
SECONDARY_JUDGE_MODEL=Qwen/Qwen2.5-72B-Instruct
TARGET_DOMAIN=books
OUTPUT_DIR=test_output
```

其中 `SILICONFLOW_API_KEYS` 支持用英文逗号配置多个 key，用于轮询调用。

## 使用方法

运行主流程：

```bash
python main.py
```

默认领域为 `books`，默认输出目录为 `test_output/`。可以通过 `.env` 或环境变量修改：

```bash
TARGET_DOMAIN=books
OUTPUT_DIR=test_output
```

## 输出说明

生成结果按关系类型保存为 CSV 文件。每个 CSV 通常包含实体、关系、验证状态、元数据等字段，便于后续检查、合并、评估或导入图数据库。

`test_output/` 中保留了已有运行结果，作为结果结构示例。上传公开仓库前，如需保留这些结果，应确认其中不包含真实 API Key、私有 URL、账号、个人路径或其他敏感信息。

## 来源说明

本项目基于开源的大语言模型知识图谱生成 baseline 进行扩展开发，并保留原始开源协议。DyVerKG 在原有流程基础上增加了动态 Schema 构建、关系扩展、双阶段事实验证、Schema 清洗以及 CSV 数据管理优化等功能。

The baseline is associated with LLM-based domain-specific knowledge graph generation. DyVerKG extends the baseline into a dynamic schema-driven workflow with dual-stage verification and improved CSV-based data management.

## License

本仓库保留原始开源协议。详见 `LICENSE.txt`。
