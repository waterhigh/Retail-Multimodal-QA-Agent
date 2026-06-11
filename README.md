# Retail Multimodal QA Agent

面向零售电商场景的多模态商品问答 Agent 原型。项目目标不是训练一个新的大模型，而是构建一个可落地、可评估、可扩展的 AI 应用闭环：从商品数据构建、RAG 检索、Agent 工具调用，到测试集设计、badcase 分析和上线前评估。

当前阶段：MVP 代码已实现，包含商品数据、SQLite 建库、检索、Agent 工具调用、Qwen/模板回答、批量评估和 badcase 输出。

已实现的默认运行方式是轻量本地模式：没有 CLIP/SigLIP/Qwen 环境时，系统使用 hash embedding 和模板回答保证链路可跑；安装可选依赖和配置环境变量后，可以切换到 CLIP/SigLIP 类 embedding 和 Qwen 回答。

## 1. 项目背景

零售和会员制电商场景中，用户的问题通常不是简单关键词搜索，而是带有复杂约束的自然语言需求，例如：

- "有没有适合健身人群的高蛋白早餐？"
- "这两款空气炸锅哪个更适合三口之家？"
- "我上传一张商品图片，能不能帮我找类似商品？"
- "有没有适合儿童、低糖、价格不超过 50 元的零食？"
- "这件商品是否适合过敏体质用户？"

传统搜索系统通常依赖关键词匹配和类目筛选，难以理解用户的真实意图。直接使用大模型回答又容易出现幻觉，例如编造商品价格、库存、促销信息或商品成分。因此，本项目采用 RAG + Agent 工具调用的方式，让大模型或问答模块基于真实商品数据回答，并通过评估集和 badcase 分析验证效果。

该项目对齐 Walmart China / Sam's Club China 相关 AI 实习岗位中的以下方向：

- AI 项目落地
- Agent 应用评估
- 数据准备与测试集构建
- badcase 分析
- Prompt 测试
- 业务问题拆解
- 搜索推荐、商品、会员运营等零售场景
- 上线前效果验证和项目文档沉淀

## 2. 要解决的问题

本项目主要解决四类问题。

### 2.1 商品问答中的事实准确性问题

商品价格、库存、会员权益、规格参数、适用人群、成分和过敏原都属于强事实信息。大模型不能凭空生成，需要从结构化商品库或检索结果中获取证据。

解决方法：

- 用 SQLite 构建商品结构化数据库
- 用 RAG 从商品标题、描述、标签、评论摘要中召回相关商品
- 回答时强制引用商品字段或检索证据
- 对无法确认的信息返回澄清或不确定说明

### 2.2 复杂用户需求的拆解问题

用户经常同时提出多个约束，例如价格、场景、人群、品牌、库存、口味、营养、相似款等。单次搜索不一定能完成任务。

解决方法：

- 设计轻量级 Agent Planner
- 根据用户意图选择工具
- 将复杂问题拆成检索、过滤、比较、回答等步骤
- 支持多轮澄清，例如预算、使用场景、偏好缺失时主动追问

### 2.3 多模态商品理解问题

电商业务天然包含图片、标题、属性、评论等多种信息。用户可能通过文字提问，也可能上传商品图片寻找相似商品。

解决方法：

- MVP 阶段优先使用 CLIP / SigLIP 等图文 embedding 进行图文相似检索
- 在无模型或无 GPU 环境下，保留图片 caption / 图片标签检索作为兜底方案
- 将图像检索结果与商品文本 RAG 结果融合排序
- 最终回答时仍基于商品结构化字段生成，降低幻觉

### 2.4 AI 应用效果评估问题

企业级 AI 项目不能只看 demo 是否能跑，还需要评估回答质量、工具调用是否正确、检索是否命中、badcase 是否可复盘。

解决方法：

- 构建标准测试集
- 记录期望工具调用、期望商品、标准答案要点
- 输出自动评估结果和 badcase 表
- 按错误类型归因并提出优化建议

## 3. 项目目标

### 3.1 MVP 目标

在最小可运行版本中实现：

- 构建模拟商品数据库
- 支持自然语言商品问答
- 支持商品检索、过滤、比较
- 支持基础图像相似商品搜索接口
- 支持 Agent 动态工具选择
- 支持测试集批量评估
- 输出 badcase 分析结果

### 3.2 非目标

以下内容不作为 MVP 的核心实现，避免项目范围过大：

- 不训练自研多模态大模型
- 不做完整 SFT / GRPO 训练闭环
- 不接入真实 Walmart 或 Sam's Club 内部数据
- 不承诺实时库存、实时价格或真实促销信息
- 不做复杂前端系统

这些内容会作为后续扩展方向设计，面试中可以作为项目迭代计划说明。

## 4. 技术栈

| 模块 | 技术选择 | 用途 | 选择原因 |
| --- | --- | --- | --- |
| 开发语言 | Python | 主体开发 | 快速实现数据处理、检索、评估和 Agent 流程 |
| 商品数据库 | SQLite | 存储商品、类目、库存、价格、标签 | 轻量、无需服务端、适合 demo 和面试展示 |
| 数据处理 | Pandas | 构建商品表、测试集、评估结果 | 对齐数据分析和业务分析要求 |
| 多模态检索 | CLIP / SigLIP embedding | 文本搜商品、图片搜商品、图文相似召回 | 能体现多模态能力，适合电商商品图文场景 |
| 文本检索兜底 | scikit-learn TF-IDF baseline | 无模型环境下的本地商品召回 | 无需外部 API，稳定可复现，便于解释和调试 |
| 向量索引扩展 | FAISS / NumPy cosine similarity | embedding 相似度检索 | 小数据量可用 NumPy，后续数据增大可替换 FAISS |
| Agent 编排 | 自定义轻量 Tool Planner | 工具选择与多步任务执行 | 比重型框架更透明，便于面试解释和做 badcase 分析 |
| 问答生成 | 轻量 Qwen Instruct + Template Fallback | 基于证据生成答案 | Qwen 适合中文场景，本地或 API 部署都容易包装 |
| 框架扩展 | LangChain / AutoGen 可选 | 工程化 Agent 或多 Agent 协作 | MVP 不作为核心依赖，避免为小项目引入过重抽象 |
| 评估 | CSV + Pandas metrics | 测试集评估、badcase 归因 | 对齐 JD 中模型评估、测试验证和结果分析 |
| 可视化扩展 | Streamlit | Demo 页面 | 快速展示问答、检索结果和评估结果 |

## 5. 总体架构

```mermaid
flowchart TD
    A[User Query / Image] --> B[Input Parser]
    B --> C[Intent Analyzer]
    C --> D[Agent Planner]
    D --> E[Tool Registry]

    E --> F[Product SQL Tool]
    E --> G[Text RAG Retriever]
    E --> H[Image Search Tool]
    E --> I[Product Compare Tool]
    E --> J[Clarification Tool]

    F --> K[Evidence Builder]
    G --> K
    H --> K
    I --> K
    J --> K

    K --> L[Qwen / Template Answer Generator]
    L --> M[Final Answer with Evidence]

    M --> N[Evaluation Logger]
    N --> O[Metrics and Badcase Report]
```

## 6. 为什么使用这个架构

### 6.1 用 RAG 而不是直接让大模型回答

零售电商中的商品信息强依赖数据库。直接让大模型回答容易编造价格、库存、配料和规格。RAG 可以让回答基于商品库和检索证据，提升事实一致性。

### 6.2 用 Agent 工具调用而不是单轮检索

用户问题可能需要多个步骤，例如先找商品，再按预算过滤，再比较参数，最后生成推荐理由。Agent Planner 可以根据意图动态选择工具，适合商品导购、商品比较、多轮澄清等场景。

### 6.3 用结构化数据库和文本检索结合

结构化数据库适合处理价格、库存、类目、品牌等精确字段；文本 RAG 适合处理描述、评论摘要、使用场景等非结构化信息。两者结合比单一检索方式更适合电商业务。

### 6.4 用评估闭环支撑项目落地

AI 应用上线前需要验证效果，不只是看单个 demo。测试集、指标、badcase 和优化建议可以帮助团队判断是否可上线、哪里需要改、后续如何迭代。

## 7. 核心模块设计

### 7.1 商品数据库构建

计划构建以下核心表：

#### products

| 字段 | 说明 |
| --- | --- |
| sku_id | 商品唯一 ID |
| title | 商品标题 |
| category | 商品类目 |
| brand | 品牌 |
| price | 普通价格 |
| member_price | 会员价格 |
| inventory | 库存状态 |
| description | 商品描述 |
| attributes | 商品属性 JSON |
| tags | 检索标签 |
| image_path | 商品图片路径或 URL |
| review_summary | 评论摘要 |

#### eval_cases

| 字段 | 说明 |
| --- | --- |
| case_id | 测试样例 ID |
| query | 用户问题 |
| query_type | 问题类型 |
| expected_tool | 期望工具 |
| expected_sku | 期望命中商品 |
| answer_points | 标准答案要点 |
| risk_type | 潜在风险类型 |

#### eval_results

| 字段 | 说明 |
| --- | --- |
| case_id | 测试样例 ID |
| actual_tool | 实际调用工具 |
| retrieved_skus | 实际召回商品 |
| final_answer | 最终回答 |
| hit_expected_sku | 是否命中目标商品 |
| tool_correct | 工具调用是否正确 |
| factuality_score | 事实一致性评分 |
| badcase_reason | badcase 原因 |

### 7.2 多模态 RAG 检索模块

RAG 模块负责从商品文本和商品图片中召回相关商品。MVP 阶段优先使用 CLIP / SigLIP 这类图文 embedding 模型，将商品图片、商品标题、商品描述和用户输入映射到同一个向量空间。这样既可以支持文本搜商品，也可以支持图片找相似商品。

如果本地环境安装多模态模型成本过高，系统保留 TF-IDF 和 image_caption 检索作为兜底，保证 demo 在无 GPU、无外部 API 的情况下仍可运行。

检索字段包括：

- 商品标题
- 商品描述
- 商品标签
- 属性字段
- 评论摘要
- 图片 caption
- 图片标签

检索输入包括：

- 文本 query：例如“适合健身人群的高蛋白早餐”
- 图片 query：例如上传一张保温杯图片
- 图文混合 query：例如“找类似这张图，但价格 100 元以内”

召回结果包括：

- sku_id
- 商品标题
- 类目
- 价格
- 会员价格
- 命中分数
- 关键证据字段
- 检索来源：text / image / hybrid

### 7.3 图像搜索模块

图像搜索模块是本项目体现多模态能力的重点模块。它不直接让视觉模型生成最终答案，而是先用图像 embedding 找到相似商品，再结合结构化商品字段和文本 RAG 生成可解释回答。

实现路径分两级：

1. 基础版：通过图片标签或人工生成的 image_caption 进行文本检索
2. 标准版：使用 CLIP / SigLIP 提取商品图和用户图的 embedding，计算相似度
3. 增强版：融合图片相似度、文本相似度、类目一致性和价格约束进行重排

这样既能在短时间内完成可演示原型，也能清楚说明后续如何扩展成更完整的多模态商品搜索系统。

### 7.4 Agent Planner

Agent Planner 根据用户输入判断任务类型，并选择工具链。

示例规则：

| 用户意图 | 工具链 |
| --- | --- |
| 找商品 | Text RAG Retriever -> Answer Generator |
| 商品比较 | Text RAG Retriever -> Product Compare Tool -> Answer Generator |
| 有明确价格/类目约束 | Product SQL Tool -> Text RAG Retriever -> Answer Generator |
| 上传图片找相似 | Image Search Tool -> Text RAG Retriever -> Answer Generator |
| 问题缺少关键信息 | Clarification Tool |
| 问库存/价格 | Product SQL Tool -> Answer Generator |

这里的动态规划不是经典算法课程中的 Dynamic Programming，而是面向 Agent 的动态任务规划：根据用户意图、可用工具和中间结果，选择下一步工具调用路径。

### 7.5 回答生成模块

回答生成遵循三个原则：

- 必须基于商品证据回答
- 重要字段需要展示来源，例如商品名、价格、会员价、库存
- 如果数据中没有证据，不能编造，需要提示无法确认或需要补充信息

示例回答结构：

```text
根据当前商品库，推荐以下 2 款：

1. XXX 高蛋白燕麦
   - 会员价：xx 元
   - 推荐原因：蛋白含量较高，适合作为早餐
   - 注意事项：含乳制品，对乳糖不耐受用户需要谨慎

2. XXX 鸡胸肉组合
   - 会员价：xx 元
   - 推荐原因：低脂、高蛋白，适合健身人群

如果你的预算或口味偏好更明确，可以继续筛选。
```

MVP 的回答生成优先使用轻量 Qwen Instruct 模型。为了保证项目可运行性，系统会设计统一的 LLM Adapter：

- 有本地 Qwen 或 API 时：调用 Qwen 生成自然语言回答
- 没有模型环境时：使用基于模板的证据回答
- 无论使用哪种生成方式，都必须基于 Evidence Builder 提供的商品证据

### 7.6 LangChain 和 AutoGen 的取舍

本项目会借鉴 LangChain / AutoGen 的设计思想，但 MVP 不把它们作为核心依赖。

原因如下：

- 这个岗位更看重 AI 项目落地、评估、badcase 和业务分析，不是单纯展示框架使用。
- 当前项目的核心链路较清晰：检索、过滤、比较、回答、评估。自定义轻量 Planner 更容易解释每一步为什么调用某个工具。
- LangChain 会引入额外抽象，适合复杂链路工程化，但一晚内可能增加调试成本。
- AutoGen 更适合多智能体协作，例如 Planner Agent、Retriever Agent、Evaluator Agent 之间互相对话。本项目 MVP 暂时不需要真正的多 Agent 对话。
- 自定义实现更方便记录工具调用结果、检索结果和 badcase，便于和 JD 中的模型评估、上线验证、结果复盘对齐。

面试中可以这样说明：

> 我了解 LangChain 和 AutoGen。这个项目的 MVP 阶段没有直接使用它们作为核心依赖，因为我希望把检索、工具调用、证据构建和评估流程写得更透明，方便做 badcase 分析和指标统计。后续如果要工程化，可以把 Tool Planner 替换成 LangChain Tools / Runnable，把评估 Agent、检索 Agent 和回答 Agent 拆成 AutoGen 多 Agent 协作。

## 8. 支持的功能

MVP 计划实现以下功能：

### 8.1 商品自然语言搜索

用户可以用自然语言描述需求，系统返回相关商品。

示例：

```text
帮我找适合办公室吃的低糖零食
```

### 8.2 商品比较

用户可以比较两个或多个商品。

示例：

```text
比较 A 空气炸锅和 B 空气炸锅，哪个更适合三口之家？
```

### 8.3 条件过滤

支持价格、类目、品牌、库存、适用人群等条件。

示例：

```text
找 100 元以内、适合儿童的零食
```

### 8.4 图片找相似商品

用户上传图片或输入图片 ID，系统返回相似商品。

示例：

```text
根据这张图片找类似的保温杯
```

### 8.5 多轮澄清

当用户问题缺少必要条件时，系统主动追问。

示例：

```text
用户：帮我推荐一款咖啡机
系统：你更关注预算、容量、品牌，还是是否支持胶囊？
```

### 8.6 批量评估

系统可以读取测试集，批量运行问答流程，并输出评估结果。

## 9. 评估指标

本项目将从检索、工具调用、回答质量和业务可用性四个层面评估。

### 9.1 检索指标

- Recall@K：目标商品是否出现在前 K 个结果中
- MRR：目标商品排名是否靠前
- Category Match：召回商品类目是否符合问题

### 9.2 Agent 工具调用指标

- Tool Accuracy：是否选择了正确工具
- Step Success Rate：多步骤任务是否按预期完成
- Clarification Rate：需要澄清时是否主动追问

### 9.3 回答质量指标

- Factuality：是否基于商品字段回答
- Evidence Coverage：是否覆盖关键证据
- Constraint Satisfaction：是否满足用户约束
- Hallucination Rate：是否编造商品信息

### 9.4 业务可用性指标

- 用户问题解决率
- 商品推荐可解释性
- 响应时间
- 人工复核 badcase 占比

## 10. Badcase 分类

计划将 badcase 分为以下类型：

| 类型 | 说明 | 优化方向 |
| --- | --- | --- |
| Retrieval Miss | 没有召回正确商品 | 优化 query rewrite、embedding、标签 |
| Wrong Tool | Agent 选错工具 | 优化意图识别和工具描述 |
| Constraint Violation | 没满足价格、库存、人群等约束 | 加强结构化过滤 |
| Hallucination | 编造商品信息 | 强制证据引用和字段校验 |
| Ambiguous Query | 用户需求不明确 | 增加澄清问题 |
| Image Mismatch | 图片相似但商品属性不一致 | 融合图片和文本属性排序 |
| Freshness Risk | 价格、库存、促销信息过期 | 接入实时数据或加时间戳 |

## 11. 项目目录规划

```text
retail_multimodal_qa_agent/
├── README.md
├── data/
│   ├── products.csv
│   ├── eval_cases.csv
│   └── sample_images/
├── db/
│   └── retail_qa.sqlite
├── src/
│   ├── build_database.py
│   ├── retriever.py
│   ├── image_search.py
│   ├── tools.py
│   ├── planner.py
│   ├── answer_generator.py
│   ├── evaluate.py
│   └── app.py
├── outputs/
│   ├── eval_results.csv
│   └── badcase_report.csv
└── requirements.txt
```

## 12. 面试讲述版本

可以用下面这段话介绍项目：

> 我做了一个面向零售电商场景的商品问答 Agent 原型。这个项目不是简单调用大模型，而是从业务问题出发，构建商品结构化数据和问答测试集，通过 RAG 检索召回相关商品，再由 Agent 根据用户意图选择商品搜索、条件过滤、商品比较和图片相似搜索等工具。为了让项目更接近真实 AI 落地流程，我还设计了评估指标和 badcase 分类，包括检索命中率、工具调用准确率、回答事实一致性和约束满足率。这个项目可以扩展到会员导购、商品搜索优化、AI 客服和内部运营效率提升等场景。

## 13. 和岗位 JD 的对应关系

| JD 要求 | 项目对应能力 |
| --- | --- |
| 业务需求理解 | 将零售商品导购拆成搜索、比较、过滤、问答、评估 |
| 数据准备 | 构建商品库、测试集、评估结果表 |
| 实验设计 | 设计不同 query type 和 expected output |
| 效果评估 | 计算检索、工具调用、回答质量指标 |
| badcase 分析 | 对错误进行分类、归因、提出优化建议 |
| 上线支持 | 设计上线前测试集、日志、监控和人工复核流程 |
| Prompt 测试 | 约束回答必须引用证据，不能编造事实 |
| Agent / RAG | 实现工具调用和检索增强问答 |
| 数据分析 | 用 Pandas 汇总指标、趋势和错误分布 |
| 项目文档沉淀 | README、评估报告、badcase 模板 |

## 14. 后续优化方向

### 14.1 更强的语义检索

- 在 CLIP / SigLIP 召回基础上加入更适合中文商品文本的 embedding 模型
- 引入 query rewrite，提升复杂自然语言需求的召回质量
- 加入 hybrid search：BM25 / TF-IDF + dense retrieval
- 使用 cross-encoder reranker 重排结果

### 14.2 更真实的多模态检索

- 使用 CLIP / SigLIP 提取商品图像 embedding
- 支持图片到图片、文本到图片、图片到文本检索
- 融合图片相似度、商品类目和属性约束进行排序

### 14.3 更完整的 Agent 训练和优化

- 收集多轮工具调用轨迹
- 构建 SFT 数据，让模型学习工具选择
- 设计奖励函数，包含工具正确性、任务完成率、事实一致性、用户约束满足率
- 使用 GRPO 等方法优化工具调用策略

### 14.4 企业级上线支持

- 接入真实商品、库存、价格和促销接口
- 增加灰度发布和 A/B 测试
- 建立线上 badcase 采样机制
- 监控响应时间、用户满意度、转化率、人工介入率

## 15. 风险和边界

- 当前项目使用模拟商品数据，不代表真实 Walmart 或 Sam's Club 内部数据。
- MVP 阶段重点验证 AI 应用链路和评估方法，不声称完成大模型训练。
- 图片搜索初版可以先通过图片标签或 caption 实现，真正图像 embedding 检索作为增强模块。
- 对价格、库存和促销等强时效字段，需要接入实时业务系统后才能用于生产。

## 16. 预期产出

完成 MVP 后，项目应包含：

- 一个可查询的商品数据库
- 一个可运行的商品问答 Agent
- 一个基础图像搜索接口
- 一个测试集文件
- 一个评估脚本
- 一个 badcase 分析报告
- 一份可用于面试讲解的项目 README

当前 MVP 已包含以上内容。

## 17. 快速运行

### 17.1 安装基础依赖

```bash
pip install -r requirements.txt
```

基础模式不强制安装大模型、多模态模型或 GPU 依赖。

### 17.2 构建数据库

```bash
python -m src.build_database
```

输出：

```text
Built database: db/retail_qa.sqlite
Products: 30
Eval cases: 20
```

### 17.3 单条问答 Demo

```bash
python -m src.app --query "帮我找适合健身人群的高蛋白早餐" --no-qwen
```

商品比较：

```bash
python -m src.app --query "比较 5L 和 8L 空气炸锅哪个适合三口之家" --no-qwen
```

带约束过滤：

```bash
python -m src.app --query "找 150 元以内的黑色保温杯" --no-qwen
```

图片相似搜索，当前可用图片描述模拟：

```bash
python -m src.app --query "图片里像一个大容量银色保温壶，帮我找相似的" --no-qwen
```

### 17.4 批量评估

```bash
python -m src.evaluate
```

输出文件：

- `outputs/eval_results.csv`
- `outputs/badcase_report.csv`

当前测试集包含 20 条样例，用于评估检索命中率、工具调用准确率和 badcase。

### 17.5 可选：启用 CLIP / SigLIP 类 embedding

默认模式使用本地 hash embedding，保证无模型环境也能运行。若要启用 CLIP 类图文 embedding，可安装可选依赖并设置环境变量：

```bash
pip install sentence-transformers pillow torch
set EMBEDDING_BACKEND=clip
python -m src.app --query "根据黑色保温杯图片找类似商品" --no-qwen
```

代码中的 embedding adapter 使用 `sentence-transformers/clip-ViT-B-32-multilingual-v1` 作为默认模型名，可通过 `CLIP_MODEL_NAME` 修改。

### 17.6 可选：启用 Qwen 回答

默认模式使用模板回答，保证回答严格引用商品证据。若本地或 API 环境已配置 Qwen，可启用 Qwen Adapter。

使用本地 Ollama 形式：

```bash
set QWEN_OLLAMA_MODEL=你的本地Qwen模型名
python -m src.app --query "推荐适合办公室吃的低糖零食"
```

使用 OpenAI-compatible API 形式：

```bash
set QWEN_BASE_URL=https://your-qwen-compatible-endpoint/v1
set QWEN_API_KEY=your_api_key
set QWEN_MODEL=your_qwen_model
python -m src.app --query "推荐适合办公室吃的低糖零食"
```

无论使用 Qwen 还是模板回答，回答生成都只允许基于 Evidence Builder 提供的商品证据。
