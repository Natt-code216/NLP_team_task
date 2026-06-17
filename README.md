# 海派文化舆情分析系统

## 项目简介

利用 NLP 技术深度挖掘 **B 站和知乎** 上关于"上海海派文化"的公众舆论，最终呈现为一个多页面的 **Streamlit** 网页看板。

### 九个核心问题

1. 网民在聊上海的哪些话题？（话题发现与聚类）
2. 每个话题的讨论热度如何随时间变化？（热度趋势分析）
3. 网民的情绪是正面还是负面？情绪如何随时间演变？（情感演化分析）
4. B 站和知乎的用户对同一话题态度有什么不同？（立场对比分析）
5. 「排外与歧视」话题下，网民具体不满的是哪些方面？（属性级情感分析 ABSA）
6. 排外与歧视的关系网络如何？（知识图谱构建）
7. 如何用自然语言搜索评论？（语义搜索）
8. 舆论热度突变的驱动因素是什么？（归因分析）
9. 能否基于数据自动回答用户问题？（RAG 智能问答）

---

## 技术栈

| 环节 | 技术 |
|---|---|
| 前端展示 | Streamlit (Python Web 框架) |
| 语义向量化 | Sentence-BERT (`paraphrase-multilingual-MiniLM-L12-v2`) 及微调版本 |
| 中文分词 | jieba / spaCy (依存句法) |
| 话题聚类 | KMeans + UMAP 降维 |
| 情感标注 | QLoRA 微调 BERT 四分类 (emotion_label_id: 1正面/2负面/3中性/4讽刺) |
| 知识图谱 | jieba 词性标注 + spaCy 依存句法 + Bootstrapping + pyvis 交互式可视化 |
| 关键词提取 | TF-IDF |
| 归因分析 | 时间序列突变检测 + 语义相似度 (微调 Sentence-BERT) |
| RAG 问答 | DeepSeek API + 语义检索 |

---

## 数据说明

所有数据统一存放在 `data/` 目录下，共 **12 个 CSV + 22 张 PNG 图表**。

### 核心底表

| 文件 | 说明 | 行数 |
|---|---|---|
| `merged_data_final.csv` | **核心底表**，所有分析的数据源 | 13,130条 |
| `topic_summary.csv` | 各话题统计概览（含各平台/年份/情感分布） | 8行 |
| `ip_emotion_summary.csv` | 按 IP 省份的情感分布统计 | - |

### merged_data_final.csv 关键字段

| 字段 | 含义 | 示例值 |
|---|---|---|
| `clean_content` | 评论原文 | "上海还是太超前了，800万买两房改善" |
| `like_count` | 点赞数 | 62 |
| `comment_date` | 评论日期 | 2026-06-02 |
| `platform` | 平台 | bilibili / zhihu |
| `unified_name` | 所属话题 | 房价焦虑 / 排外与歧视 / ... |
| `emotion_label_id` | 情感标签 | 1=正面 2=负面 3=中性 4=讽刺 |
| `ip_location` | IP属地 | 浙江 / 上海 / ... |
| `is_exclusion` | 是否排外相关评论 | True / False |
| `stance` | 立场 | Agree / Criticize / Neutral |

### 分析结果数据（给 app.py 画图用）

| 文件 | 内容 |
|---|---|
| `emotion_temporal_weighted.csv` | 各话题 × 各季度 的情感分数 |
| `emotion_temporal_weighted_zh.csv` | 同上，中文列名版 |
| `quarterly_heat_weighted.csv` | 各话题 × 各季度 的热度值（点赞加权） |
| `stance_weighted_by_likes.csv` | B站 vs 知乎 各话题立场对比 |
| `emotion_change_summary.csv` | 情绪突变关键节点 |
| `heat_change_points.csv` | 热度突变点详情 |
| `词频统计_宽表.csv` | 各话题 Top 关键词及词频 |
| `词频统计_长表.csv` | 同上，长格式 |
| `comment_coords_center.csv` | UMAP 聚类二维坐标 |

### 图表图片（22 张）

- 热度趋势图 × 2（总览 + 子图）
- 情感趋势图 × 2（总览 + 突变话题）
- 立场对比图 × 1
- ABSA 分析图 × 1
- 词云图 × 10（合并 + 网格 + 8话题独立）
- 聚类散点图 × 2（按话题 + 按平台）
- 数据概览图 × 2（情感构成 + IP分布）
- 关键词对比图 × 1

---

## 8 个核心话题

| # | 话题 | 评论数 |
|---|---|---|
| 1 | 排外与歧视 | ~3,743 |
| 2 | 房价焦虑 | ~2,748 |
| 3 | 城市形象与发展 | ~2,106 |
| 4 | 美食文化 | ~1,511 |
| 5 | 社会经济与阶级印象 | ~1,131 |
| 6 | 老上海文化 | ~839 |
| 7 | 沪语保护 | ~836 |
| 8 | 地域差异 | ~216 |

数据来自 B 站 (6,514条) 和知乎 (6,616条)，时间跨度 2023-2026。

---

## 数据处理管道（不在本目录中，仅作说明）

以下脚本已运行完毕，产物即为 `data/` 下的文件。如需复现全流程：

```
原始数据（爬虫产物，不在仓库中）
  ↓
bilibili_clustering.py   → B站评论聚类（KMeans, k=7~8）
zhihu_clustering.py      → 知乎评论聚类（KMeans, k=7）
zhihu_topic7_split.py    → 知乎话题7语义拆分（排外/沪语/泛上海）
  ↓
topic_matching_auto.py   → 语义自动匹配两平台话题
final_merge.py           → 手动映射为8个统一话题 → merged_data_final.csv
  ↓
tdt_analysis.py          → 热度趋势 + 情感演化 + 立场检测
absa_analysis.py         → 排外与歧视的细粒度 ABSA 分析
  ↓
make_kg.py               → 知识图谱 HTML
  ↓
app.py                   → Streamlit 展示系统（本目录）
```

---

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动网页
streamlit run app.py

# 3. 浏览器打开 http://localhost:8501
```

### 依赖清单

```
streamlit>=1.30
pandas
jieba
pyvis
sentence-transformers
```

首次运行时，`sentence-transformers` 会自动下载模型（约 500MB），需要网络连接。

---

## Streamlit 页面导航

| 页面 | 展示内容 |
|---|---|
| 🏠 项目总览 | 关键指标、话题分布、情感构成、IP分布 |
| 📈 热度与趋势 | 季度热度曲线、突变点标注 |
| 💭 情感演化 | 情感时间曲线、突变话题 |
| ⚖️ 立场对比 | B站 vs 知乎态度差异 |
| 🔬 ABSA分析 | 排外话题的就业歧视/消费压力/优越感子维度 |
| ☁️ 词云 | 各话题关键词可视化 |
| 🗺️ 聚类可视化 | UMAP散点图、聚类效果展示 |
| 🕸️ 知识图谱 | 可拖拽的冲突关系网络 |
| 🎯 精细图谱 | 排外与歧视三属性分支的细粒度知识图谱 |
| 🔎 语义搜索 | 大白话搜索 + 关键词加权 |
| 📰 归因分析 | 热度突变点 × 新闻库语义关联度，量化舆论驱动因素 |
| 🔧 RAG 智能问答 | 语义检索召回评论 + DeepSeek 生成带数据依据的回答 |

---

## 文件结构

```
team_task/
├── app.py                   # Streamlit 主程序（运行时入口，chdir 到本目录读取 data/）
├── make_kg.py               # 知识图谱生成脚本 → knowledge_graph.html
├── knowledge_graph.html     # 知识图谱交互页面
├── requirements.txt         # Python 依赖
├── README.md                # 本文件
├── data/                    # 所有数据（扁平结构，app.py 直接读取，勿拆分）
│   ├── merged_data_final.csv          # 核心底表 13,130 条
│   ├── emotion_temporal_weighted.csv  # 及 _zh 中文列名版
│   ├── quarterly_heat_weighted.csv
│   ├── stance_weighted_by_likes.csv
│   ├── emotion_change_summary.csv
│   ├── topic_summary.csv
│   ├── ip_emotion_summary.csv
│   ├── heat_change_points.csv
│   ├── kg_edges_final_corrected.csv   # 知识图谱三元组
│   ├── 词频统计_宽表.csv / 长表.csv
│   ├── comment_coords_center.csv      # UMAP 二维坐标
│   └── *.png (22 张图表)
├── lib/                     # knowledge_graph.html 的前端依赖（vis-network / tom-select）
├── scripts/                 # 开发与分析脚本（app 运行时不依赖；重跑请在项目根目录执行）
│   ├── build_report.py      # 生成完整报告 docx
│   ├── gen_figures.py       # 生成报告配图
│   ├── bootstrapping.py     # 知识图谱 Bootstrapping 构建
│   ├── tune.py              # 微调 SBERT 关键词模型
│   └── generate_kg.py       # 空占位文件
├── 报告/                    # 交付报告
│   ├── 海派文化舆情分析系统_完整报告.docx
│   └── 海派文化舆情分析系统_完整报告.md
├── 笔记/                    # 过程笔记与草稿代码
│   ├── absa.txt / tdt.txt
│   ├── 话题聚类四步思路.txt
│   ├── 数据清洗和情感标注代码.txt
│   ├── 新增内容总览.txt
│   └── tuned_resuilt.txt
└── 参考资料/                # 作业要求、报告模板、报告配图、4.0 旧版报告
```

---

## 贡献者

- 数据爬取与清洗：-
- 话题聚类与语义分析：-
- ABSA 与情感演化：-
- 词云与可视化：-
- 前端 Streamlit 开发：-
