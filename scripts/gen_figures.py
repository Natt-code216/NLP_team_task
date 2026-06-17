# -*- coding: utf-8 -*-
"""为报告生成缺失的配图：技术路线图、基线知识图谱、精细知识图谱、归因四步流程图"""
import os, re, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import networkx as nx
import pandas as pd
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = r"E:\Claude_code\NLP\team_task"
OUT = os.path.join(BASE, "参考资料", "报告配图")
os.makedirs(OUT, exist_ok=True)


# =====================================================================
# 图1：系统总体技术路线图（思维导图式分层流程）
# =====================================================================
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#34495e", fs=11, tc="#1a1a1a", lw=1.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, zorder=3, wrap=True)

    def arrow(x1, y1, x2, y2, color="#7f8c8d", lw=1.6):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=16, color=color, lw=lw, zorder=1))

    ax.text(50, 96, "海派文化舆情分析系统 · 总体技术路线", ha="center", va="center",
            fontsize=18, fontweight="bold", color="#2c3e50")

    # 第一层：数据层
    box(3, 84, 28, 7.5, "① 多源数据采集\nCDP 自适应框架 · B站 / 知乎双平台", "#D6EAF8", fs=11)
    box(36, 84, 28, 7.5, "② 数据清洗与规范化\n去噪 · 相关性过滤 · 字段对齐", "#D6EAF8", fs=11)
    box(69, 84, 28, 7.5, "③ 四分类情感标注\nQLoRA 微调 BERT + 规则引擎", "#D6EAF8", fs=11)
    arrow(31, 87.7, 36, 87.7); arrow(64, 87.7, 69, 87.7)

    # 第二层：语义建模层
    box(18, 70, 30, 7.5, "④ 话题发现与聚类\nSentence-BERT + KMeans + 轮廓系数", "#D5F5E3", fs=11)
    box(52, 70, 30, 7.5, "⑤ 跨平台话题对齐\n二分图最大权重匹配 → 8 统一话题", "#D5F5E3", fs=11)
    arrow(82, 84, 67, 77.5)             # 情感标注 → 聚类区
    arrow(48, 73.7, 52, 73.7)

    # 中枢：统一底表
    box(30, 57, 40, 7, "★ 核心统一底表  merged_data_final.csv（13,130 条）", "#FCF3CF",
        ec="#B7950B", fs=12.5, lw=1.8)
    arrow(33, 70, 42, 64); arrow(67, 70, 58, 64)

    # 第三层：八大分析模块（应用层）
    mods = [
        ("第3章 时序突变\nPELT 热度检测", "#FADBD8"),
        ("第4章 情感演化\n点赞加权得分", "#FADBD8"),
        ("第5章 立场对比\nJS 散度 · 平台割裂", "#FADBD8"),
        ("第6章 ABSA\n优越感/就业/消费", "#FADBD8"),
        ("第7章 知识图谱\nBootstrapping+依存", "#E8DAEF"),
        ("第8章 语义搜索\n向量+关键词加权", "#E8DAEF"),
        ("第9章 归因分析\n突变点→新闻匹配", "#E8DAEF"),
        ("第10章 RAG 问答\nDeepSeek + 检索", "#E8DAEF"),
    ]
    xs = [2 + i * 12.2 for i in range(8)]
    for (txt, c), x in zip(mods, xs):
        box(x, 40, 11.4, 11, txt, c, fs=9.2)
        arrow(50, 57, x + 5.7, 51)

    # 第四层：展示层
    box(25, 26, 50, 7, "⑥ Streamlit 多页面交互看板（12 个功能页 · UI 可视化）",
        "#D1F2EB", ec="#117A65", fs=12, lw=1.7)
    for x in xs:
        arrow(x + 5.7, 40, 50, 33)

    # 技术栈标注
    box(6, 12, 88, 9.5,
        "关键 NLP 技术：Sentence-BERT 语义向量化 · jieba/spaCy 分词与依存句法 · QLoRA 模型微调 · "
        "KMeans/层次聚类 · TF-IDF 关键词 · PELT 时序突变检测 · Bootstrapping 实体扩展 · "
        "知识图谱构建 · RAG 检索增强生成",
        "#FDEBD0", ec="#CA6F1E", fs=10.5, lw=1.5)
    arrow(50, 26, 50, 21.5)

    # 图例
    legend = [("数据处理", "#D6EAF8"), ("语义建模", "#D5F5E3"),
              ("核心分析", "#FADBD8"), ("智能应用", "#E8DAEF"), ("展示/技术", "#D1F2EB")]
    for i, (lab, c) in enumerate(legend):
        ax.add_patch(FancyBboxPatch((6 + i * 18, 4.5), 2.2, 2.2,
                     boxstyle="round,pad=0.1", fc=c, ec="#888"))
        ax.text(8.8 + i * 18, 5.6, lab, fontsize=9.5, va="center")

    plt.tight_layout()
    p = os.path.join(OUT, "fig_pipeline.png")
    plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close()
    print("saved", p)


# =====================================================================
# 图2：基线知识图谱（从 knowledge_graph.html 解析）
# =====================================================================
def fig_kg_baseline():
    html = open(os.path.join(BASE, "knowledge_graph.html"), encoding="utf-8").read()
    nodes = json.loads(re.search(r"nodes = new vis.DataSet\((\[.*?\])\);", html, re.S).group(1))
    edges = json.loads(re.search(r"edges = new vis.DataSet\((\[.*?\])\);", html, re.S).group(1))

    G = nx.DiGraph()
    nsize, ncolor = {}, {}
    for n in nodes:
        G.add_node(n["id"])
        nsize[n["id"]] = n.get("size", 20)
        ncolor[n["id"]] = n.get("color", "#FF6B6B")
    elabels, ewidth = {}, []
    for e in edges:
        G.add_edge(e["from"], e["to"])
        elabels[(e["from"], e["to"])] = e.get("label", "")
        ewidth.append(0.8 + e.get("value", 1) * 0.7)

    fig, ax = plt.subplots(figsize=(13, 9))
    pos = nx.spring_layout(G, k=1.7, seed=7, iterations=200)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=[nsize[n] * 60 for n in G.nodes()],
                           node_color=[ncolor[n] for n in G.nodes()],
                           edgecolors="#555", linewidths=1.2, alpha=0.95)
    nx.draw_networkx_edges(G, pos, ax=ax, width=ewidth, edge_color="#999",
                           arrows=True, arrowsize=18, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.08", node_size=900)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=12,
                            font_family="Microsoft YaHei", font_color="#1a1a1a")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=elabels, ax=ax, font_size=10.5,
                                 font_family="Microsoft YaHei", font_color="#C0392B",
                                 bbox=dict(fc="white", ec="none", alpha=0.6))
    ax.set_title("基线知识图谱：排外与歧视核心冲突三元组（jieba 词性 + 冲突动词，Top 14 边）",
                 fontsize=14, fontweight="bold", color="#2c3e50")
    ax.axis("off")
    plt.tight_layout()
    p = os.path.join(OUT, "fig_kg_baseline.png")
    plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close()
    print("saved", p)


# =====================================================================
# 图3：精细知识图谱（中心布局，来自 kg_edges_final_corrected.csv）
# =====================================================================
def fig_kg_fine():
    df = None
    for enc in ["gbk", "utf-8-sig", "utf-8"]:
        try:
            df = pd.read_csv(os.path.join(BASE, "data", "kg_edges_final_corrected.csv"), encoding=enc)
            break
        except Exception:
            continue
    df = df.sort_values("加权权重", ascending=False).head(24).reset_index(drop=True)

    LOCAL = {'上海人', '本地人', '沪爷', '土著', '上海阿姨', '老克勒', '上海本地人', '310', '上海宁', '本地', '上海', '上海话', '爷叔'}
    FOREIGN = {'外地人', '外省人', '乡下人', '苏北人', '安徽人', '河南人', '江北人', '外来人口', '硬盘', 'YP', '阿乡', '沪漂', '北京人', '广东人', '北京', '广州', '粤语'}
    ATTR_COLORS = {'优越感': '#FF9800', '就业歧视': '#F44336', '消费压力': '#2196F3'}

    def etype(e):
        if e in LOCAL: return "#4CAF50"
        if e in FOREIGN: return "#E74C3C"
        return "#9E9E9E"

    G = nx.Graph()
    G.add_node("排外"); G.add_node("歧视")
    for a in ATTR_COLORS:
        G.add_node("属性:" + a)
    for c in ["排外", "歧视"]:
        for a in ATTR_COLORS:
            G.add_edge(c, "属性:" + a, kind="center")

    triple_edges = []
    minw, maxw = df["加权权重"].min(), df["加权权重"].max()
    for _, r in df.iterrows():
        s, rel, o, w = r["主体"], r["关系"], r["客体"], r["加权权重"]
        for n in (s, o):
            if n not in G: G.add_node(n)
        G.add_edge(s, o, kind="triple", label=rel,
                   width=1 + (w - minw) / (maxw - minw + 1e-9) * 7)
        triple_edges.append((s, o))
        for a in str(r["ABSA属性"]).split(","):
            a = a.strip()
            if a in ATTR_COLORS:
                an = "属性:" + a
                if not G.has_edge(an, s): G.add_edge(an, s, kind="attr", color=ATTR_COLORS[a])
                if not G.has_edge(an, o): G.add_edge(an, o, kind="attr", color=ATTR_COLORS[a])

    # 布局：固定中心与属性节点，其余 spring
    fixed_pos = {"排外": (-0.25, 0.0), "歧视": (0.25, 0.0),
                 "属性:优越感": (0.0, 0.95), "属性:就业歧视": (-0.95, -0.55),
                 "属性:消费压力": (0.95, -0.55)}
    pos = nx.spring_layout(G, pos=fixed_pos, fixed=list(fixed_pos.keys()),
                           k=0.9, seed=11, iterations=300)

    fig, ax = plt.subplots(figsize=(15, 11))
    # 边
    attr_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "attr"]
    attr_colors = [d["color"] for u, v, d in G.edges(data=True) if d.get("kind") == "attr"]
    center_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "center"]
    t_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("kind") == "triple"]
    t_widths = [G[u][v]["width"] for u, v in t_edges]

    nx.draw_networkx_edges(G, pos, edgelist=attr_edges, edge_color=attr_colors,
                           width=1.3, alpha=0.45, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=center_edges, edge_color="#888",
                           width=2.2, alpha=0.7, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=t_edges, edge_color="#9AA0A6",
                           width=t_widths, alpha=0.85, ax=ax)

    # 节点分组绘制
    center_nodes = ["排外", "歧视"]
    attr_nodes = ["属性:优越感", "属性:就业歧视", "属性:消费压力"]
    ent_nodes = [n for n in G.nodes() if n not in center_nodes + attr_nodes]
    nx.draw_networkx_nodes(G, pos, nodelist=center_nodes, node_color="#444",
                           node_size=1900, node_shape="*", edgecolors="k", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=attr_nodes,
                           node_color=[ATTR_COLORS[a.split(":")[1]] for a in attr_nodes],
                           node_size=1500, node_shape="s", edgecolors="k", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=ent_nodes,
                           node_color=[etype(n) for n in ent_nodes],
                           node_size=850, edgecolors="#444", linewidths=1.0, ax=ax)

    other_labels = {n: (n.split(":")[1] if n.startswith("属性:") else n)
                    for n in G.nodes() if n not in center_nodes}
    nx.draw_networkx_labels(G, pos, labels=other_labels, font_size=11,
                            font_family="Microsoft YaHei", ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in center_nodes}, font_size=12,
                            font_family="Microsoft YaHei", font_color="white",
                            font_weight="bold", ax=ax)
    tlabels = {(u, v): G[u][v]["label"] for u, v in t_edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=tlabels, font_size=9.5,
                                 font_family="Microsoft YaHei", font_color="#7D3C98",
                                 bbox=dict(fc="white", ec="none", alpha=0.55), ax=ax)

    ax.set_title("精细知识图谱：以「排外 / 歧视」为中心、三大 ABSA 属性分支（Top 24 高权重三元组）",
                 fontsize=14.5, fontweight="bold", color="#2c3e50")
    # 图例
    from matplotlib.lines import Line2D
    leg = [
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#444', markersize=18, label='中心：排外/歧视'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#FF9800', markersize=13, label='属性：优越感'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#F44336', markersize=13, label='属性：就业歧视'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#2196F3', markersize=13, label='属性：消费压力'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#4CAF50', markersize=13, label='本地群体'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C', markersize=13, label='外地群体'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#9E9E9E', markersize=13, label='其他实体'),
    ]
    ax.legend(handles=leg, loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
    ax.axis("off")
    plt.tight_layout()
    p = os.path.join(OUT, "fig_kg_fine.png")
    plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close()
    print("saved", p)


# =====================================================================
# 图4：归因分析四步走流程图
# =====================================================================
def fig_attribution():
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 97, "舆情归因分析 · 四步走方法", ha="center", fontsize=17,
            fontweight="bold", color="#2c3e50")

    def step(y, num, title, body, fc):
        ax.add_patch(FancyBboxPatch((12, y), 76, 12.5,
                     boxstyle="round,pad=0.4,rounding_size=2", fc=fc, ec="#34495e", lw=1.6))
        ax.add_patch(plt.Circle((19, y + 6.25), 3.2, color="#2c3e50", zorder=3))
        ax.text(19, y + 6.25, str(num), ha="center", va="center", color="white",
                fontsize=15, fontweight="bold", zorder=4)
        ax.text(50, y + 9.2, title, ha="center", va="center", fontsize=12.5,
                fontweight="bold", color="#1a1a1a")
        ax.text(50, y + 4.3, body, ha="center", va="center", fontsize=10, color="#333")

    def down(y1, y2):
        ax.add_patch(FancyArrowPatch((50, y1), (50, y2), arrowstyle="-|>",
                     mutation_scale=20, color="#7f8c8d", lw=2))

    step(79, 1, "热度突变点检测",
         "输入 quarterly_heat_weighted.csv · 季度环比增长率 > 100% 标记突变点\n输出：话题 + 突变季度 + 增长率", "#D6EAF8")
    down(79, 75)
    step(63, 2, "舆论焦点抽取",
         "该时段评论 + 标题 · jieba 分词 + TF-IDF 提取高频关键词\n输出：高频关键词列表 + Top 5 热门标题", "#D5F5E3")
    down(63, 59)
    step(47, 3, "客观新闻匹配",
         "关键词 + 时间范围 · 澎湃 / 上观 / 搜狐等权威媒体手动检索\n输出：候选新闻（标题、来源、日期、链接、关键词）", "#FCF3CF")
    down(47, 43)
    step(31, 4, "语义关联验证",
         "微调 Sentence-BERT 计算新闻关键词与评论分词的最大余弦相似度\n阈值 0.85 · 匹配占比 = 匹配评论数 / 采样评论数", "#FADBD8")
    down(31, 27)
    ax.add_patch(FancyBboxPatch((8, 13), 84, 12,
                 boxstyle="round,pad=0.4,rounding_size=2", fc="#E8DAEF", ec="#7D3C98", lw=1.8))
    ax.text(50, 21.5, "归因结论判定", ha="center", fontsize=12.5, fontweight="bold", color="#1a1a1a")
    ax.text(50, 16.5, "强关联 (>15%)      ／      弱关联 (5%~15%)      ／      无关联 (<5%)",
            ha="center", fontsize=11.5, color="#333")

    plt.tight_layout()
    p = os.path.join(OUT, "fig_attribution_flow.png")
    plt.savefig(p, dpi=170, bbox_inches="tight", facecolor="white"); plt.close()
    print("saved", p)


if __name__ == "__main__":
    fig_pipeline()
    fig_kg_baseline()
    fig_kg_fine()
    fig_attribution()
    print("ALL DONE")
