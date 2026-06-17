import streamlit as st
import pandas as pd
import os
import jieba
import streamlit.components.v1 as components
from sentence_transformers import SentenceTransformer, util
import re
import numpy
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ==================== 页面设置 ====================
st.set_page_config(page_title="海派文化舆情分析系统", page_icon="📊", layout="wide")

# ==================== 数据路径（统一在 data/ 目录） ====================
D = 'data'

# 核心数据
MERGED      = f'{D}/merged_data_final.csv'
EMO_TEMP    = f'{D}/emotion_temporal_weighted.csv'
EMO_TEMP_ZH = f'{D}/emotion_temporal_weighted_zh.csv'
HEAT_Q      = f'{D}/quarterly_heat_weighted.csv'
STANCE      = f'{D}/stance_weighted_by_likes.csv'
EMO_CHANGE  = f'{D}/emotion_change_summary.csv'
TOPIC_SUM   = f'{D}/topic_summary.csv'
IP_EMO      = f'{D}/ip_emotion_summary.csv'
HEAT_CHANGE = f'{D}/heat_change_points.csv'
WORD_WIDE   = f'{D}/词频统计_宽表.csv'
WORD_LONG   = f'{D}/词频统计_长表.csv'
COORDS      = f'{D}/comment_coords_center.csv'

# 图表图片
IMG_HEAT       = f'{D}/all_topics_heat_weighted.png'
IMG_EMO        = f'{D}/all_topics_emotion_weighted_trend.png'
IMG_SPIKE      = f'{D}/all_spike_topics_emotion_weighted.png'
IMG_STANCE     = f'{D}/stance_weighted_combined.png'
IMG_ABSA       = f'{D}/absa_multilabel_results.png'
IMG_SCATTER    = f'{D}/scatter_by_topic.png'
IMG_SCATTER_G  = f'{D}/scatter_grid_comparison.png'
IMG_EMO_COMP   = f'{D}/chart_emotion_composition.png'
IMG_IP_DIST    = f'{D}/chart_ip_emotion_distribution.png'
IMG_HEAT_SUB   = f'{D}/heat_subplots_with_spikes.png'
IMG_KW_COMP    = f'{D}/all_topics_keywords_comparison.png'
IMG_CLOUD_ALL  = f'{D}/全部话题_合并词云.png'
IMG_CLOUD_GRID = f'{D}/各话题_网格词云对比.png'

KG_HTML = 'knowledge_graph.html'

TOPICS_CN = ['地域差异', '城市形象与发展', '房价焦虑', '排外与歧视',
             '沪语保护', '社会经济与阶级印象', '美食文化', '老上海文化']


# ==================== 缓存加载 ====================
@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path, encoding='utf-8-sig')
    return None

@st.cache_resource
def load_search_model():
    # 微调后的模型路径
    finetuned_model_path = '/mnt/workspace/models/finetuned-sbert-keyword-v2'
    
    # 如果微调模型存在，直接加载
    if os.path.exists(finetuned_model_path):
        return SentenceTransformer(finetuned_model_path)
    else:
        # 否则加载原模型
        return SentenceTransformer('/mnt/workspace/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# ==================== 工具函数 ====================
def img(path, caption=None):
    if os.path.exists(path):
        st.image(path, caption=caption, width='stretch')
    else:
        st.warning(f"缺失: {path}")


def csv_table(path, title=None):
    df = load_csv(path)
    if df is not None:
        if title:
            st.subheader(title)
        st.dataframe(df, width='stretch')
    else:
        st.warning(f"缺失: {path}")


def metric_card(val, label):
    st.markdown(f"""
    <div style="background:#f8f9fa; border-radius:10px; padding:1rem; text-align:center; border:1px solid #e0e0e0;">
        <div style="font-size:1.8rem; font-weight:700; color:#2c3e50;">{val}</div>
        <div style="font-size:0.8rem; color:#999;">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# ==================== 样式 ====================
st.markdown("<style> .stApp {max-width: 100%;} </style>", unsafe_allow_html=True)

# ==================== 顶部标题 ====================
st.markdown("""
<div style="margin-bottom:1.5rem;">
    <h1 style="font-weight:800; color:#2c3e50;">📊 海派文化舆情分析系统</h1>
    <p style="font-size:1rem; color:#888;">基于 B 站与知乎评论的公众舆论深度挖掘 · NLP 期末项目</p>
</div>
""", unsafe_allow_html=True)

# ==================== 侧边栏 ====================
st.sidebar.markdown("## 📋 功能导航")
page = st.sidebar.radio("选择模块:", [
    "🏠 项目总览",
    "📈 热度与趋势",
    "💭 情感演化",
    "⚖️ 立场对比",
    "🔬 排外与歧视·ABSA",
    "☁️ 词云可视化",
    "🗺️ 聚类可视化",
    "🕸️ 知识图谱",
    "🎯 排外与歧视·精细图谱",
    "🔎 语义搜索",
    "📰 归因分析",
    "🔧 RAG 智能问答"
])

df_all = load_csv(MERGED)
if df_all is not None:
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"- 总评论: **{len(df_all):,}** 条")
    st.sidebar.markdown(f"- B站: **{len(df_all[df_all['platform']=='bilibili']):,}** · 知乎: **{len(df_all[df_all['platform']=='zhihu']):,}**")
    st.sidebar.markdown(f"- 话题: **{df_all['unified_name'].nunique()}** 个")
    st.sidebar.markdown(f"- 时间: 2023-2026")
st.sidebar.markdown("---")
st.sidebar.caption("NLP Group Project · Streamlit")


# ===================================================================
# 页面1: 项目总览（含可筛选评论列表）
# ===================================================================
if page == "🏠 项目总览":
    st.header("项目总览")

    df = load_csv(MERGED)
    if df is None:
        st.error("核心数据缺失！")
        st.stop()

    # ---------- 顶部指标卡片 ----------
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: metric_card(f"{len(df):,}", "总评论数")
    with c2: metric_card(f"{df['unified_name'].nunique()}", "核心话题")
    with c3: metric_card(f"{len(df[df['platform']=='bilibili']):,}", "B站评论")
    with c4: metric_card(f"{len(df[df['platform']=='zhihu']):,}", "知乎评论")
    with c5: metric_card(f"{int(df['like_count'].sum()):,}", "总获赞量")

    st.markdown("---")

    # ---------- 话题分布与情感构成（两列） ----------
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📊 8大话题分布")
        st.bar_chart(df['unified_name'].value_counts(), height=350)
    with col_b:
        st.subheader("😊 情感构成")
        img(IMG_EMO_COMP)

    st.markdown("---")

    # ---------- 评论数据浏览模块（新增） ----------
    st.subheader("📄 评论数据浏览与筛选")

    # 筛选控件
    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
    with filter_col1:
        topic_filter = st.selectbox("按话题筛选", ["全部"] + sorted(df['unified_name'].dropna().unique()))
    with filter_col2:
        platform_filter = st.selectbox("按平台筛选", ["全部", "bilibili", "zhihu"])
    with filter_col3:
        emotion_filter = st.selectbox("按情感筛选", ["全部", "正面", "负面", "中性", "讽刺"])
    with filter_col4:
        keyword = st.text_input("关键词搜索（评论内容）", "")

    # 应用筛选
    filtered_df = df.copy()
    if topic_filter != "全部":
        filtered_df = filtered_df[filtered_df['unified_name'] == topic_filter]
    if platform_filter != "全部":
        filtered_df = filtered_df[filtered_df['platform'] == platform_filter]
    if emotion_filter != "全部":
        emotion_map = {"正面": 1, "负面": 2, "中性": 3, "讽刺": 4}
        filtered_df = filtered_df[filtered_df['emotion_label_id'] == emotion_map[emotion_filter]]
    if keyword:
        filtered_df = filtered_df[filtered_df['clean_content'].str.contains(keyword, na=False, case=False)]

    st.caption(f"共 {len(filtered_df)} 条评论符合条件（总库 {len(df)} 条）")

    # 分页显示（每页 20 条）
    if len(filtered_df) > 0:
        page_size = 20
        total_pages = (len(filtered_df) - 1) // page_size + 1
        page_num = st.number_input("页码", min_value=1, max_value=total_pages, value=1, step=1)
        start_idx = (page_num - 1) * page_size
        end_idx = start_idx + page_size
        page_df = filtered_df.iloc[start_idx:end_idx]

        # 情感图标映射
        emoji_map = {1: "😊正面", 2: "😡负面", 3: "😐中性", 4: "😏讽刺"}

        for idx, row in page_df.iterrows():
            # 使用 expander 包裹每条评论
            with st.expander(f"📌 {row['platform']} | {row['unified_name']} | {emoji_map.get(row['emotion_label_id'], '')} | 👍 {int(row['like_count'])}"):
                st.markdown(f"**评论内容：**\n{row['clean_content']}")
                st.markdown(f"**标题：** {row.get('title', '无')}")
                st.markdown(f"**时间：** {row['comment_date']}  &nbsp;&nbsp; **IP属地：** {row.get('ip_location', '未知')}")
                if row.get('stance'):
                    st.markdown(f"**立场：** {row['stance']}")
                if row.get('is_exclusion'):
                    st.markdown("🏷️ **属于「排外与歧视」话题子集**")
                # 可选：显示额外信息（点赞数、评论ID等）
                st.caption(f"评论ID: {row['comment_id']} | 点赞数: {int(row['like_count'])}")

        # 分页提示
        st.caption(f"第 {page_num} / {total_pages} 页，每页 {page_size} 条")
    else:
        st.info("没有符合条件的评论，请调整筛选条件")

    st.markdown("---")

    # ---------- 原有 IP 属地情感分布（保留） ----------
    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("📍 IP地域情感分布")
        img(IMG_IP_DIST)
    with col_d:
        st.subheader("🌍 IP情感汇总")
        ip_df = load_csv(IP_EMO)
        if ip_df is not None:
            st.dataframe(ip_df, use_container_width=True)

# ===================================================================
# 页面2: 热度与趋势
# ===================================================================
elif page == "📈 热度与趋势":
    st.header("话题热度与趋势分析")
    st.markdown("各话题在 2023-2026 年各季度的讨论热度变化（点赞加权），红圈标注热度突变点。")

    st.subheader("🔥 全话题热度趋势")
    img(IMG_HEAT)

    st.markdown("---")
    st.subheader("📊 各话题热度子图")
    img(IMG_HEAT_SUB)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📋 季度热度数据")
        hq = load_csv(HEAT_Q)
        if hq is not None:
            st.dataframe(hq.style.background_gradient(cmap='Oranges', axis=0), width='stretch')
    with col_b:
        st.subheader("⚡ 热度突变点")
        hc = load_csv(HEAT_CHANGE)
        if hc is not None:
            st.dataframe(hc, width='stretch')

# ===================================================================
# 页面3: 情感演化
# ===================================================================
elif page == "💭 情感演化":
    st.header("情感演化分析")
    st.markdown("情感分数量化（正面=1 / 负面=0 / 中性=0.5 / 讽刺=0.2），灰色虚线 = 中性线。")

    st.subheader("📉 全话题情感趋势")
    img(IMG_EMO)

    st.markdown("---")
    st.subheader("🔴 情感突变话题")
    img(IMG_SPIKE)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📋 情感数据（英文列名）")
        csv_table(EMO_TEMP)
    with col_b:
        st.subheader("📋 情感数据（中文列名）")
        csv_table(EMO_TEMP_ZH)

    st.markdown("---")
    st.subheader("⚡ 情绪突变关键节点")
    csv_table(EMO_CHANGE)

# ===================================================================
# 页面4: 立场对比
# ===================================================================
elif page == "⚖️ 立场对比":
    st.header("立场对比：B站 vs 知乎")
    st.markdown("对比两个平台用户立场（认同/批判/中立），10 点赞 = 1 人认同。")

    st.subheader("📊 各话题立场对比")
    img(IMG_STANCE)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📋 立场统计明细")
        csv_table(STANCE)
    with col_b:
        st.markdown("""
        <div style="background:#f8f9fa; border-radius:12px; padding:1.5rem; border:2px solid #e0e0e0;">
        <h4>🔍 核心发现</h4>
        <ul>
            <li><b>房价焦虑</b>：B站多「中立」，知乎多「批判」</li>
            <li><b>排外与歧视</b>：两平台均以「批判」为主</li>
            <li><b>美食文化</b>：两平台正面评价占主导</li>
            <li><b>老上海文化</b>：B站正面比例高于知乎</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

# ===================================================================
# 页面5: ABSA
# ===================================================================
elif page == "🔬 排外与歧视·ABSA":
    st.header("排外与歧视 · 属性级情感分析 (ABSA)")
    st.markdown("将「排外与歧视」细分为 **就业歧视、消费压力、优越感** 三个子属性进行分析。")

    st.subheader("📊 ABSA分析结果")
    img(IMG_ABSA)

    st.markdown("---")
    st.subheader("💬 各属性典型评论")
    df_m = load_csv(MERGED)
    if df_m is not None:
        excl = df_m[df_m['unified_name'] == '排外与歧视']
        tabs = st.tabs(["就业歧视", "消费压力", "优越感"])
        kw_sets = [
            ['就业', '工作', '招聘', '工资', '公司', '岗位', '打工', '晋升', '录用'],
            ['沪币', '消费', '物价', '蜜雪冰城', '贵', '月薪', '生活成本', '房租', '花钱'],
            ['优越感', '看不起', '高人一等', '傲慢', '瞧不起', '自以为是'],
        ]
        for tab, kws in zip(tabs, kw_sets):
            with tab:
                pattern = '|'.join(kws)
                matched = excl[excl['clean_content'].str.contains(pattern, na=False, case=False)]
                if len(matched) > 0:
                    st.caption(f"共 {len(matched)} 条，展示点赞最多的 10 条：")
                    for _, row in matched.nlargest(10, 'like_count').iterrows():
                        text = str(row['clean_content'])[:200]
                        sem = {1: '😊正面', 2: '😡负面', 3: '😐中性', 4: '😏讽刺'}.get(row['emotion_label_id'], '')
                        st.markdown(f"""
                        <div style="background:#f8f9fa; border-radius:8px; padding:0.6rem; margin:0.2rem 0; border-left:4px solid #FF6B6B;">
                            <span style="color:#888; font-size:0.75rem;">{sem} · {row['platform']} · 👍{int(row['like_count'])}</span><br>
                            <span style="font-size:0.9rem;">{text}</span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("未找到相关评论")

# ===================================================================
# 页面6: 词云
# ===================================================================
elif page == "☁️ 词云可视化":
    st.header("词云可视化")
    st.markdown("基于 TF-IDF 的各话题高频关键词，词越大越重要。")

    st.subheader("🌐 全部话题合并词云")
    img(IMG_CLOUD_ALL)

    st.markdown("---")
    st.subheader("📊 各话题网格对比")
    img(IMG_CLOUD_GRID)

    st.markdown("---")
    st.subheader("🔍 独立词云")
    sel = st.selectbox("选择话题:", TOPICS_CN)
    img(f'{D}/{sel}_词云.png')

    st.markdown("---")
    st.subheader("📈 Top关键词对比")
    img(IMG_KW_COMP)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("📋 词频统计（宽表）")
        csv_table(WORD_WIDE)
    with col_b:
        st.subheader("📋 词频统计（长表）")
        csv_table(WORD_LONG)

# ===================================================================
# 页面7: 聚类可视化（交互式 Plotly 散点图）
# ===================================================================
elif page == "🗺️ 聚类可视化":
    st.header("话题聚类可视化")
    st.markdown("UMAP 降维 1.3 万条评论到二维平面，鼠标悬停查看详情。")

    # 加载 merged 数据
    df = load_csv(MERGED)
    if df is None:
        st.error("缺失核心数据 merged_data_final.csv")
        st.stop()

    # 获取坐标
    if 'x' in df.columns and 'y' in df.columns:
        plot_df = df.copy()
    else:
        coords = load_csv(COORDS)
        if coords is None:
            st.error("缺失坐标文件 comment_coords_center.csv，且 merged 中无 x/y 列")
            st.stop()
        # 按行索引对齐
        if len(coords) == len(df):
            plot_df = df.copy()
            plot_df['x'] = coords['x'].values
            plot_df['y'] = coords['y'].values
        elif 'comment_id' in coords.columns and 'comment_id' in df.columns:
            coords['comment_id'] = coords['comment_id'].astype(str)
            df['comment_id'] = df['comment_id'].astype(str)
            plot_df = df.merge(coords[['comment_id', 'x', 'y']], on='comment_id', how='left')
            if plot_df['x'].isna().all():
                st.error("comment_id 匹配失败，无法获取坐标")
                st.stop()
        else:
            st.error("无法对齐坐标数据，请检查文件")
            st.stop()

    if plot_df['x'].isna().all() or plot_df['y'].isna().all():
        st.error("坐标数据无效")
        st.stop()

    # 确保必要列存在并填充缺失值
    for col in ['clean_content', 'like_count', 'comment_date', 'ip_location', 'stance', 'title']:
        if col not in plot_df.columns:
            if col == 'like_count':
                plot_df[col] = 0
            else:
                plot_df[col] = ''
    plot_df['like_count'] = plot_df['like_count'].fillna(0).astype(int)
    plot_df['comment_date'] = plot_df['comment_date'].fillna('未知日期')
    plot_df['clean_content'] = plot_df['clean_content'].fillna('')
    plot_df['title'] = plot_df['title'].fillna('')
    plot_df['ip_location'] = plot_df['ip_location'].fillna('未知')
    plot_df['stance'] = plot_df['stance'].fillna('未知')

    # 情感标签
    emotion_map = {1: '正面', 2: '负面', 3: '中性', 4: '讽刺'}
    plot_df['emotion_text'] = plot_df['emotion_label_id'].map(emotion_map).fillna('未知')

    # 自定义话题顺序和颜色（按您指定的顺序）
    topic_order = ['房价焦虑', '排外与歧视', '老上海文化', '城市形象与发展',
                   '美食文化', '沪语保护', '社会经济与阶级印象', '地域差异']
    color_list = ['#FFD700', '#E74C3C', '#9B59B6', '#3498DB',
                  '#2ECC71', '#1ABC9C', '#F39C12', '#95A5A6']  # 黄红紫蓝绿青橘灰
    topic_colors = dict(zip(topic_order, color_list))

    import plotly.graph_objects as go

    fig = go.Figure()
    for topic in topic_order:
        df_topic = plot_df[plot_df['unified_name'] == topic]
        if len(df_topic) == 0:
            continue
        fig.add_trace(go.Scatter(
            x=df_topic['x'],
            y=df_topic['y'],
            mode='markers',
            name=topic,
            marker=dict(
                size=4,
                color=topic_colors[topic],
                opacity=0.6,
                line=dict(width=0.5, color='white')
            ),
            text=df_topic.apply(lambda row:
                f"<b>评论:</b> {row['clean_content'][:150]}<br>"
                f"<b>标题:</b> {row['title']}<br>"
                f"<b>平台:</b> {row['platform']}<br>"
                f"<b>情感:</b> {row['emotion_text']}<br>"
                f"<b>点赞:</b> {row['like_count']}<br>"
                f"<b>日期:</b> {row['comment_date']}<br>"
                f"<b>IP属地:</b> {row['ip_location']}<br>"
                f"<b>立场:</b> {row['stance']}", axis=1),
            hoverinfo='text'
        ))

    # 处理数据中可能存在的其他话题（用灰色）
    other_topics = [t for t in plot_df['unified_name'].unique() if t not in topic_order]
    for topic in other_topics:
        df_topic = plot_df[plot_df['unified_name'] == topic]
        fig.add_trace(go.Scatter(
            x=df_topic['x'],
            y=df_topic['y'],
            mode='markers',
            name=topic,
            marker=dict(size=4, color='#95A5A6', opacity=0.6, line=dict(width=0.5, color='white')),
            text=df_topic.apply(lambda row:
                f"<b>评论:</b> {row['clean_content'][:150]}<br>"
                f"<b>标题:</b> {row['title']}<br>"
                f"<b>平台:</b> {row['platform']}<br>"
                f"<b>情感:</b> {row['emotion_text']}<br>"
                f"<b>点赞:</b> {row['like_count']}<br>"
                f"<b>日期:</b> {row['comment_date']}<br>"
                f"<b>IP属地:</b> {row['ip_location']}<br>"
                f"<b>立场:</b> {row['stance']}", axis=1),
            hoverinfo='text'
        ))

    fig.update_layout(
        title="UMAP 降维聚类散点图（鼠标悬停查看详情）",
        xaxis_title="维度 1",
        yaxis_title="维度 2",
        hovermode='closest',
        legend=dict(orientation="v", yanchor="top", y=0.99, xanchor="left", x=1.02),
        height=800
    )

    st.plotly_chart(fig, use_container_width=True)
    st.info("✨ 鼠标悬停在点上可查看详细内容（包括标题、日期等）。")

    # 静态备选图（上下排列）
    with st.expander("📷 查看静态聚类图（备选）"):
        st.subheader("按话题着色")
        img(IMG_SCATTER, "各话题颜色区分")
        st.subheader("按平台对比")
        img(IMG_SCATTER_G, "B站 vs 知乎 平台分布")
# ===================================================================
# 页面8: 知识图谱
# ===================================================================
elif page == "🕸️ 知识图谱":
    st.header("核心冲突知识图谱")
    st.markdown("从「排外与歧视」评论中提取的 **(实体→动作→实体)** 三元组，可拖拽缩放。")

    if os.path.exists(KG_HTML):
        with open(KG_HTML, "r", encoding="utf-8") as f:
            components.html(f.read(), height=700, scrolling=True)
    else:
        st.error(f"缺失: {KG_HTML}")

    st.caption("🔴红色=主语 · 🔵蓝色=宾语 · 连线标签=动词 · 粗细=频次")

# ===================================================================
# 页面9: 排外与歧视·三种细粒度知识图谱
# ===================================================================
elif page == "🎯 排外与歧视·精细图谱":
    st.header("排外与歧视 · 精细知识图谱")
    st.markdown("""
    以「排外」和「歧视」为中心，按 **优越感、就业歧视、消费压力** 三个属性分支，
    展示排外与歧视话题中的实体关系和情感维度。**边越粗表示关联越强（权重越高）**。
    """)
    
    # 读取数据
    KG_CENTER_CSV = f'{D}//kg_edges_final_corrected.csv'
    
    # 检查文件是否存在
    if not os.path.exists(KG_CENTER_CSV):
        st.error(f"找不到数据文件: {KG_CENTER_CSV}")
        st.info("请先确保 kg_edges_final_corrected.csv 文件存在于下")
        st.stop()
    
    # 显示数据概览
    df = pd.read_csv(KG_CENTER_CSV, encoding='gbk')
    st.caption(f"共 {len(df)} 条高质量三元组")
    
    # 显示统计信息
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总三元组数", len(df))
    with col2:
        exclusion_count = len(df[df['关系'].isin(['排外', '歧视', '看不起', '优越感'])])
        st.metric("排外/歧视关系", exclusion_count)
    with col3:
        pressure_count = df[df['ABSA属性'].str.contains('消费压力', na=False)].shape[0]
        st.metric("涉及消费压力", pressure_count)
    with col4:
        max_weight = df['加权权重'].max()
        st.metric("最高权重", f"{max_weight:.1f}")
    
    # 显示数据表格
    with st.expander("📋 查看三元组数据（按权重排序）"):
        st.dataframe(df.sort_values('加权权重', ascending=False), use_container_width=True)
    
    st.subheader("交互式知识图谱（可拖拽缩放）")
    st.markdown("💡 **提示**：边越粗表示权重越高，悬停可查看详细数据")
    
    # 直接使用 pyvis 生成 HTML 并显示
    import networkx as nx
    from pyvis.network import Network
    import tempfile
    
    # 构建图谱
    CENTER_COLOR = '#333333'
    ATTR_COLORS = {
        '优越感': '#FF9800',
        '就业歧视': '#F44336',
        '消费压力': '#2196F3'
    }
    LOCAL_COLOR = '#4CAF50'
    FOREIGN_COLOR = '#E74C3C'
    OTHER_COLOR = '#9E9E9E'
    
    LOCAL_KEYWORDS = {'上海人', '本地人', '沪爷', '土著', '上海阿姨', '老克勒', '上海本地人', '310', '上海宁'}
    FOREIGN_KEYWORDS = {'外地人', '外省人', '乡下人', '苏北人', '安徽人', '河南人', '江北人', '外来人口', '硬盘', 'YP', '阿乡', '沪漂', '北京人', '广东人'}
    
    def get_entity_type(entity):
        if entity in LOCAL_KEYWORDS:
            return 'local'
        if entity in FOREIGN_KEYWORDS:
            return 'foreign'
        return 'other'
    
    G = nx.Graph()
    
    # 添加中心节点
    G.add_node('排外', color=CENTER_COLOR, size=35, shape='star')
    G.add_node('歧视', color=CENTER_COLOR, size=35, shape='star')
    
    # 添加属性节点
    attr_nodes = {}
    for attr, color in ATTR_COLORS.items():
        node_name = f'属性:{attr}'
        attr_nodes[attr] = node_name
        G.add_node(node_name, color=color, size=25, shape='box')
    
    # 连接中心到属性
    for center in ['排外', '歧视']:
        for attr_node in attr_nodes.values():
            G.add_edge(center, attr_node, color='#888888', width=2, label='关联')
    
    entity_nodes = set()
    
    # 获取权重范围
    weights = df['加权权重'].tolist()
    if weights:
        min_w = min(weights)
        max_w = max(weights)
    else:
        min_w, max_w = 0, 1
    
    for _, row in df.iterrows():
        subj = row['主体']
        rel = row['关系']
        obj = row['客体']
        weight = row['加权权重']
        cnt = row['频次']
        attrs_str = row['ABSA属性']
        
        # 添加实体节点
        for node in [subj, obj]:
            if node not in entity_nodes:
                entity_nodes.add(node)
                node_type = get_entity_type(node)
                if node_type == 'local':
                    color = LOCAL_COLOR
                elif node_type == 'foreign':
                    color = FOREIGN_COLOR
                else:
                    color = OTHER_COLOR
                G.add_node(node, color=color, size=18, shape='dot')
        
        # 边宽与权重正相关
        if max_w > min_w:
            normalized = (weight - min_w) / (max_w - min_w)
            width = 1 + normalized * 7
        else:
            width = 3
        
        edge_label = f"{rel} ({cnt}次)"
        edge_title = f"{subj} {rel} {obj}\n权重:{weight:.1f}\n频次:{cnt}"
        G.add_edge(subj, obj, label=edge_label, title=edge_title, width=width, color='#AAAAAA')
        
        # 根据属性连接
        for attr in attrs_str.split(','):
            attr_node = attr_nodes.get(attr)
            if attr_node:
                if not G.has_edge(attr_node, subj):
                    G.add_edge(attr_node, subj, color=ATTR_COLORS.get(attr, '#999'), width=2,
                               title=f"涉及{attr}（主体）")
                if not G.has_edge(attr_node, obj):
                    G.add_edge(attr_node, obj, color=ATTR_COLORS.get(attr, '#999'), width=2,
                               title=f"涉及{attr}（客体）")
    
    # 使用 pyvis 生成图谱
    net = Network(height="700px", width="100%", bgcolor="#ffffff", font_color="black", directed=False)
    net.set_options("""
    {
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -3000,
          "centralGravity": 0.3,
          "springLength": 200,
          "springConstant": 0.04,
          "damping": 0.09
        },
        "minVelocity": 0.75
      },
      "edges": {
        "font": {"size": 12, "color": "#555555", "face": "Microsoft YaHei"},
        "smooth": {"type": "continuous"}
      },
      "nodes": {
        "font": {"size": 14, "face": "Microsoft YaHei"}
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 50,
        "navigationButtons": true
      }
    }
    """)
    
    for node, data in G.nodes(data=True):
        net.add_node(node, label=node, color=data.get('color', '#97C2FC'),
                     size=data.get('size', 20), shape=data.get('shape', 'dot'),
                     title=node)
    
    for u, v, data in G.edges(data=True):
        net.add_edge(u, v, 
                     label=data.get('label', ''), 
                     title=data.get('title', ''),
                     width=data.get('width', 2), 
                     color=data.get('color', '#888888'), 
                     smooth=True)
    
    # 保存到临时文件并显示
    with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
        net.save_graph(f.name)
        with open(f.name, 'r', encoding='utf-8') as html_file:
            components.html(html_file.read(), height=750, scrolling=True)
    
    # 图例说明
    st.markdown("---")
    st.subheader("📖 图例说明")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("🎯 **中心节点**")
        st.markdown("• ⭐ 排外 / 歧视")
    with col2:
        st.markdown("🎨 **属性节点**")
        st.markdown("• 🟠 优越感 | 🔴 就业歧视 | 🔵 消费压力")
    with col3:
        st.markdown("👥 **实体节点**")
        st.markdown("• 🟢 本地群体 | 🔴 外地群体 | ⚪ 其他")
    with col4:
        st.markdown("📏 **边宽**")
        st.markdown("• 边越粗 = 权重越高（关联越强）")
    
    # 显示权重最高的几条关系
    st.markdown("---")
    st.subheader("📊 权重最高的关系")
    top_edges = df.nlargest(5, '加权权重')[['主体', '关系', '客体', '加权权重', '频次']]
    st.dataframe(top_edges, use_container_width=True, hide_index=True)
# ===================================================================
# 页面10: 语义搜索
# ===================================================================
elif page == "🔎 语义搜索":
    st.header("智能语义搜索")
    st.markdown("**语义向量 + 关键词加权**，搜索结果显示命中关键词高亮。")

    df_s = load_csv(MERGED)
    if df_s is None:
        st.error("核心数据缺失！")
        st.stop()

    # 筛选
    st.subheader("📌 搜索范围")
    c1, c2, c3 = st.columns(3)
    with c1:
        tf = st.selectbox("话题:", ["全部"] + list(df_s['unified_name'].dropna().unique()))
    with c2:
        pf = st.selectbox("平台:", ["全部", "bilibili", "zhihu"])
    with c3:
        sf = st.selectbox("情感:", ["全部", "正面 (1)", "负面 (2)", "中性 (3)", "讽刺 (4)"])

    pool = df_s[df_s['clean_content'].notna()].copy()
    if tf != "全部": pool = pool[pool['unified_name'] == tf]
    if pf != "全部": pool = pool[pool['platform'] == pf]
    if sf != "全部": pool = pool[pool['emotion_label_id'] == int(sf.split('(')[1][0])]

    if len(pool) < 10:
        st.warning(f"仅 {len(pool)} 条，请放宽条件")
    else:
        n = min(4000, len(pool))
        if len(pool) > n and tf == "全部":
            parts = []
            for t in pool['unified_name'].dropna().unique():
                td = pool[pool['unified_name'] == t]
                parts.append(td.sample(min(len(td), max(200, n // 8)), random_state=42))
            pool_s = pd.concat(parts)
        else:
            pool_s = pool.sample(n, random_state=42) if n < len(pool) else pool

        texts = pool_s['clean_content'].tolist()
        st.caption(f"搜索库: {len(texts)} 条（候选 {len(pool)} 条）")

        try:
            model = load_search_model()
        except Exception as e:
            st.warning(f"模型加载失败: {e}")
            st.stop()

        @st.cache_resource
        def encode_corpus(_m, tl):
            return _m.encode(tl, convert_to_tensor=True, normalize_embeddings=True)

        with st.spinner("构建索引..."):
            corpus_emb = encode_corpus(model, texts)

        st.markdown("---")
        query = st.text_input("🔍 用大白话描述:", placeholder="如：吐槽房租太贵、怀念老上海、上海人怎么看外地人...")

        if query:
            with st.spinner("搜索中..."):
                q_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
                hits = util.semantic_search(q_emb, corpus_emb, top_k=10)[0]

                q_words = {w.strip() for w in jieba.cut(query) if len(w.strip()) >= 2}
                boosted = []
                for h in hits:
                    txt = texts[h['corpus_id']]
                    sem = h['score']
                    bonus = sum(0.05 for w in q_words if w in txt)
                    matched = {w for w in q_words if w in txt}
                    boosted.append((sem, min(1.0, sem + bonus), txt, matched, h['corpus_id']))

                boosted.sort(key=lambda x: x[1], reverse=True)
                boosted = boosted[:8]

            st.markdown("---")
            st.subheader(f"🔍 「{query}」Top {len(boosted)}")
            for i, (sem, final, txt, matched, cid) in enumerate(boosted):
                row = pool_s.iloc[cid]
                plat = row['platform']
                likes = int(row['like_count'])
                topic = row['unified_name']
                eid = int(row['emotion_label_id'])
                emoji = {1: '😊', 2: '😡', 3: '😐', 4: '😏'}.get(eid, '')
                date = str(row['comment_date'])[:10]

                hl = txt[:300]
                for w in matched:
                    hl = hl.replace(w, f'**{w}**')

                c = '#4CAF50' if final > 0.75 else '#FFC107' if final > 0.5 else '#FF6B6B'
                kw_tag = f"🔑 {'/'.join(sorted(matched))}" if matched else ""
                st.markdown(f"""
                <div style="background:#f8f9fa; border-radius:10px; padding:0.8rem; margin:0.4rem 0; border:2px solid {c};">
                    <div style="display:flex; justify-content:space-between; flex-wrap:wrap;">
                        <span style="font-size:0.8rem; color:#888;">#{i+1} · {plat} · {topic} · {emoji} · 👍{likes} · {date} {kw_tag}</span>
                        <span style="font-weight:700; font-size:0.85rem; color:{c};">语义{sem:.0%} → 综合{final:.0%}</span>
                    </div>
                    <div style="margin-top:0.4rem; line-height:1.6;">💬 {hl}</div>
                </div>
                """, unsafe_allow_html=True)

            st.caption("💡 综合分高 = 语义接近 + 含查询关键词。试试包含具体名词的搜索效果更好。")

#====11页
elif page == "📰 归因分析":
    import re
    import numpy as np
    from collections import Counter
    
    st.header("📰 舆情归因分析")
    st.markdown("""
    分析排外与歧视话题的热度突变点，找出可能驱动舆论的新闻事件。
    通过语义相似度匹配，量化新闻与评论的关联程度。
    """)
    
    # ==================== 加载数据 ====================
    with st.spinner("加载数据中..."):
        comments = pd.read_csv(MERGED, encoding='utf-8-sig')
        comments['comment_date'] = pd.to_datetime(comments['comment_date'])
        heat_df = pd.read_csv(HEAT_CHANGE, encoding='utf-8-sig')
        heat_df.columns = heat_df.columns.str.strip()
        heat_df['突变季度'] = heat_df['突变季度'].astype(str).str.strip()
        heat_df = heat_df[heat_df['话题'] == '排外与歧视']
        
        # 加载模型
        model = load_search_model()
    
    if len(heat_df) == 0:
        st.warning("未找到排外与歧视的突变点")
        st.stop()
    
    # ==================== 新闻数据库 ====================
    NEWS_DB = {
        "2023Q3": {
            "title": "上海人才引进落户政策2023年最新版",
            "source": "律科网",
            "url": "https://www.66laws.com/toutiao/7226.html",
            "date": "2023-07-29",
            "keywords": ["落户", "人才引进", "户口", "居转户", "社保", "居住证", "博士", "硕士"],
            "summary": "上海发布人才引进落户政策，博士、硕士、重点机构人才可申办上海户口。"
        },
        "2023Q4": {
            "title": "2023上海落户最新方式汇总",
            "source": "搜狐",
            "url": "https://www.sohu.com/a/714798770_121087787",
            "date": "2023-08-26",
            "keywords": ["落户", "居转户", "留学生", "应届生", "人才引进", "投靠", "社保"],
            "summary": "上海落户方式包括居转户、留学生落户、应届生落户、人才引进等。"
        },
        "2024Q2": {
            "title": "上海发布房地产市场新政策",
            "source": "上海市住建委官网",
            "url": "https://sh.bendibao.com/zffw/2024528/287413.shtm",
            "date": "2024-05-28",
            "keywords": ["限购", "房贷", "利率", "公积金", "首付", "以旧换新", "非沪籍", "房价"],
            "summary": "上海优化调整房地产市场政策，调整限购政策、优化信贷政策。"
        },
        "2025Q1": {
            "title": "上海⇋杭州：仅15分钟？超级高铁有新消息",
            "source": "上观新闻",
            "url": "https://sghexport.shobserver.com/html/baijiahao/2025/02/13/1512914.html",
            "date": "2025-02-13",
            "keywords": ["高铁", "磁浮", "城际铁路", "沪乍杭", "杭州", "嘉兴", "金山"],
            "summary": "上海与杭州之间将建设超级高铁，沪乍杭高铁规划中。"
        }
    }
    
    # 停用词（与独立脚本一致）
    STOP_WORDS = set("""
        的 了 在 是 我 你 他 她 它 我们 你们 他们 这个 那个 什么 怎么 可以 没有 已经 还是 
        因为 所以 但是 如果 觉得 感觉 知道 看到 听说 一个 不是 就是 而且 并且 或者 虽然 然而 
        这样 那样 这些 那些 那种 这种 东西 自己 人家 别人 大家 事情 地方 时候 时间 一点 一些 一下 
        上海 上海人 城市 生活 工作 现在 其实 作为 真的 就是 还是 可以 没有 已经 因为 所以 但是
    """.split())
    
    # ==================== 辅助函数 ====================
    def quarter_to_date(q):
        match = re.match(r'(\d{4})Q([1-4])', str(q).strip())
        if not match:
            return None, None
        year = int(match.group(1))
        q_num = int(match.group(2))
        if q_num == 1: return f"{year-1}-10-01", f"{year}-03-31"
        elif q_num == 2: return f"{year}-01-01", f"{year}-06-30"
        elif q_num == 3: return f"{year}-04-01", f"{year}-09-30"
        else: return f"{year}-07-01", f"{year}-12-31"
    
    def calc_match_ratio(keywords, comments_texts, model, threshold=0.85):
        """统计有多少条评论包含与关键词语义相似的词"""
        if not comments_texts or not keywords:
            return 0, []
        
        matched_results = []
        sample_size = min(300, len(comments_texts))
        sample_texts = comments_texts[:sample_size]
        
        kw_emb = model.encode(keywords, convert_to_tensor=True, normalize_embeddings=True)
        
        for text in sample_texts:
            if not text or len(text) < 10:
                continue
            # 分词并过滤停用词
            words = jieba.cut(text)
            words = [w.strip() for w in words if len(w.strip()) >= 2 and w.strip() not in STOP_WORDS]
            if not words:
                continue
            # 编码评论中的词
            word_emb = model.encode(words, convert_to_tensor=True, normalize_embeddings=True)
            # 计算相似度矩阵
            sim_matrix = util.pytorch_cos_sim(word_emb, kw_emb).cpu().numpy()
            
            max_sim = sim_matrix.max()
            if max_sim > threshold:
                # 找到最大值的位置
                flat_idx = sim_matrix.argmax()
                word_idx = flat_idx // sim_matrix.shape[1]
                kw_idx = flat_idx % sim_matrix.shape[1]
                
                matched_results.append({
                    'text': text,
                    'matched_word': words[word_idx],
                    'matched_keyword': keywords[kw_idx],
                    'similarity': float(max_sim)
                })
        
        ratio = len(matched_results) / len(sample_texts) if sample_texts else 0
        return ratio, matched_results
    
    st.info("💡 **核心发现**：排外与歧视话题的热度突变，主要驱动因素是**社会事件和自媒体内容**，而非权威新闻政策。")
    
    # ==================== 遍历每个突变点 ====================
    for idx, row in heat_df.iterrows():
        quarter = row['突变季度']
        growth = row.get('增长率', '未知')
        
        st.markdown("---")
        st.subheader(f"📌 {quarter} | 热度增长 {growth}")
        
        start_date, end_date = quarter_to_date(quarter)
        if start_date is None:
            st.warning(f"季度格式错误: {quarter}")
            continue
        
        st.markdown(f"📅 时间窗口：{start_date} ~ {end_date}")
        
        # 筛选评论
        mask = (comments['unified_name'] == '排外与歧视') & \
               (comments['comment_date'] >= start_date) & \
               (comments['comment_date'] <= end_date)
        period_comments = comments[mask].copy()
        
        if len(period_comments) == 0:
            st.warning("无评论数据")
            continue
        
        st.markdown(f"📝 评论数：{len(period_comments)} 条")
        
        # 获取新闻
        news = NEWS_DB.get(quarter)
        if news:
            with st.expander(f"📰 查看新闻详情 - {news['title'][:40]}..."):
                st.markdown(f"**标题**：{news['title']}")
                st.markdown(f"**来源**：[{news['source']}]({news['url']})")
                st.markdown(f"**日期**：{news['date']}")
                st.markdown(f"**摘要**：{news['summary']}")
                st.markdown(f"**关键词**：{', '.join(news['keywords'])}")
            
            # 计算匹配比例
            texts = period_comments['clean_content'].fillna('').tolist()
            with st.spinner("计算语义关联度..."):
                match_ratio, matched_comments = calc_match_ratio(news['keywords'], texts, model, threshold=0.92)
            
            st.markdown(f"🎯 **语义关联度**：{match_ratio*100:.1f}% 的评论与新闻关键词语义相似")
            
            # 显示匹配的示例评论
            if matched_comments:
                with st.expander(f"📋 查看匹配示例评论（共{len(matched_comments)}条）"):
                    for i, mc in enumerate(matched_comments[:10]):
                        st.markdown(f"""
                        <div style="background:#f8f9fa; border-radius:8px; padding:0.5rem; margin:0.3rem 0; border-left:3px solid #4CAF50;">
                            <span style="color:#888; font-size:0.7rem;">匹配词：{mc['matched_word']} → {mc['matched_keyword']} (相似度{mc['similarity']:.2f})</span>
                            <p style="font-size:0.8rem; margin:0.2rem 0;">{mc['text'][:150]}...</p>
                        </div>
                        """, unsafe_allow_html=True)
            
            # 归因结论
            if match_ratio > 0.15:
                st.success("✅ 归因结论：强关联 — 新闻可能是舆论驱动因素")
            elif match_ratio > 0.05:
                st.warning("⚠️ 归因结论：弱关联 — 新闻有一定影响，但非主要驱动")
            else:
                st.error("❌ 归因结论：无关联 — 舆论由其他事件驱动")
    
    # ==================== 结论 ====================
    st.markdown("---")
    st.subheader("📝 归因结论")
    st.markdown("""
    - **政策新闻与排外舆论关联较弱**：落户政策、楼市政策相关的评论匹配占比约11-29%
    - **社会事件是真正的引爆点**：2024Q2的地铁打人事件引发了更高热度
    - **排外情绪更多由具体冲突事件驱动**：而非宏观政策讨论
    """)
# ===================================================================
# 页面12: RAG 智能问答（最终修正版）
# ===================================================================
elif page == "🔧 RAG 智能问答":
    st.header("🤖 海派文化舆情智能问答")
    st.markdown("""
    基于 **真实评论数据 + 分析结果 + 知识图谱**，回答关于海派文化、排外与歧视、房价焦虑、沪语保护等问题。
    答案会引用具体的数据和评论，确保可信度。
    """)

    from openai import OpenAI
    import numpy as np
    from sentence_transformers import SentenceTransformer, util

    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        st.warning("⚠️ 未检测到环境变量 DEEPSEEK_API_KEY，RAG 问答无法调用模型。请先设置该环境变量再使用本页。")
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com/v1"
    )

    @st.cache_resource
    def load_all_data():
        """加载所有分析结果文件，适配实际列名"""
        data = {}

        # 核心评论数据
        df_comments = pd.read_csv(MERGED, encoding='utf-8-sig')
        data['comments'] = df_comments[['clean_content', 'unified_name', 'platform',
                                         'emotion_label_id', 'like_count', 'comment_date']].sample(min(2000, len(df_comments)))

        # 话题统计（列名: 话题, 总评论数, ...）
        data['topic_summary'] = pd.read_csv(TOPIC_SUM, encoding='utf-8-sig')

        # 情感演化（列名: quarter, 城市形象与发展, ...）
        data['emotion_trend'] = pd.read_csv(EMO_TEMP_ZH, encoding='utf-8-sig')

        # 立场对比 - 根据实际列名映射
        df_stance = pd.read_csv(STANCE, encoding='utf-8-sig')
        # 实际列名: unified_topic, platform, stance, like_count, 认同人数
        # 统一重命名为方便使用的英文名
        df_stance.rename(columns={
            'unified_topic': '话题',
            'platform': '平台',
            'stance': '立场',
            'like_count': '点赞数',
            '认同人数': '认同人数'
        }, inplace=True)
        data['stance'] = df_stance

        # 热度突变点（列名: 话题, 突变季度, 增长率, ...）
        data['heat_change'] = pd.read_csv(HEAT_CHANGE, encoding='utf-8-sig')

        # ABSA
        absa_path = f'{D}/absa_analysis_final/absa_summary_multilabel.csv'
        if os.path.exists(absa_path):
            data['absa'] = pd.read_csv(absa_path, encoding='utf-8-sig')

        # 知识图谱
        kg_path = f'{D}/聚类结果/kg_analysis/kg_edges_final_corrected.csv'
        if os.path.exists(kg_path):
            data['kg'] = pd.read_csv(kg_path, encoding='utf-8-sig')

        # IP属地情感
        data['ip_emotion'] = pd.read_csv(IP_EMO, encoding='utf-8-sig')

        return data

    @st.cache_resource
    def load_retrieval_model():
        return load_search_model()

    def semantic_search(query, comments_df, model, top_k=5):
        texts = comments_df['clean_content'].fillna('').tolist()
        if not texts:
            return []
        query_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
        doc_emb = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
        scores = util.pytorch_cos_sim(query_emb, doc_emb)[0].cpu().numpy()
        top_indices = np.argsort(scores)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.4:
                results.append({
                    'content': texts[idx],
                    'topic': comments_df.iloc[idx]['unified_name'],
                    'platform': comments_df.iloc[idx]['platform'],
                    'likes': int(comments_df.iloc[idx]['like_count']),
                    'similarity': float(scores[idx])
                })
        return results

    def build_context(query, data, retrieved_comments):
        context_parts = []

        # 话题统计
        if 'topic_summary' in data:
            context_parts.append("【整体数据概览】")
            for _, row in data['topic_summary'].iterrows():
                topic = row['话题']
                total = row['总评论数']
                neg = row['负面评论数']
                pos = row['正面评论数']
                context_parts.append(f"- {topic}: 总评论{total}条，负面{neg/total*100:.1f}%，正面{pos/total*100:.1f}%")

        # ABSA
        if 'absa' in data:
            context_parts.append("\n【排外与歧视 - 属性分析】")
            for _, row in data['absa'].iterrows():
                attr = row['attribute']
                total = row['total_occurrence']
                neg = row['negative_occurrence']
                context_parts.append(f"- {attr}: 出现{total}次，负面占比{neg/total*100:.1f}%")

        # 热度突变点
        if 'heat_change' in data:
            context_parts.append("\n【热度突变点】")
            for _, row in data['heat_change'].head(5).iterrows():
                context_parts.append(f"- {row['话题']}: {row['突变季度']} 热度增长 {row['增长率']}")

        # 检索到的评论
        if retrieved_comments:
            context_parts.append("\n【相关评论示例】")
            for i, c in enumerate(retrieved_comments[:5]):
                context_parts.append(f"{i+1}. [{c['platform']}|{c['topic']}|👍{c['likes']}] {c['content'][:200]}...")

        # 知识图谱
        if any(kw in query for kw in ['排外', '歧视', '外地人', '本地人']) and 'kg' in data:
            context_parts.append("\n【排外与歧视知识图谱】")
            for _, row in data['kg'].head(10).iterrows():
                context_parts.append(f"- {row['主体']} --{row['关系']}--> {row['客体']} (权重:{row['加权权重']:.1f})")

        # 立场对比 - 使用重命名后的列名
        if 'stance' in data:
            context_parts.append("\n【平台立场对比】")
            stance_summary = data['stance'].groupby(['话题', '平台'])['认同人数'].sum().reset_index()
            for _, row in stance_summary.head(10).iterrows():
                context_parts.append(f"- {row['话题']} {row['平台']}: 认同人数 {row['认同人数']:.0f}")

        # 情感趋势
        if 'emotion_trend' in data and len(data['emotion_trend']) > 0:
            context_parts.append("\n【情感趋势摘要】")
            latest = data['emotion_trend'].iloc[-1]
            context_parts.append(f"- 最新季度({latest['quarter']})情感分数: 排外与歧视={latest.get('排外与歧视', 'N/A')}, 房价焦虑={latest.get('房价焦虑', 'N/A')}")

        return "\n".join(context_parts)

    def ask_question(query, context):
        system_prompt = """你是海派文化舆情分析专家。请基于提供的真实数据回答用户问题。
        要求：
        1. 必须引用数据中的具体数字和结论
        2. 如果涉及排外与歧视，要区分优越感、就业歧视、消费压力三个维度
        3. 回答简洁、清晰、有依据"""
        user_prompt = f"用户问题：{query}\n\n参考数据：\n{context}\n\n请基于以上数据回答。"
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"API 调用失败: {e}"

    with st.spinner("加载数据中..."):
        data = load_all_data()
        model = load_retrieval_model()
        st.success("数据加载完成")

    st.subheader("💡 示例问题")
    examples = [
        "排外与歧视话题中，哪个属性被提及最多？",
        "房价焦虑话题在哪个季度热度最高？",
        "B站和知乎在排外与歧视话题上的立场有什么不同？",
    ]
    cols = st.columns(3)
    for col, ex in zip(cols, examples):
        with col:
            if st.button(ex, use_container_width=True):
                st.session_state['rag_query'] = ex

    query = st.text_input("🔍 输入您的问题", value=st.session_state.get('rag_query', ''))

    if query:
        with st.spinner("思考中..."):
            retrieved = semantic_search(query, data['comments'], model, top_k=5)
            context = build_context(query, data, retrieved)
            with st.expander("📚 检索到的相关评论"):
                if retrieved:
                    for c in retrieved:
                        st.markdown(f"- [{c['platform']}|{c['topic']}|👍{c['likes']}] {c['content'][:150]}...")
                else:
                    st.info("未找到高度相关的评论")
            answer = ask_question(query, context)
            st.markdown("---")
            st.subheader("📝 回答")
            st.markdown(answer)

    with st.sidebar:
        st.markdown("### 📚 数据来源")
        st.markdown(f"- 评论总数: {len(data['comments']):,} 条（采样）")
        st.markdown(f"- 话题数: {len(data.get('topic_summary', []))} 个")
        st.markdown(f"- 知识图谱: {len(data.get('kg', []))} 条三元组")
# ==================== 底部 ====================
st.markdown("---")
st.caption("© 2026 NLP Group Project · 海派文化舆情分析系统")
