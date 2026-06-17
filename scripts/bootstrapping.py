"""
知识图谱构建 - 最终版 Bootstrapping + 实体修复 + 强力文本预处理
1. 实体扩展（基于依存句法 + 向量相似度）
2. 文本预处理：合并“XX人士”、“XX 人士”为完整词
3. 后处理实体修复（丢弃“人士”等碎片，合并同义词）
4. 关系词白名单（只保留排外相关动词，减少噪声）
5. 输出 CSV 和 Pyvis 图谱
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import networkx as nx
from pyvis.network import Network
import os
import math
import webbrowser
import re
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==================== 配置 ====================
DATA_FILE = 'data/聚类结果/merged/merged_data_final.csv'
ABSA_EXPLODED_FILE = 'data/可视化数据/absa_analysis_final/absa_multilabel_exploded.csv'
OUTPUT_DIR = 'data/聚类结果/kg_analysis'
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PYVIS = os.path.join(OUTPUT_DIR, 'kg_final.html')
OUTPUT_CSV = os.path.join(OUTPUT_DIR, 'kg_edges_final.csv')

EMOTION_SCORE = {1: 1.0, 2: 0.0, 3: 0.5, 4: 0.2}

# 种子实体（包含常见修饰+人士）
SEED_ENTITIES = {"上海人", "外地人", "本地人", "房子", "车子", "物价", "上海人士", "外地人士", "本地人士"}
# 种子关系词（排外相关）
SEED_RELATIONS = {"排外", "歧视", "看不起", "优越感", "讨厌", "排斥", "鄙视"}

STOP_WORDS = set("我们 你们 他们 它们 这个 那个 什么 怎么 可以 没有 已经 还是 因为 所以 但是 如果 觉得 感觉 知道 看到 听说 一个 不是 就是 而且 并且 或者 虽然 然而 这样 那样 这些 那些 那种 这种 东西 自己 人家 别人 大家 事情 地方 时候 时间 一点 一些 一下".split())

ENTITY_SIM_THRESH = 0.8
RELATION_SIM_THRESH = 0.85
NEW_ENTITY_MIN_COUNT = 2
NEW_RELATION_MIN_COUNT = 2
EDGE_MIN_WEIGHT = 2.0
EDGE_MIN_COUNT = 2

ATTRIBUTE_COLORS = {
    "优越感": "#FF9800",
    "就业歧视": "#F44336",
    "消费压力": "#2196F3"
}

# ==================== 文本预处理函数（合并“XX人士”）====================
def preprocess_text(text):
    """合并“XX人士”或“XX 人士”（可能有空格），防止分词出单独的“人士”"""
    # 合并“XX人士”或“XX 人士”
    text = re.sub(r'([\u4e00-\u9fa5]{1,4})\s*(人士)', r'\1\2', text)
    # 合并“上海 人” → “上海人”
    text = re.sub(r'([\u4e00-\u9fa5]{2,4})\s+人', r'\1人', text)
    return text

# ==================== 加载模型 ====================
print("加载 spaCy 中文模型...")
nlp = spacy.load("zh_core_web_sm")
print("加载 Sentence-BERT 模型...")
try:
    sbert = SentenceTransformer('./models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
except:
    sbert = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def get_combined_text(row):
    title = str(row.get('title', ''))
    comment = str(row.get('clean_content', ''))
    if title and len(title) > 5:
        return title + " " + comment
    return comment

def compute_weight(emotion_id, like_count):
    sentiment = EMOTION_SCORE.get(emotion_id, 0.5)
    return sentiment * math.log(like_count + 2)

def extract_candidate_entities_by_dep(doc):
    candidates = []
    for token in doc:
        if token.dep_ in ("nsubj", "nsubjpass", "dobj", "pobj"):
            if len(token.text) >= 2 and token.text not in STOP_WORDS:
                candidates.append(token.text)
    return list(set(candidates))

def extract_triples_by_dep(doc, entities, relation_words):
    triples = []
    for token in doc:
        if token.text in relation_words and token.pos_ in ("VERB", "NOUN"):
            subj = None
            for child in token.children:
                if child.dep_ in ("nsubj", "nsubjpass"):
                    subj = child.text
                    break
            obj = None
            for child in token.children:
                if child.dep_ in ("dobj", "pobj"):
                    obj = child.text
                    break
            if subj and obj and subj in entities and obj in entities:
                triples.append((subj, token.text, obj))
    return triples

def extract_triples_by_relation_match(text, entities, relation_words, max_dist=40):
    triples = []
    rel_spans = []
    for rel in relation_words:
        for m in re.finditer(re.escape(rel), text):
            rel_spans.append((m.start(), m.end(), rel))
    if not rel_spans:
        return triples
    entity_spans = []
    for ent in entities:
        for m in re.finditer(re.escape(ent), text):
            entity_spans.append((m.start(), m.end(), ent))
    if not entity_spans:
        return triples
    for rel_start, rel_end, rel_word in rel_spans:
        prev = [e for e in entity_spans if e[1] <= rel_start]
        if not prev:
            continue
        subj = max(prev, key=lambda x: x[1])[2]
        next_ = [e for e in entity_spans if e[0] >= rel_end]
        if not next_:
            continue
        obj = min(next_, key=lambda x: x[0])[2]
        if (rel_start - max(prev, key=lambda x: x[1])[1]) > max_dist:
            continue
        if (min(next_, key=lambda x: x[0])[0] - rel_end) > max_dist:
            continue
        if subj != obj:
            triples.append((subj, rel_word, obj))
    return triples

# ==================== 加载数据 ====================
print("加载主数据...")
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')
df_exclusion = df[df['unified_name'] == '排外与歧视'].copy()
print(f"排外评论数: {len(df_exclusion)}")

print("加载 ABSA 属性数据...")
absa_df = pd.read_csv(ABSA_EXPLODED_FILE, encoding='utf-8-sig')
absa_df = absa_df[absa_df['attribute'].isin(['优越感','就业歧视','消费压力'])]
attr_map = defaultdict(list)
for _, row in absa_df.iterrows():
    attr_map[row['comment_id']].append(row['attribute'])

texts, weights, attrs_list = [], [], []
for _, row in df_exclusion.iterrows():
    attrs = attr_map.get(row['comment_id'], [])
    if not attrs:
        continue
    text = get_combined_text(row)
    if len(text) < 5:
        continue
    # 预处理
    text = preprocess_text(text)
    texts.append(text)
    weights.append(compute_weight(row.get('emotion_label_id', 3), row.get('like_count', 0)))
    attrs_list.append(attrs)
print(f"有效评论: {len(texts)}")

# ==================== Bootstrapping 初始化 ====================
entities = set(SEED_ENTITIES)
relation_words = set(SEED_RELATIONS)
entity_list = list(entities)
entity_emb = sbert.encode(entity_list, normalize_embeddings=True) if entity_list else None
relation_list = list(relation_words)
relation_emb = sbert.encode(relation_list, normalize_embeddings=True) if relation_list else None
candidate_entity_cnt, candidate_relation_cnt = Counter(), Counter()

for iteration in range(3):
    print(f"\n=== Bootstrapping 迭代 {iteration+1} ===")
    new_entities, new_relations = [], []
    for text in texts[:500]:
        doc = nlp(text)
        cand_ents = extract_candidate_entities_by_dep(doc)
        if cand_ents and entity_emb is not None:
            cand_emb = sbert.encode(cand_ents, normalize_embeddings=True)
            sim = cosine_similarity(cand_emb, entity_emb).max(axis=1)
            for j, ent in enumerate(cand_ents):
                if sim[j] > ENTITY_SIM_THRESH and ent not in entities:
                    candidate_entity_cnt[ent] += 1
                    if candidate_entity_cnt[ent] >= NEW_ENTITY_MIN_COUNT:
                        new_entities.append(ent)
        verbs = [token.text for token in doc if token.pos_ == "VERB" and len(token.text) >= 2 and token.text not in STOP_WORDS]
        if verbs and relation_emb is not None:
            verb_emb = sbert.encode(verbs, normalize_embeddings=True)
            sim_rel = cosine_similarity(verb_emb, relation_emb).max(axis=1)
            for j, verb in enumerate(verbs):
                if sim_rel[j] > RELATION_SIM_THRESH and verb not in relation_words:
                    candidate_relation_cnt[verb] += 1
                    if candidate_relation_cnt[verb] >= NEW_RELATION_MIN_COUNT:
                        new_relations.append(verb)
    if new_entities:
        entities.update(new_entities)
        entity_emb = sbert.encode(list(entities), normalize_embeddings=True)
        print(f"  新增实体: {list(set(new_entities))[:10]}...")
    if new_relations:
        relation_words.update(new_relations)
        relation_emb = sbert.encode(list(relation_words), normalize_embeddings=True)
        print(f"  新增关系: {list(set(new_relations))[:10]}...")
    if not new_entities and not new_relations:
        break

print(f"\n最终实体数: {len(entities)}")
print(f"关系数: {len(relation_words)}")

# ==================== 抽取三元组 ====================
triple_data = defaultdict(lambda: {"weight": 0.0, "count": 0, "attributes": set()})
for i, text in enumerate(texts):
    doc = nlp(text)
    for s, p, o in extract_triples_by_dep(doc, entities, relation_words):
        if s in STOP_WORDS or o in STOP_WORDS or s == o:
            continue
        key = (s, p, o)
        triple_data[key]['weight'] += weights[i]
        triple_data[key]['count'] += 1
        triple_data[key]['attributes'].update(attrs_list[i])
    for s, p, o in extract_triples_by_relation_match(text, entities, relation_words):
        if s in STOP_WORDS or o in STOP_WORDS or s == o:
            continue
        key = (s, p, o)
        triple_data[key]['weight'] += weights[i]
        triple_data[key]['count'] += 1
        triple_data[key]['attributes'].update(attrs_list[i])

# ==================== 实体修复和过滤 ====================
def clean_entity(ent):
    # 丢弃明确的分词错误碎片和孤立的“人士”
    if ent in {"地人", "人\"", "土老登", "完醍", "醐灌顶", "人士"}:
        return None
    if len(ent) < 2:
        return None
    # 归一化同义词
    ent = re.sub(r'上海本地人|老上海人|正宗上海人', '上海人', ent)
    ent = re.sub(r'本地土著', '本地人', ent)
    ent = re.sub(r'外来人口|外省人', '外地人', ent)
    return ent

filtered = []
for (s, r, o), data in triple_data.items():
    if data['weight'] >= EDGE_MIN_WEIGHT and data['count'] >= EDGE_MIN_COUNT:
        attrs = [a for a in data['attributes'] if a in ATTRIBUTE_COLORS]
        if not attrs:
            continue
        s_clean = clean_entity(s)
        o_clean = clean_entity(o)
        if s_clean is None or o_clean is None:
            continue
        if s_clean == o_clean:
            continue
        filtered.append((s_clean, r, o_clean, data['weight'], data['count'], ','.join(sorted(attrs))))

# 合并相同三元组
merged = defaultdict(lambda: {"weight": 0.0, "count": 0, "attributes": set()})
for s, r, o, w, cnt, attr in filtered:
    key = (s, r, o)
    merged[key]['weight'] += w
    merged[key]['count'] += cnt
    merged[key]['attributes'].update(attr.split(','))
final = [(s, r, o, d['weight'], d['count'], ','.join(sorted(d['attributes']))) for (s, r, o), d in merged.items()]
final.sort(key=lambda x: x[3], reverse=True)

print(f"\n清洗后有效边数: {len(final)}")
print("前30条边：")
for s, r, o, w, cnt, attr in final[:30]:
    print(f"  {s} --{r}[{attr}]--> {o}  (权重={w:.3f}, 频次={cnt})")

# ==================== 保存 ====================
if final:
    edges_df = pd.DataFrame(final, columns=['主体', '关系', '客体', '加权权重', '频次', 'ABSA属性'])
    edges_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n✅ CSV 保存: {OUTPUT_CSV}")
    
    G = nx.DiGraph()
    for s, r, o, w, cnt, attr_str in final[:80]:
        attr_list = attr_str.split(',')
        color = ATTRIBUTE_COLORS.get(attr_list[0], "#9E9E9E") if len(attr_list) == 1 else "#9E9E9E"
        dash = len(attr_list) > 1
        G.add_node(s, color="#4CAF50")
        G.add_node(o, color="#F44336")
        width = 1 + min(w/3, 5)
        G.add_edge(s, o, label=f"{r} ({attr_str})", title=f"权重:{w:.1f}, 频次:{cnt}", width=width, color=color, dashes=dash)
    
    net = Network(height="750px", width="100%", directed=True, font_color="black")
    for node, attr in G.nodes(data=True):
        net.add_node(node, label=node, color=attr['color'])
    for s, o, data in G.edges(data=True):
        net.add_edge(s, o, label=data['label'], title=data['title'], arrows='to', width=data['width'], color=data['color'], dashes=data['dashes'])
    net.save_graph(OUTPUT_PYVIS)
    webbrowser.open(f'file://{os.path.abspath(OUTPUT_PYVIS)}')
    print(f"✅ 图谱已生成: {OUTPUT_PYVIS}")
else:
    print("❌ 没有符合条件的边")