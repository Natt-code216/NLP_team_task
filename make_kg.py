import pandas as pd
import jieba.posseg as pseg
from pyvis.network import Network
from collections import Counter

print("=== 知识图谱：从真实评论提取冲突关系 ===")

# 核心冲突动词 — 只从这些动词的句子中提取
CONFLICT_VERBS = [
    '看不起', '歧视', '排斥', '鄙视', '排外', '排挤', '讨厌', '反感',
    '嘲笑', '讽刺', '羞辱', '欺负', '打压', '贬低', '诋毁',
    '骂', '针对', '孤立', '抗拒', '抵制',
    '包容', '接纳', '维护', '保护',
]

DATA_FILE = 'data/merged_data_final.csv'
TOP_N = 20


def find_subj_obj_near_verb(text, verb_pos, verb_len):
    """找动词前后的名词实体"""
    words = list(pseg.cut(text))

    # 找动词前面的主语
    subj = None
    for i in range(len(words) - 1, -1, -1):
        w, flag = words[i]
        if flag.startswith('n') and len(w.strip()) >= 2:
            subj = w.strip()
            break

    # 找动词后面的宾语
    obj = None
    for i in range(len(words)):
        w, flag = words[i]
        if flag.startswith('n') and len(w.strip()) >= 2:
            obj = w.strip()
            break

    return subj, obj


# 垃圾实体过滤
BAD_WORDS = {
    '人', '东西', '事情', '情况', '问题', '方面', '时候', '地方',
    '我', '你', '他', '她', '我们', '你们', '他们',
    '自己', '别人', '人家', '大家', '这个', '那个',
    '感觉', '想法', '观点', '意思', '方式', '方法', '行为',
    '公司', '企业', '工厂', '国家', '政府', '政策', '社会',
    '城市', '地区', '全国', '世界', '以前', '现在',
    '文章', '评论', '帖子', '视频', '作文', '题目', '例子', '典型',
    '原因', '素质', '声音', '概念', '道德', '信息', '印象', '刻板',
    '极端', '变态', '世纪', '意义', '表面', '基本', '原因',
    '长大', '小时候', '现代性', '仇富', '排号', '个人行为',
    '爸爸', '妈妈', '素质', '声音', '结果', '婚恋',
    '有点', '印记', '游园', '成绩', '上学', '老拳', '心理',
}


def ok(word):
    if not word or len(word) < 2:
        return False
    if word in BAD_WORDS:
        return False
    if all(c in '0123456789.,%年月日时分秒个十百千万亿' for c in word):
        return False
    return True


# ==================== 加载数据 ====================
df = pd.read_csv(DATA_FILE, encoding='utf-8-sig')

# 取排外与歧视相关的评论
if 'is_exclusion' in df.columns:
    texts = df[df['is_exclusion'] == True]['clean_content'].dropna().tolist()
else:
    texts = []
if 'unified_name' in df.columns:
    extra = df[df['unified_name'] == '排外与歧视']['clean_content'].dropna().tolist()
    texts = list(set(texts + extra))

texts = [t for t in texts if isinstance(t, str) and len(t) >= 10]
print(f"排外相关评论: {len(texts)} 条")


# ==================== 提取 ====================
triples = Counter()

for idx, text in enumerate(texts):
    for verb in CONFLICT_VERBS:
        pos = text.find(verb)
        if pos == -1:
            continue

        words = list(pseg.cut(text))

        # 找动词索引
        char_idx = 0
        verb_word_idx = -1
        for wi, (w, flag) in enumerate(words):
            if flag.startswith('v'):
                w_clean = w.strip()
                if char_idx <= pos <= char_idx + len(w):
                    if verb in w_clean or w_clean in verb or w_clean == verb:
                        verb_word_idx = wi
                        break
            char_idx += len(w)

        if verb_word_idx < 0:
            continue

        # 找前面的名词(主语)
        subj = None
        for i in range(verb_word_idx - 1, max(verb_word_idx - 15, -1), -1):
            w, flag = words[i]
            if flag.startswith('n') and ok(w.strip()):
                subj = w.strip()
                break

        # 找后面的名词(宾语)
        obj = None
        for i in range(verb_word_idx + 1, min(verb_word_idx + 15, len(words))):
            w, flag = words[i]
            if flag.startswith('n') and ok(w.strip()):
                obj = w.strip()
                break

        if subj and obj and subj != obj:
            triples[(subj, verb, obj)] += 1


print(f"提取到 {len(triples)} 个三元组")

top = triples.most_common(TOP_N)

# 输出到文件方便查看
with open('_kg_results.txt', 'w', encoding='utf-8-sig') as f:
    f.write(f"=== Top {TOP_N} 冲突三元组 ===\n\n")
    for i, ((s, v, o), c) in enumerate(top):
        line = f"{i+1:2d}. ({s}, {v}, {o})  频次: {c}"
        print(line)
        f.write(line + '\n')

# ==================== 构建图谱 ====================
print("\n构建知识图谱...")

net = Network(height='800px', width='100%', bgcolor='#ffffff', font_color='black')

counts = [c for _, c in top]
c_min, c_max = min(counts), max(counts)

for (subj, pred, obj), count in top:
    sz = 14 + (count - c_min) / (c_max - c_min + 0.1) * 22
    ew = 1 + (count - c_min) / (c_max - c_min + 0.1) * 5

    net.add_node(subj, label=subj, title=subj, color='#FF6B6B', size=sz)
    net.add_node(obj, label=obj, title=obj, color='#4ECDC4', size=sz)
    net.add_edge(subj, obj, title=f"{subj}{pred}{obj}({count}次)",
                 label=pred, value=ew, color='#999999',
                 arrows={'to': {'enabled': True, 'scaleFactor': 0.5}})

net.set_options("""
{
  "physics": {
    "barnesHut": {
      "gravitationalConstant": -2000,
      "centralGravity": 0.3,
      "springLength": 200,
      "springConstant": 0.04,
      "damping": 0.09
    },
    "minVelocity": 0.75
  },
  "edges": {
    "font": {"size": 13, "color": "#555555", "face": "Microsoft YaHei"},
    "smooth": {"type": "continuous"}
  },
  "nodes": {
    "font": {"size": 15, "face": "Microsoft YaHei"}
  },
  "interaction": {
    "hover": true,
    "tooltipDelay": 50,
    "navigationButtons": true
  }
}
""")

net.show('knowledge_graph.html', notebook=False)
print("完成: knowledge_graph.html")
