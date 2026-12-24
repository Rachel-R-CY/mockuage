"""声调选字 · 候选字表：拼音 → [(字, 声调, 在音译里出现的次数)]。

来源：
1. Wikidata 人名音译（训练集）里实际用过的字，也就是读者熟悉的"音译用字"（translit=1）
2. 常用字：jieba 词典里单字词频最高的字（translit=0）。只靠音译用字的话，大多数音节只有一种声调可选
3. 手写表 hanzi_table.HANZI 里的默认字
过滤：
- 简体（能用 GB2312 编码）
- 这个字最常用的读音（pypinyin 默认读音）就是要的拼音，避免多音字被念错
- 音译用字按出现次数分档（tones.py：≥3 次不罚，1–2 次轻罚，常用字但没在音译里用过重罚）
- 去掉意思不好的字，和带明显性别色彩的女性名用字（娜、妮、莎…）
输出：backend/hanzi_candidates.json
运行：.venv/bin/python eval/build_hanzi_candidates.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pypinyin import Style, pinyin

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from hanzi_table import HANZI  # noqa: E402

PAIRS = ROOT / "data" / "external" / "wikidata" / "pairs.jsonl"
OUT = ROOT / "backend" / "hanzi_candidates.json"
MIN_COUNT = 1  # 音译里出现过就收；熟悉程度用次数在 tones.py 里分档
COMMON_TOP = 2500  # 取 jieba 单字词频前 2500 的字
BAD = set("死尸屎病鬼毒杀癌疯奴贱蛆粪屁臭丑骚淫妓坟葬哭痛残败亡灾祸凶恶奸贼盗骗愚蠢呆傻")
FEMININE = set("娜妮莎丽娅莉琳黛蒂珊茜婷婉媛嫣姬娇妍娟姗")
# 只对"常用字"来源再排除：虚词、代词、语气词等，当谐音字读起来别扭或容易误解
FUNCTION = set("的了吗呢吧啊啦呀哦嘛么他她它你我您们是在有这那个就也都和与及或被把给让从对向")


def reading(ch: str) -> tuple[str, int] | None:
    r = pinyin(ch, style=Style.TONE3, heteronym=False, neutral_tone_with_five=True)[0][0]
    if not r or not r[-1].isdigit():
        return None
    return r[:-1].replace("ü", "v"), int(r[-1])


def simplified(ch: str) -> bool:
    try:
        ch.encode("gb2312")
        return True
    except UnicodeEncodeError:
        return False


def main():
    cnt: Counter = Counter()
    for line in open(PAIRS, encoding="utf-8"):
        o = json.loads(line)
        if o["split"] != "train":
            continue
        for g in o["gold"]:
            cnt.update(g["zh"])
    import jieba
    freq: Counter = Counter()
    with open(Path(jieba.__file__).parent / "dict.txt", encoding="utf-8") as f:
        for line in f:
            w, n = line.split()[:2]
            if len(w) == 1:
                freq[w] = int(n)
    common = [ch for ch, _ in freq.most_common(COMMON_TOP)]

    def ok(ch):
        return simplified(ch) and ch not in BAD and ch not in FEMININE

    # 每个候选：[字, 声调, 是否音译用字, 音译次数, 常用字排名]
    rank = {ch: i for i, ch in enumerate(common)}
    cand: dict[str, dict] = defaultdict(dict)
    for ch, n in cnt.items():
        r = reading(ch)
        if n >= MIN_COUNT and ok(ch) and r and r[0] in HANZI:
            cand[r[0]][ch] = [ch, r[1], 1, n, rank.get(ch, COMMON_TOP)]
    for ch in common:
        r = reading(ch)
        if ok(ch) and ch not in FUNCTION and r and r[1] != 5 and r[0] in HANZI and ch not in cand[r[0]]:
            cand[r[0]][ch] = [ch, r[1], 0, cnt.get(ch, 0), rank[ch]]
    for py, ch in HANZI.items():  # 手写表的默认字一定在候选里
        if ch not in cand[py]:
            r = reading(ch)
            cand[py][ch] = [ch, r[1] if r and r[0] == py else 0, 1, cnt.get(ch, 0), rank.get(ch, COMMON_TOP)]
    cand = {py: sorted(d.values(), key=lambda c: (-c[2], -c[3], c[4])) for py, d in cand.items()}
    OUT.write_text(json.dumps(dict(sorted(cand.items())), ensure_ascii=False, indent=0), encoding="utf-8")
    tones = Counter(len({c[1] for c in v}) for v in cand.values())
    print(f"pinyin syllables {len(cand)} · candidates {sum(len(v) for v in cand.values())}")
    print("syllables by number of distinct tones available:", dict(sorted(tones.items())))
    for py in ["te", "si", "ke", "er", "de", "la", "li", "ma", "na", "ka", "ta", "duo", "ga", "ni"]:
        print(f"  {py:4s}", cand.get(py, [])[:6])


if __name__ == "__main__":
    main()
