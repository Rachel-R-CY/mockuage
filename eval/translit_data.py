"""阶段 2 · 数据：Wikidata 英文名 ↔ 中文译名 → 清洗后的 (ARPAbet, 拼音, 汉字) 对。

输入：data/external/wikidata/*.csv（item,en,zh；由 SPARQL 查询 given name / family name 得到）
输出：data/external/wikidata/pairs.jsonl，每行一个英文名，含所有中文译名和 train/test 划分。

清洗规则：
- 英文：单个词、纯拉丁字母（如 Michael）
- 中文：2–8 个汉字，不含其他符号（排除韩文、假名、"·"等）
- 中文字数 ≤ 音素数（排除意译或明显不是音译的标签）
- 同一英文名的多个译名都保留，评估时命中任意一个都算对
- 按英文名的哈希划分 80/20，同一个名字不会同时出现在训练集和测试集
- 清洗（第二轮，见 docs/EVAL.md 阶段 2 错误分析）：
  - 去掉中文名的拼音拼写（英文正好等于中文标签的拼音，如 Tianning ↔ 天凝）：这不是音译
  - 去掉明显不是音译的标签（含"家族""王朝"等）
  - 标出 CMUdict 里有的名字（in_cmudict）：这些名字有词典里的英语读音，g2p 更可靠，
    来自其他语言、按原语言读音音译的名字也少一些。评估时单独报告这个子集。
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from pypinyin import Style, lazy_pinyin

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from english import ARPA_IPA, _g2p  # noqa: E402
from hanzi_table import HANZI  # noqa: E402

SRC = ROOT / "data" / "external" / "wikidata"
HAN = re.compile(r"^[一-鿿]{2,8}$")
EN = re.compile(r"^[A-Z][a-z]{1,15}$")
NOT_TRANSLIT = ("家族", "王朝", "公司", "氏族")


def split_of(name: str) -> str:
    return "test" if int(hashlib.md5(name.lower().encode()).hexdigest(), 16) % 5 == 0 else "train"


def main():
    zh_of: dict[str, set[str]] = defaultdict(set)
    n_raw = 0
    for f in sorted(SRC.glob("Q*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            n_raw += 1
            en, zh = (r.get("en") or "").strip(), (r.get("zh") or "").strip()
            if EN.match(en) and HAN.match(zh):
                zh_of[en].add(zh)
    g2p = _g2p()
    import nltk
    cmu = {w for w, _ in nltk.corpus.cmudict.entries()}
    out, drop_len, drop_py, drop_rom, drop_word = [], 0, 0, 0, 0
    for en in sorted(zh_of):
        arpa = [p for p in g2p(en) if re.sub(r"\d", "", p) in ARPA_IPA]
        golds = []
        for zh in sorted(zh_of[en]):
            py = lazy_pinyin(zh, style=Style.NORMAL, v_to_u=False)
            if "".join(py) == en.lower().replace("v", "u") or "".join(py) == en.lower():
                drop_rom += 1  # 中文名的拼音拼写
                continue
            if any(w in zh for w in NOT_TRANSLIT):
                drop_word += 1
                continue
            if len(zh) > len(arpa):
                drop_len += 1
                continue
            if not all(p in HANZI for p in py):
                drop_py += 1
                continue
            golds.append({"zh": zh, "pinyin": py})
        if golds and arpa:
            out.append({"en": en, "arpa": arpa, "gold": golds, "split": split_of(en), "in_cmudict": en.lower() in cmu})
    with open(SRC / "pairs.jsonl", "w", encoding="utf-8") as fo:
        for o in out:
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")
    ntr = sum(o["split"] == "train" for o in out)
    print(f"raw rows {n_raw} · english names with a Han label {len(zh_of)}")
    print(f"dropped labels: pinyin spelling of a Chinese name {drop_rom}, not a transliteration {drop_word}, "
          f"more chars than phones {drop_len}, pinyin not in syllable table {drop_py}")
    print(f"kept names {len(out)} (train {ntr} / test {len(out) - ntr}), labels {sum(len(o['gold']) for o in out)}, "
          f"in CMUdict {sum(o['in_cmudict'] for o in out)}")


if __name__ == "__main__":
    main()
