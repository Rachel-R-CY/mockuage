"""中文输入功能 · 翻译评估（Tatoeba 口语短句）。

数据：Tatoeba 官方导出（CC-BY 2.0 FR），放在 data/external/tatoeba/（不进 git）：
  per_language/cmn/cmn-{eng,jpn}_links.tsv.bz2、cmn/eng/jpn_sentences.tsv.bz2
抽样：简体中文、4–20 个字的句子（接近旅行口语），每个语言随机 N 句，固定随机种子。
指标：
- chrF（译文 vs 人工参考译文；一个中文句子有多个参考时取最高分）。日语按字符计算，不需要分词。
- 回译 chrF：把译文再译回中文，和原句比较。这是 App 里给用户核对意思的那一步，能看出它多可靠。
注意：opus-mt 的训练数据 OPUS 本身包含 Tatoeba，所以英语的分数可能偏乐观。

运行：.venv/bin/python eval/mt_eval.py [--n 300]
"""
from __future__ import annotations

import argparse
import bz2
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import translate  # noqa: E402

D = ROOT / "data" / "external" / "tatoeba"
OUT = ROOT / "eval" / "results"
TLANG = {"en": "eng", "ja": "jpn"}


def read_sentences(code: str) -> dict[str, str]:
    with bz2.open(D / f"{code}_sentences.tsv.bz2", "rt", encoding="utf-8") as f:
        return {r[0]: r[2] for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 3}


def simplified(s: str) -> bool:
    try:
        s.encode("gb2312")
        return True
    except UnicodeEncodeError:
        return False


def pairs(lang: str, n: int, cmn: dict[str, str]) -> list[tuple[str, list[str]]]:
    tgt = read_sentences(TLANG[lang])
    refs: dict[str, list[str]] = defaultdict(list)
    with bz2.open(D / f"cmn-{TLANG[lang]}_links.tsv.bz2", "rt") as f:
        for a, b in csv.reader(f, delimiter="\t"):
            if a in cmn and b in tgt:
                refs[a].append(tgt[b])
    ids = sorted(i for i in refs if 4 <= len(cmn[i]) <= 20 and simplified(cmn[i]))
    random.Random(0).shuffle(ids)
    return [(cmn[i], refs[i]) for i in ids[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    cmn = read_sentences("cmn")
    chrf = CHRF()
    lines = [f"Translation · Tatoeba short sentences (simplified Chinese, 4–20 chars), n = {args.n} per language",
             "chrF 0–100, higher is better; ± = 95% bootstrap CI over sentences"]
    rng = np.random.default_rng(0)
    examples = []
    for lang in ("en", "ja"):
        data = pairs(lang, args.n, cmn)
        src = [s for s, _ in data]
        t0 = time.time()
        hyp = []
        for k in range(0, len(src), 16):
            hyp += translate.translate(src[k:k + 16], lang)
        back = []
        for k in range(0, len(hyp), 16):
            back += translate.translate(hyp[k:k + 16], lang, back=True)
        secs = (time.time() - t0) / len(src)
        fwd = np.array([max(chrf.sentence_score(h, [r]).score for r in refs) for h, (_, refs) in zip(hyp, data)])
        bk = np.array([chrf.sentence_score(b, [s]).score for b, s in zip(back, src)])

        def ci(v):
            boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            return 1.96 * np.std(boots)
        lines.append(f"\n[zh → {lang}] engine {translate.ENGINE_NAME[lang]} · n = {len(data)} · "
                     f"{secs:.2f} s/sentence (translate + back-translate, CPU)")
        lines.append(f"  chrF vs human reference         {fwd.mean():5.1f} ± {ci(fwd):.1f}")
        lines.append(f"  back-translation chrF vs source {bk.mean():5.1f} ± {ci(bk):.1f}")
        lines.append(f"  corr(back-translation, forward)  {np.corrcoef(fwd, bk)[0, 1]:.2f}  "
                     f"(does a bad back-translation flag a bad translation?)")
        for i in np.argsort(fwd)[:8]:
            examples.append(f"  [{lang}] {src[i]} → {hyp[i]}  | ref {data[i][1][0]}  | back {back[i]}  (chrF {fwd[i]:.0f})")
    lines.append("\nworst examples:")
    lines += examples
    (OUT / "mt_eval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
