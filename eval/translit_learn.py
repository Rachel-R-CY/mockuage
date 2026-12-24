"""阶段 2 · 从人名音译数据里学"音素段 → 拼音音节"的映射，并和手写规则比较。

模型（joint-sequence / multigram，类似 G2P 里的 graphone 模型）：
- 一个英文名的音素序列被切成连续的段，每段对应中文译名里的一个音节；每段最多含一个元音。
- 学的是联合概率 θ(段, 拼音)。段长 1–MAXSEG 个音素，每个音节至少对应 1 个音素。
- 用 EM（前向-后向）在所有可能的切分上求期望计数，不需要人工标注的对齐。
- 剪枝：期望次数低于 min_count 的单元删掉（否则只出现一次的长单元会被 Viterbi 偏爱）。
- 解码：Viterbi 找 Σ log θ + λ·音节数 最大的切分。min_count 和 λ 在训练集里留出的 dev 上调。
- 汉字：每个拼音选训练集里最常用的字，没见过的拼音退回手写用字表。

评估（测试集，按英文名划分，和训练集不重叠；有多个译名时取最接近的一个）：
- 音节数正确率、拼音全对率、拼音音节错误率 (SER = 编辑距离 / 音节数)、汉字全对率

运行：.venv/bin/python eval/translit_data.py && .venv/bin/python eval/translit_learn.py
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from english import transliterate_arpa  # noqa: E402
from hanzi_table import HANZI  # noqa: E402

PAIRS = ROOT / "data" / "external" / "wikidata" / "pairs.jsonl"
MODEL_OUT = ROOT / "backend" / "translit_model.json"
REPORT = ROOT / "eval" / "results" / "translit_report.txt"
MAXSEG = 4
VOWEL_TOK = {"AA", "AE", "AH", "AX", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
EM_ITERS = 15


def tokens(arpa: list[str]) -> list[str]:
    """去掉重音，只保留弱读 AH0 → AX（schwa 的写法和重读 AH 很不一样）。"""
    out = []
    for p in arpa:
        b = re.sub(r"\d", "", p)
        out.append("AX" if p == "AH0" else b)
    return out


def seg_ok(seg: list[str]) -> bool:
    """一个汉字音节最多对应一个元音（防止 EM 把多个音节粘成一段）。"""
    return sum(p in VOWEL_TOK for p in seg) <= 1


def edit(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


# ---------------------------------------------------------------- EM
def em(train: list[tuple[list[str], list[str], float]], iters: int = EM_ITERS, min_count: float = 0.0, verbose=True):
    theta: dict[tuple, float] = defaultdict(lambda: 1.0)  # 第一轮：所有切分等权
    for it in range(iters):
        counts: dict[tuple, float] = defaultdict(float)
        ll = 0.0
        for ph, sy, w in train:
            n, m = len(ph), len(sy)
            segs = {(i, k): " ".join(ph[i:i + k]) for i in range(n) for k in range(1, MAXSEG + 1)
                    if i + k <= n and seg_ok(ph[i:i + k])}
            alpha = [[0.0] * (m + 1) for _ in range(n + 1)]
            alpha[0][0] = 1.0
            for i in range(1, n + 1):
                for j in range(1, min(i, m) + 1):
                    s = 0.0
                    for k in range(1, min(MAXSEG, i) + 1):
                        if alpha[i - k][j - 1] and (i - k, k) in segs:
                            s += alpha[i - k][j - 1] * theta[(segs[(i - k, k)], sy[j - 1])]
                    alpha[i][j] = s
            Z = alpha[n][m]
            if Z <= 0:
                continue
            ll += w * math.log(Z)
            beta = [[0.0] * (m + 1) for _ in range(n + 1)]
            beta[n][m] = 1.0
            for i in range(n - 1, -1, -1):
                for j in range(m - 1, -1, -1):
                    s = 0.0
                    for k in range(1, min(MAXSEG, n - i) + 1):
                        if beta[i + k][j + 1] and (i, k) in segs:
                            t = theta[(segs[(i, k)], sy[j])]
                            s += t * beta[i + k][j + 1]
                            if alpha[i][j]:
                                counts[(segs[(i, k)], sy[j])] += w * alpha[i][j] * t * beta[i + k][j + 1] / Z
                    beta[i][j] = s
        if it >= 2 and min_count:  # 前几轮先让计数稳定，再剪掉期望次数太少的单元
            counts = {k: v for k, v in counts.items() if v >= min_count}
        tot = sum(counts.values())
        theta = defaultdict(float, {k: v / tot for k, v in counts.items() if v / tot > 1e-7})
        if verbose: print(f"  EM iter {it + 1:2d}  log-likelihood {ll:10.1f}  units {len(theta)}")
    return dict(theta)


class Learned:
    def __init__(self, theta: dict, hanzi: dict, lam: float = 0.0):
        self.lam = lam
        self.hanzi = hanzi
        self.by_seg: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for (seg, syl), p in theta.items():
            self.by_seg[seg].append((math.log(p), syl))
        for seg in self.by_seg:
            self.by_seg[seg].sort(reverse=True)

    def decode(self, arpa: list[str]) -> list[dict]:
        ph = tokens(arpa)
        n = len(ph)
        best = [-math.inf] * (n + 1)
        back = [None] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] == -math.inf:
                continue
            for k in range(1, min(MAXSEG, n - i) + 1):
                opts = self.by_seg.get(" ".join(ph[i:i + k]))
                if not opts:
                    continue
                lp, syl = opts[0]
                sc = best[i] + lp + self.lam
                if sc > best[i + k]:
                    best[i + k], back[i + k] = sc, (i, syl)
        if best[n] == -math.inf:
            return transliterate_arpa(arpa)  # 有没见过的音素组合：退回手写规则
        out, j = [], n
        while j > 0:
            i, syl = back[j]
            vowel = any(p in VOWEL_TOK for p in ph[i:j])
            out.append({"start": i, "end": j, "pinyin": syl, "light": not vowel,
                        "hanzi": self.hanzi.get(syl, HANZI.get(syl, "?"))})
            j = i
        return out[::-1]



def hand(arpa):
    return transliterate_arpa(arpa, weight=0.0)


def evaluate(system, data) -> dict:
    syl_ok = py_ok = zh_ok = 0
    ser_num = ser_den = 0
    for o in data:
        out = system(o["arpa"])
        py = [s["pinyin"] for s in out]
        zh = "".join(s["hanzi"] for s in out)
        g = min(o["gold"], key=lambda g: edit(py, g["pinyin"]) / len(g["pinyin"]))
        e = edit(py, g["pinyin"])
        syl_ok += len(py) == len(g["pinyin"])
        py_ok += e == 0
        zh_ok += any(zh == x["zh"] for x in o["gold"])
        ser_num += e
        ser_den += len(g["pinyin"])
    n = len(data)
    return {"syl_count": syl_ok / n, "pinyin_exact": py_ok / n, "ser": ser_num / ser_den, "hanzi_exact": zh_ok / n}


def save_model(theta, hz, mc, lam, w):
    MODEL_OUT.write_text(json.dumps({"maxseg": MAXSEG, "min_count": mc, "lambda": lam, "hybrid_weight": w,
                                     "hanzi": hz, "theta": {f"{s}|{y}": round(p, 8) for (s, y), p in theta.items()}},
                                    ensure_ascii=False), encoding="utf-8")


def main():
    data = [json.loads(l) for l in open(PAIRS, encoding="utf-8")]
    train = [o for o in data if o["split"] == "train"]
    test = [o for o in data if o["split"] == "test"]
    random.Random(0).shuffle(train)
    dev, fit = train[:800], train[800:]

    def examples(rows):
        return [(tokens(o["arpa"]), g["pinyin"], 1 / len(o["gold"])) for o in rows for g in o["gold"]
                if len(g["pinyin"]) <= len(o["arpa"])]

    def char_table(rows):
        c: dict[str, Counter] = defaultdict(Counter)
        for o in rows:
            for g in o["gold"]:
                for ch, p in zip(g["zh"], g["pinyin"]):
                    c[p][ch] += 1
        return {p: cnt.most_common(1)[0][0] for p, cnt in c.items()}

    print(f"names: fit {len(fit)} · dev {len(dev)} · test {len(test)}")
    print("tune (min_count, λ) on dev …")
    hz = char_table(fit)
    dev_ser = {}
    for mc in [0, 1, 2, 4, 8]:
        th = em(examples(fit), min_count=mc, verbose=False)
        for lam in [-1, 0, 0.5, 1, 2]:
            dev_ser[(mc, lam)] = evaluate(Learned(th, hz, lam).decode, dev)["ser"]
        print(f"  min_count {mc}: " + "  ".join(f"λ={l}:{dev_ser[(mc, l)]:.3f}" for l in [-1, 0, 0.5, 1, 2]))
    mc, lam = min(dev_ser, key=dev_ser.get)
    print(f"→ min_count = {mc}, λ = {lam}")
    theta_fit, hz_fit = em(examples(fit), min_count=mc, verbose=False), hz

    print("refit EM on all train …")
    theta = em(examples(train), min_count=mc)
    hz = char_table(train)
    learned = Learned(theta, hz, lam)

    # 混合：手写 DP 的结构 + 学到的 P(拼音|段) 给候选排序。权重 w 在 dev 上调（先用 fit 上的模型）。
    import english
    english.PRIOR_PATH = MODEL_OUT
    save_model(theta_fit, hz_fit, mc, lam, 0.0)
    english._prior.cache_clear()
    ws = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    dev_w = {w: evaluate(lambda a, w=w: transliterate_arpa(a, weight=w), dev)["ser"] for w in ws}
    w_best = min(dev_w, key=dev_w.get)
    print("hybrid dev SER by w:", {k: round(v, 3) for k, v in dev_w.items()}, "→ w =", w_best)
    save_model(theta, hz, mc, lam, w_best)
    english._prior.cache_clear()

    def hybrid(a):
        return transliterate_arpa(a, weight=w_best)

    systems = [("手写规则 hand-written", hand), ("EM 学到的 learned", learned.decode), ("混合 hybrid", hybrid)]
    test_cmu = [o for o in test if o.get("in_cmudict")]
    lines = [f"Transliteration · Wikidata names (cleaned) · train {len(train)} names, test disjoint"]
    for label, subset in ((f"all test names (n={len(test)})", test), (f"test names in CMUdict (n={len(test_cmu)})", test_cmu)):
        lines.append(f"\n[{label}]")
        lines.append(f"{'system':24s} {'syl count':>10s} {'pinyin exact':>13s} {'SER':>7s} {'hanzi exact':>12s}")
        for name, f in systems:
            r = evaluate(f, subset)
            lines.append(f"{name:24s} {r['syl_count']:10.3f} {r['pinyin_exact']:13.3f} {r['ser']:7.3f} {r['hanzi_exact']:12.3f}")
    lines.append(f"min_count = {mc}, λ (per-syllable bonus) = {lam}; hybrid weight w = {w_best}; units = {len(theta)}")
    lines.append("")
    lines.append("examples (test):")
    for o in test[:: max(1, len(test) // 25)][:25]:
        h = "".join(s["hanzi"] for s in hand(o["arpa"]))
        l = "".join(s["hanzi"] for s in learned.decode(o["arpa"]))
        y = "".join(s["hanzi"] for s in hybrid(o["arpa"]))
        lines.append(f"  {o['en']:12s} gold {'/'.join(g['zh'] for g in o['gold']):10s} hand {h:8s} learned {l:8s} hybrid {y}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("saved", MODEL_OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
