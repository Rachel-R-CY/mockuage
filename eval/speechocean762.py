"""阶段 1：在 speechocean762 上评估 Mockuage 的音素级打分 (H3: 打分与人工判断一致吗?)

speechocean762：中国普通话母语者朗读英语，每个音素有 0–2 的人工准确度评分
(5 位专家打分的平均值)，另有句子级 accuracy (0–10)。

用法：
  .venv/bin/python eval/speechocean762.py --limit 50      # 先跑小样本
  .venv/bin/python eval/speechocean762.py                 # 全部 2500 条测试集

输出：eval/results/so762_phones.csv（每个音素一行）和终端里的指标汇总。
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import scoring  # noqa: E402
from english import ARPA_IPA, VOWELS, to_ipa  # noqa: E402

DATA_DIR = ROOT / "data" / "external" / "speechocean762"
OUT = ROOT / "eval" / "results"

# 普通话母语者的"危险音"（与 english.phone_dangers 对应）
DANGER_ARPA = {"TH", "DH", "V", "R", "L", "Z", "AE", "IH", "UH", "ER"}


def build_words(utt: dict) -> list[dict] | None:
    words = []
    for w in utt["words"]:
        phones = []
        for p in w["phones"]:
            base = "".join(c for c in p if not c.isdigit()).upper()
            stress = "".join(c for c in p if c.isdigit()) or "1"
            if base not in ARPA_IPA:
                return None
            phones.append({"ipa": to_ipa(base, stress, False), "arpa": base, "danger": []})
        words.append({"text": w["text"], "phones": phones, "syllables": []})
    return words


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return pearson(rx, ry)


def auc(scores_pos, scores_neg) -> float:
    """P(正例得分 > 负例得分) + 0.5·P(相等)，用 Mann–Whitney U 计算。
    并列值取平均秩 —— GOP 有大量恰好为 0 的值，不处理并列会高估 AUC。"""
    from scipy.stats import rankdata
    s = np.concatenate([scores_pos, scores_neg])
    if len(scores_pos) == 0 or len(scores_neg) == 0:
        return float("nan")
    ranks = rankdata(s)
    r_pos = ranks[: len(scores_pos)].sum()
    return float((r_pos - len(scores_pos) * (len(scores_pos) + 1) / 2) / (len(scores_pos) * len(scores_neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--wrong-threshold", type=float, default=1.0,
                    help="人工分 < 该阈值视为'念错' (mispronunciation)，默认 1.0")
    ap.add_argument("--report-only", action="store_true", help="不跑模型，直接从已保存的 CSV 出报告")
    args = ap.parse_args()
    if args.report_only:
        tag = "so762" if args.split == "test" else "so762_train"
        rows = list(csv.DictReader(open(OUT / f"{tag}_phones.csv")))
        for r in rows:
            r["human"], r["gop"], r["score"] = float(r["human"]), float(r["gop"]), float(r["score"])
        utt_rows = [{"human_accuracy": float(u["human_accuracy"]), "overall": float(u["overall"])}
                    for u in csv.DictReader(open(OUT / f"{tag}_utts.csv"))]
        report(rows, utt_rows, args.wrong_threshold)
        return

    import pyarrow.parquet as pq
    table = pq.read_table(DATA_DIR / f"{args.split}.parquet")
    tag = "so762" if args.split == "test" else "so762_train"
    n = table.num_rows if not args.limit else min(args.limit, table.num_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    scoring.load_model()

    rows, utt_rows = [], []
    t0 = time.time()
    for i in range(n):
        utt = table.slice(i, 1).to_pylist()[0]
        words = build_words(utt)
        if words is None:
            continue
        res = scoring.score(utt["audio"]["bytes"], words)
        if "error" in res:
            continue
        for w_src, w_res, w_words in zip(utt["words"], res["words"], words):
            for p_src, human, p_res, p_w in zip(w_src["phones"], w_src["phones-accuracy"], w_res["phones"], w_words["phones"]):
                if p_res["score"] is None:
                    continue
                rows.append({"utt": i, "speaker": utt["speaker"], "word": w_src["text"], "arpa": p_w["arpa"],
                             "ipa": p_w["ipa"], "human": human, "gop": p_res["gop"], "score": p_res["score"],
                             "heard": p_res["heard"] or ""})
        utt_rows.append({"utt": i, "human_accuracy": utt["accuracy"], "overall": res["overall"]})
        if (i + 1) % 50 == 0 or i + 1 == n:
            el = time.time() - t0
            print(f"[{i + 1}/{n}] {el:.0f}s elapsed, ~{el / (i + 1) * (n - i - 1):.0f}s left", flush=True)

    with open(OUT / f"{tag}_phones.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(OUT / f"{tag}_utts.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(utt_rows[0].keys()))
        wr.writeheader()
        wr.writerows(utt_rows)

    report(rows, utt_rows, args.wrong_threshold)


def report(rows, utt_rows, thr):
    human = np.array([r["human"] for r in rows])
    gop = np.array([r["gop"] for r in rows])
    score = np.array([r["score"] for r in rows])
    wrong = human < thr

    print("\n===== speechocean762 · Mockuage baseline =====")
    print(f"utterances: {len(utt_rows)}   phones: {len(rows)}   human<{thr} (mispronounced): {wrong.sum()} ({wrong.mean():.1%})")
    print(f"phone-level  PCC(GOP, human)   = {pearson(gop, human):.3f}")
    print(f"phone-level  PCC(score, human) = {pearson(score, human):.3f}")
    print(f"phone-level  SCC(GOP, human)   = {spearman(gop, human):.3f}")
    print(f"mispronunciation detection AUC (lower GOP ⇒ wrong) = {auc(-gop[wrong], -gop[~wrong]):.3f}")
    ua = np.array([u["human_accuracy"] for u in utt_rows])
    uo = np.array([u["overall"] for u in utt_rows])
    print(f"utterance-level PCC(overall, human accuracy) = {pearson(uo, ua):.3f}")

    print("\nper-phone (danger sounds marked *):")
    print(f"{'phone':>6} {'n':>6} {'%wrong':>7} {'PCC':>6} {'AUC':>6}")
    arpas = sorted({r["arpa"] for r in rows}, key=lambda a: (a not in DANGER_ARPA, a))
    for a in arpas:
        m = np.array([r["arpa"] == a for r in rows])
        if m.sum() < 30:
            continue
        print(f"{('*' if a in DANGER_ARPA else ' ') + a:>6} {m.sum():>6} {wrong[m].mean():>7.1%} "
              f"{pearson(gop[m], human[m]):>6.3f} {auc(-gop[m & wrong], -gop[m & ~wrong]):>6.3f}")


if __name__ == "__main__":
    main()
