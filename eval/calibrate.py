"""阶段 1 · 校准：把原始 GOP 映射成 P(念对 | GOP, 音素)，并选出提示阈值。

模型（hierarchical-ish logistic regression）：
    logit P(correct) = (a + a_p) + (b + b_p) · GOP
- a, b 是所有音素共享的全局参数；a_p, b_p 是每个音素的偏移。
- L2 正则把 a_p, b_p 收缩到 0：样本少的音素自动退回全局曲线。
- 正则强度 C 用按说话人分组的交叉验证 (GroupKFold) 选。

提示阈值 τ：在训练集上最大化 F0.5（偏重 precision —— 少冤枉用户）。

输入：eval/results/so762_train_phones.csv（训练集，用来拟合）
      eval/results/so762_phones.csv（测试集，只用来汇报）
输出：backend/calibration.json + 终端里 baseline vs calibrated 的对比
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "eval" / "results"
WRONG_THR = 1.0       # 人工分 < 1.0 视为念错
GOP_FLOOR = -10.0
# 普通话母语者的英语危险音（与 english.phone_dangers 对应）
DANGER_IPA = ["θ", "ð", "v", "ɹ", "l", "z", "æ", "ɪ", "ʊ", "ɚ", "ɜː"]


def load(name):
    rows = list(csv.DictReader(open(RES / name)))
    return {
        "ipa": np.array([r["ipa"] for r in rows]),
        "gop": np.maximum(np.array([float(r["gop"]) for r in rows]), GOP_FLOOR),
        "human": np.array([float(r["human"]) for r in rows]),
        "score": np.array([float(r["score"]) for r in rows]),
        "speaker": np.array([r["speaker"] for r in rows]),
        "utt": np.array([int(r["utt"]) for r in rows]),
    }


def design(d, phones):
    idx = {p: i for i, p in enumerate(phones)}
    n, k = len(d["gop"]), len(phones)
    X = np.zeros((n, 1 + 2 * k))
    X[:, 0] = d["gop"]
    for r, p in enumerate(d["ipa"]):
        j = idx.get(p)
        if j is not None:
            X[r, 1 + j] = 1.0
            X[r, 1 + k + j] = d["gop"][r]
    return X


def fbeta(y_wrong, flag, beta=0.5):
    tp = (flag & y_wrong).sum()
    p = tp / max(flag.sum(), 1)
    r = tp / max(y_wrong.sum(), 1)
    f = (1 + beta**2) * p * r / max(beta**2 * p + r, 1e-9)
    return f, p, r


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def main():
    tr, te = load("so762_train_phones.csv"), load("so762_phones.csv")
    phones = sorted(set(tr["ipa"]))
    Xtr, Xte = design(tr, phones), design(te, phones)
    ytr = (tr["human"] >= WRONG_THR).astype(int)
    yte_wrong = te["human"] < WRONG_THR

    # 1) 选正则强度：按说话人分组的 5 折 CV，指标 log-loss
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        losses = []
        for a, b in GroupKFold(5).split(Xtr, ytr, tr["speaker"]):
            m = LogisticRegression(C=C, max_iter=2000).fit(Xtr[a], ytr[a])
            p = np.clip(m.predict_proba(Xtr[b])[:, 1], 1e-6, 1 - 1e-6)
            losses.append(-np.mean(ytr[b] * np.log(p) + (1 - ytr[b]) * np.log(1 - p)))
        print(f"C={C:<5} CV log-loss={np.mean(losses):.4f}")
        if best is None or np.mean(losses) < best[1]:
            best = (C, np.mean(losses))
    C = best[0]
    model = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)

    # 2) 在训练集上选提示阈值 τ（P(correct) < τ 就提示）
    ptr = model.predict_proba(Xtr)[:, 1]
    tr_wrong = ytr == 0
    taus = np.linspace(0.05, 0.95, 91)
    scores = [fbeta(tr_wrong, ptr < t)[0] for t in taus]
    tau = float(taus[int(np.argmax(scores))])
    # 危险音单独选阈值：用 F2（偏重 recall）—— 这些是产品重点要教的音，宁可多提醒
    dtr = np.isin(tr["ipa"], DANGER_IPA)
    scores_d = [fbeta(tr_wrong[dtr], ptr[dtr] < t, beta=2.0)[0] for t in taus]
    tau_d = float(taus[int(np.argmax(scores_d))])

    # 3) 测试集对比
    pte = model.predict_proba(Xte)[:, 1]
    cal_score = 100 * pte
    print("\n===== test set: baseline vs calibrated =====")
    print(f"chosen C={C}, tau={tau:.2f}")
    print(f"{'':28}{'baseline':>10}{'calibrated':>12}")
    print(f"{'phone PCC(score, human)':28}{pearson(te['score'], te['human']):>10.3f}{pearson(cal_score, te['human']):>12.3f}")
    print(f"{'phone AUC (detect wrong)':28}{roc_auc_score(yte_wrong, -te['gop']):>10.3f}{roc_auc_score(yte_wrong, -pte):>12.3f}")
    base_flag = te["score"] < 60
    cal_flag = pte < tau
    dte = np.isin(te["ipa"], DANGER_IPA)
    two_flag = np.where(dte, pte < tau_d, pte < tau)
    print(f"tau_danger={tau_d:.2f} (F2 on train danger phones)")
    for name, fl in (("baseline (score<60)", base_flag), (f"calibrated (P<{tau:.2f})", cal_flag),
                     ("calibrated + danger tau", two_flag)):
        f, p, r = fbeta(yte_wrong, fl)
        f1 = fbeta(yte_wrong, fl, beta=1.0)[0]
        print(f"  {name:26} flagged={fl.mean():6.1%}  P={p:.3f}  R={r:.3f}  F0.5={f:.3f}  F1={f1:.3f}")
    print(f"  (truly wrong: {yte_wrong.mean():.1%})")
    print("  danger phones only:")
    for name, fl in (("baseline (score<60)", base_flag), (f"single tau {tau:.2f}", cal_flag), (f"danger tau {tau_d:.2f}", two_flag)):
        f, p, r = fbeta(yte_wrong[dte], fl[dte], beta=2.0)
        print(f"    {name:24} flagged={fl[dte].mean():6.1%}  P={p:.3f}  R={r:.3f}  F2={f:.3f}")

    # 句子级：平均分 vs 人工 accuracy
    def utt_pcc(score):
        uts = {}
        for u, s in zip(te["utt"], score):
            uts.setdefault(u, []).append(s)
        acc = {int(r["utt"]): float(r["human_accuracy"]) for r in csv.DictReader(open(RES / "so762_utts.csv"))}
        keys = sorted(uts)
        return pearson([np.mean(uts[k]) for k in keys], [acc[k] for k in keys])
    print(f"{'utterance PCC':28}{utt_pcc(te['score']):>10.3f}{utt_pcc(cal_score):>12.3f}")

    # 4) 导出：每个音素的 (a_p, b_p) 已合并全局参数
    k = len(phones)
    w, a0 = model.coef_[0], float(model.intercept_[0])
    out = {
        "model": "logit P(correct) = a + b * GOP, per IPA phone (shrunk to global)",
        "source": "speechocean762 train split (zero-shot GOP from wav2vec2-xlsr-53-espeak)",
        "gop_floor": GOP_FLOOR,
        "tau": round(tau, 3),
        "tau_danger": round(tau_d, 3),
        "global": {"a": round(a0, 4), "b": round(float(w[0]), 4)},
        "phones": {p: {"a": round(a0 + float(w[1 + j]), 4), "b": round(float(w[0] + w[1 + k + j]), 4),
                       "n": int((tr["ipa"] == p).sum())} for j, p in enumerate(phones)},
    }
    path = ROOT / "backend" / "calibration.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nwrote {path.relative_to(ROOT)} ({len(phones)} phones)")


if __name__ == "__main__":
    main()
