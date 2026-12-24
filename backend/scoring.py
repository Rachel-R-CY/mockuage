"""跟读打分 / Pronunciation scoring.

模型: facebook/wav2vec2-xlsr-53-espeak-cv-ft —— 多语种 phoneme CTC，直接输出 IPA。
1. 期望音素序列（来自 G2P）→ 模型词表 token
2. CTC Viterbi forced alignment（自己实现，不依赖 torchaudio 的 forced_align）
3. 每个音素的 GOP：对齐帧上 log P(期望音素) − log max P(非 blank 音素) 的平均值
4. 在对齐段里找概率最高的"竞争音素" → "你念成了 X"
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from danger import confusion_tip

MODEL_DIR = Path(os.environ.get("MOCKUAGE_MODEL_DIR", Path(__file__).resolve().parent.parent / "models" / "xlsr53-espeak"))
SR = 16000


@lru_cache(maxsize=1)
def load_model():
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    torch.set_grad_enabled(False)
    model = Wav2Vec2ForCTC.from_pretrained(str(MODEL_DIR)).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(str(MODEL_DIR))
    vocab = json.loads((MODEL_DIR / "vocab.json").read_text())
    id2tok = {v: k for k, v in vocab.items()}
    return model, fe, vocab, id2tok


def decode_audio(raw: bytes) -> np.ndarray:
    """任意格式 (webm/ogg/wav/aiff...) → 16 kHz mono float32，靠 ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in"
        src.write_bytes(raw)
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(SR),
               "-f", "f32le", "-"]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


# 可接受的变体：模型对长短 / 闪音区分较弱，母语者也常被识别成这些变体
ALTERNATES = {
    "oː": ["o"], "aː": ["a"], "eː": ["e"], "iː": ["i"], "uː": ["u"], "ɯɯ": ["ɯ", "u"], "ɯ": ["u"],
    "ɾ": ["r"], "ɑː": ["ɑ"], "ɔː": ["ɔ"], "ɜː": ["ɜ", "ɚ"], "ɚ": ["ɜː", "ɜ"], "ɴ": ["n", "ŋ", "m"],
    "ɕ": ["ʃ"], "tɕ": ["tʃ"], "dʑ": ["dʒ", "ʑ"],
}


def norm_tok(tok: str) -> str:
    """去掉普通话声调数字等标记：a5 → a。"""
    t = "".join(c for c in tok if not (c.isdigit() or c in ".^[\""))
    # 词表里普通话 token 用结尾的 ɜ 表示声调 (如 əɜ, aiɜ)，去掉
    if len(t) > 1 and t.endswith("ɜ"):
        t = t[:-1]
    return t


def ipa_to_ids(ipa: str, vocab: dict) -> list[int]:
    if ipa in vocab:
        return [vocab[ipa]]
    stripped = ipa.replace("ː", "")
    if stripped in vocab:
        return [vocab[stripped]]
    return [vocab[c] for c in stripped if c in vocab]


def ctc_force_align(logp: np.ndarray, targets: list[int], blank: int, emis: np.ndarray) -> list[int] | None:
    """CTC Viterbi 对齐。emis[t, i] 为第 i 个 target 在第 t 帧的 log 概率（已取变体最大值）。
    返回每帧所处的 target 下标 (blank 帧为 -1)。"""
    T = logp.shape[0]
    L = len(targets)
    S = 2 * L + 1
    ext = [blank] * S
    for i, t in enumerate(targets):
        ext[2 * i + 1] = t
    col = [logp[:, blank] if s % 2 == 0 else emis[:, s // 2] for s in range(S)]
    NEG = -1e30
    dp = np.full((T, S), NEG, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = col[0][0]
    if S > 1:
        dp[0, 1] = col[1][0]
    for t in range(1, T):
        prev = dp[t - 1]
        for s in range(S):
            best, arg = prev[s], s
            if s >= 1 and prev[s - 1] > best:
                best, arg = prev[s - 1], s - 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and prev[s - 2] > best:
                best, arg = prev[s - 2], s - 2
            dp[t, s] = best + col[s][t]
            bp[t, s] = arg
    end = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end] <= NEG / 2:
        return None
    path = [0] * T
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = bp[t, s]
    return [(p - 1) // 2 if p % 2 == 1 else -1 for p in path]


def greedy_decode(logp: np.ndarray, id2tok: dict, blank: int) -> str:
    ids = logp.argmax(-1)
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(norm_tok(id2tok[int(i)]))
        prev = i
    return " ".join(t for t in out if t not in ("<s>", "</s>", "<unk>", "|"))


def gop_to_score(gop: float) -> int:
    """旧的经验映射（未校准时使用）。gop ≤ 0；0 表示期望音素就是最可能的音素。"""
    return int(round(100 * float(np.exp(gop / 2.5))))


# 产品规则（"接近母语"标准）：模型明确听到这些已知的"中式替换"时，不管校准分多少都提示。
# speechocean762 的标注员基本接受这些替换（见 docs/EVAL.md），所以这条规则无法用它验证。
SUBSTITUTIONS = {
    # English
    "θ": {"s", "f", "t"}, "ð": {"d", "z", "t"}, "v": {"w", "b", "f"}, "ɹ": {"l"}, "l": {"ɹ", "n"},
    "æ": {"ɛ", "e", "a"}, "ɪ": {"i", "iː"}, "ʊ": {"u", "uː"}, "z": {"s", "ts"},
    # Japanese
    "ɡ": {"k"}, "d": {"t"}, "b": {"p"}, "ɾ": {"l"}, "ts": {"s"}, "ɸ": {"f"},
}

CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration.json"


@lru_cache(maxsize=1)
def load_calibration() -> dict | None:
    if CALIBRATION_PATH.exists():
        return json.loads(CALIBRATION_PATH.read_text())
    return None


def calibrate(ipa: str, gop: float, danger: bool = False) -> tuple[int, bool]:
    """GOP → (0–100 分, 是否提示)。

    有 calibration.json 时：分数 = 100·P(念对 | GOP, 音素)，P < tau 才提示
    （在 speechocean762 训练集上拟合，见 eval/calibrate.py）。
    危险音用更高的阈值 tau_danger（偏重 recall：这些是重点要教的音）。
    没有时退回旧的经验映射，低于 60 分提示。
    """
    cal = load_calibration()
    if cal is None:
        sc = gop_to_score(gop)
        return sc, sc < 60
    prm = cal["phones"].get(ipa) or cal["global"]
    z = prm["a"] + prm["b"] * max(gop, cal["gop_floor"])
    p = 1.0 / (1.0 + float(np.exp(-z)))
    tau = cal.get("tau_danger", cal["tau"]) if danger else cal["tau"]
    return int(round(100 * p)), p < tau


def score(audio: bytes, words: list[dict]) -> dict:
    import torch

    model, fe, vocab, id2tok = load_model()
    wav = decode_audio(audio)
    if len(wav) < SR * 0.3:
        return {"error": "录音太短，请再试一次"}
    wav = wav / (np.abs(wav).max() + 1e-8) * 0.9
    inputs = fe(wav, sampling_rate=SR, return_tensors="pt")
    with torch.inference_mode():  # grad 开关是线程级的，这里显式关闭
        logits = model(inputs.input_values).logits[0]
    logp = torch.log_softmax(logits, dim=-1).numpy()
    blank = vocab["<pad>"]
    special = [vocab[t] for t in ("<pad>", "<s>", "</s>", "<unk>") if t in vocab]

    # 期望 token 序列，并记录每个 token 属于哪个 (word, phone)
    targets, owner, alts = [], [], []
    for wi, w in enumerate(words):
        for pi, p in enumerate(w["phones"]):
            ids = ipa_to_ids(p["ipa"], vocab)
            for j, tid in enumerate(ids):
                targets.append(tid)
                owner.append((wi, pi))
                a = [tid]
                if len(ids) == 1:
                    a += [vocab[x] for x in ALTERNATES.get(p["ipa"], []) if x in vocab]
                alts.append(a)
    if not targets:
        return {"error": "没有可打分的音素"}
    emis = np.stack([logp[:, a].max(-1) for a in alts], axis=1)

    path = ctc_force_align(logp, targets, blank, emis)
    if path is None:
        return {"error": "音频太短，无法对齐"}

    nonblank = logp.copy()
    nonblank[:, special] = -1e30
    best_nb = nonblank.max(-1)
    probs = np.exp(nonblank - nonblank.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)

    tok_frames: dict[int, list[int]] = {}
    for t, k in enumerate(path):
        if k >= 0:
            tok_frames.setdefault(k, []).append(t)

    phone_res: dict[tuple[int, int], list] = {}
    for k, tid in enumerate(targets):
        frames = tok_frames.get(k, [])
        if not frames:
            gop, heard = -10.0, None
        else:
            gop = float(np.mean(emis[frames, k] - best_nb[frames]))
            avg = probs[frames].mean(0)
            avg_t = avg[alts[k]].sum()
            avg[alts[k]] = 0
            comp = int(avg.argmax())
            heard = norm_tok(id2tok[comp]) if avg[comp] > avg_t else None
            if heard is not None and heard in (id2tok[tid], norm_tok(id2tok[tid]).replace("ː", "")):
                heard = None
        phone_res.setdefault(owner[k], []).append((gop, heard, frames))

    out_words, feedback, all_scores = [], [], []
    for wi, w in enumerate(words):
        pres = []
        for pi, p in enumerate(w["phones"]):
            r = phone_res.get((wi, pi))
            if not r:
                pres.append({"ipa": p["ipa"], "score": None, "heard": None})
                continue
            gop = min(x[0] for x in r)
            heard = next((x[1] for x in r if x[1]), None)
            sc, flag = calibrate(p["ipa"], gop, bool(p.get("danger")))
            rule = bool(p.get("danger")) and heard in SUBSTITUTIONS.get(p["ipa"], ())
            frames = [f for x in r for f in x[2]]
            t0 = frames[0] * 0.02 if frames else None
            pres.append({"ipa": p["ipa"], "score": sc, "flag": flag or rule, "rule": rule, "gop": round(gop, 3),
                         "heard": heard if (flag or rule) else None, "heard_raw": heard, "t": t0})
            all_scores.append(sc)
        sres, sflags = [], []
        for s in w["syllables"]:
            scs = [pres[i]["score"] for i in s["phones"] if pres[i]["score"] is not None]
            sres.append(int(round(np.mean(scs))) if scs else None)
            sflags.append(any(pres[i].get("flag") for i in s["phones"]))
        out_words.append({"text": w["text"], "phones": pres, "syllable_scores": sres, "syllable_flags": sflags})
        # 反馈：每个词里最差的音素
        # 危险音优先，其次按分数从低到高
        bad = [(0 if w["phones"][pi]["danger"] else 1, pr["score"], pi, pr)
               for pi, pr in enumerate(pres) if pr["score"] is not None and pr.get("flag")]
        for prio, sc, pi, pr in sorted(bad)[:2]:
            syl = next((s for s in w["syllables"] if pi in s["phones"]), None)
            msg = confusion_tip(pr["ipa"], pr["heard"]) if pr["heard"] else \
                f"[{pr['ipa']}] 不够清楚，多听几遍标准音再跟读。"
            feedback.append({"word": w["text"], "hanzi": syl["hanzi"] if syl else "", "ipa": pr["ipa"],
                             "heard": pr["heard"], "score": sc, "danger": syl["danger"] if syl else [],
                             "message": msg, "prio": prio})

    overall = int(round(np.mean(all_scores))) if all_scores else 0
    feedback.sort(key=lambda f: (f.pop("prio"), f["score"]))
    return {
        "overall": overall,
        "words": out_words,
        "feedback": feedback[:6],
        "recognized": greedy_decode(logp, id2tok, blank),
        "expected": " ".join(id2tok[t] for t in targets),
        "calibrated": load_calibration() is not None,
        "duration": round(len(wav) / SR, 2),
    }
