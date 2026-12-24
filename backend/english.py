"""English → 普通话谐音.

流程：g2p_en (CMUdict + neural OOV) → ARPAbet → 音节重组 + 代价最小化 DP → 拼音 → 汉字。
每个谐音字都记录它覆盖的音素下标 (phone indices)，供危险音标红和跟读反馈复用。
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import sentence
import tones
from hanzi_table import HANZI

# 阶段 2：从 Wikidata 人名音译里学到的 P(拼音 | 音素段)，由 eval/translit_learn.py 生成。
# 只用来给同一段音素的候选拼法排序，不改变"每个音都要有字"的结构（避免学到人名音译里的吞音）。
PRIOR_PATH = Path(__file__).resolve().parent / "translit_model.json"


@lru_cache(maxsize=1)
def _prior() -> tuple[dict[str, dict[str, float]], float]:
    """返回 ({段: {拼音: 相对代价}}, 默认权重)。相对代价 = −log P(拼音|段) − min，最优拼法为 0。"""
    if not PRIOR_PATH.exists():
        return {}, 0.0
    m = json.loads(PRIOR_PATH.read_text(encoding="utf-8"))
    by_seg: dict[str, dict[str, float]] = {}
    for k, p in m["theta"].items():
        seg, syl = k.split("|")
        by_seg.setdefault(seg, {})[syl] = p
    out = {}
    for seg, d in by_seg.items():
        tot = sum(d.values())
        nl = {syl: -math.log(p / tot) for syl, p in d.items()}
        lo = min(nl.values())
        out[seg] = {syl: v - lo for syl, v in nl.items()}
    return out, float(m.get("hybrid_weight", 0.0))


FRONT_END = {"IY", "IH", "EY", "AY", "OY"}  # 以 i 结尾的元音
BACK_END = {"UW", "UH", "OW", "AW"}  # 以 u 结尾的元音
# App 默认不用学到的先验：往返可懂度评估里，学官方译名会让谐音念出来更不像英语
# （手写 82.8 > 混合 81.7 > 纯学习 78.6 > 官方译名 77.6，见 docs/EVAL.md 阶段 2）。
SENTENCE_LEVEL = os.environ.get("MOCKUAGE_SENTENCE", "1") != "0"  # 句子级处理（虚词弱读）；数字规范化始终开
LINK = os.environ.get("MOCKUAGE_LINK") == "1"  # 连读，默认关（见 sentence.py）
USE_LEARNED_PRIOR = os.environ.get("MOCKUAGE_LEARNED_PRIOR") == "1"
RERANK_ONLY = True
# 人名音译惯例把英语 r 译成 l（里、拉、罗），而 ɹ→l 正是打分要标红的危险替换。
# 谐音拐杖不能教用户念错，所以含 R 的段不用先验，保留手写规则的 r 类拼法。
PRIOR_SKIP = {"R"}
PRIOR_FLOOR = 6.0  # 段见过、但这个拼法在数据里从没出现过时的相对代价


def prior_cost(seg: str, py: str) -> float:
    d = _prior()[0].get(seg)
    if d is None:
        return 0.0
    return d.get(py, PRIOR_FLOOR)

ARPA_IPA = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɚ",
    "EY": "eɪ", "IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
    "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
NASAL_CODA = {"N": ("n", 0.0), "NG": ("ng", 0.0), "M": ("n", 2.0)}  # m→n 会丢掉闭唇，尽量用"姆"

# 辅音 → 声母候选 (initial, cost)
ONSET = {
    "P": [("p", 0)], "B": [("b", 0)], "T": [("t", 0)], "D": [("d", 0)], "K": [("k", 0), ("q", 0.4)], "G": [("g", 0), ("j", 0.4)],
    "F": [("f", 0)], "V": [("w", 0.6), ("f", 0.8)], "TH": [("s", 0.8), ("x", 1.0)],
    "DH": [("d", 0.8), ("z", 1.0)], "S": [("s", 0), ("x", 0.3)], "Z": [("z", 0.3), ("s", 0.5), ("x", 0.6)],
    "SH": [("sh", 0), ("x", 0.3)], "ZH": [("r", 0.5), ("sh", 0.6)], "CH": [("ch", 0), ("q", 0.3)],
    "JH": [("zh", 0.3), ("j", 0.2)], "HH": [("h", 0), ("x", 0.4)], "M": [("m", 0)], "N": [("n", 0)], "NG": [("n", 0.5)],
    "L": [("l", 0)], "R": [("r", 0.5), ("l", 0.8)], "W": [("w", 0)], "Y": [("y", 0)],
}
# K/G/HH 的 q/j/x 候选：普通话没有 ki/gi/hi，否则 Vicky 会被拆成"威克伊"（规则修复，见 EVAL.md 阶段 2）
# s/p/t/k 之后英语不送气：sp→b, st→d, sk→g
DEASPIRATE = {"P": "b", "T": "d", "K": "g"}

# 元音 → 韵母候选 (final, cost)
NUCLEUS = {
    "AA": [("a", 0), ("uo", 0.5)], "AE": [("a", 0.2), ("ai", 0.5)],
    "AH0": [("e", 0.2), ("a", 0.4)], "AH": [("a", 0.2), ("e", 0.4)],
    "AO": [("uo", 0.3), ("ao", 0.4), ("a", 0.6)], "AW": [("ao", 0)], "AY": [("ai", 0)],
    "EH": [("ai", 0.4), ("ei", 0.35), ("e", 0.5)], "ER": [("e", 0.3), ("uo", 0.4), ("er", 0.2)],
    "EY": [("ei", 0), ("ai", 0.5)], "IH": [("i", 0.2), ("ei", 0.8)], "IY": [("i", 0)],
    "OW": [("ou", 0), ("uo", 0.4), ("ao", 0.5)], "OY": [("ao", 0.6), ("ui", 0.8)],
    "UH": [("u", 0.2)], "UW": [("u", 0), ("ou", 0.5)],
}
# 韵母 + 鼻音韵尾
FINAL_CODA = {
    ("a", "n"): "an", ("a", "ng"): "ang", ("e", "n"): "en", ("e", "ng"): "eng", ("i", "n"): "in",
    ("i", "ng"): "ing", ("u", "n"): "un", ("u", "ng"): "ong", ("uo", "ng"): "ong", ("ou", "ng"): "ong",
    ("ai", "n"): "an", ("ei", "n"): "en", ("ao", "ng"): "ang", ("uo", "n"): "un", ("er", "n"): "en",
}
# 单独成音节的辅音（辅音丛 / 词尾），带插入元音 → 前端用灰色小字
STANDALONE = {
    "P": "pu", "B": "bu", "T": "te", "D": "de", "K": "ke", "G": "ge", "F": "fu", "V": "fu", "TH": "si",
    "DH": "de", "S": "si", "Z": "zi", "SH": "shi", "ZH": "ri", "CH": "qi", "JH": "ji", "HH": "he",
    "M": "mu", "N": "en", "NG": "en", "L": "er", "R": "er", "W": "wu", "Y": "yi",
}
STANDALONE_HANZI = {"mu": "姆", "si": "斯", "shi": "什", "qi": "奇", "ji": "奇", "en": "恩"}

APICAL = {"z", "c", "s", "zh", "ch", "sh", "r"}  # + i → 舌尖元音，不像英语 i
PALATAL = {"j", "q", "x"}


def spell(initial: str, final: str) -> tuple[str, float] | None:
    """声母 + 韵母 → 合法拼音 (按拼写规则), 返回 (pinyin, 额外代价)."""
    extra = 0.0
    if initial == "w":
        table = {"a": "wa", "ai": "wai", "an": "wan", "ang": "wang", "ei": "wei", "en": "wen",
                 "eng": "weng", "uo": "wo", "o": "wo", "u": "wu", "i": "wei", "e": "wo", "ou": "wo"}
        if final not in table:
            return None
        extra = 0.3 if final in ("i", "e", "ou") else 0.0
        return table[final], extra
    if initial == "y":
        table = {"a": "ya", "an": "yan", "ang": "yang", "ao": "yao", "e": "ye", "ai": "ye", "ei": "ye",
                 "i": "yi", "in": "yin", "ing": "ying", "ong": "yong", "ou": "you", "u": "you", "un": "yun",
                 "uo": "yo"}
        if final not in table:
            return None
        return table[final], 0.0
    if initial == "":
        table = {"i": "yi", "in": "yin", "ing": "ying", "u": "wu", "uo": "wo", "un": "wen", "ong": "weng",
                 "ui": "wei"}
        return table.get(final, final), 0.0
    if initial in PALATAL:
        if final == "u":
            extra += 1.0  # ju/qu/xu 实际是 ü
        if final in ("a", "an", "ang", "ao", "e", "ou", "ong") :
            final = {"a": "ia", "an": "ian", "ang": "iang", "ao": "iao", "e": "ie", "ou": "iu",
                     "ong": "iong"}[final]
            extra += 0.3
        if final in ("ai", "ei", "en", "eng", "uo", "un", "ui", "er", "o"):
            return None
    if initial in APICAL and final in ("i", "in", "ing"):
        if final == "i":
            extra += 1.2
        else:
            return None
    if final == "o" and initial not in ("b", "p", "m", "f"):
        final = "uo"
    if final == "uo" and initial in ("b", "p", "m", "f"):
        final = "o"
    if final == "er":
        return None
    if initial == "r" and final == "i":
        return "rui", 0.1  # very → 威瑞
    if final == "i" and initial in ("f",):
        return "fei", 0.3  # coffee → 卡菲
    return initial + final, extra


def _syllable_options(onset: str | None, vowel: str, stress: str, coda: str | None, prev: str | None):
    """返回该音节所有 (cost, pinyin) 候选。"""
    onsets = [("", 0.0)]
    if onset:
        onsets = list(ONSET[onset])
        if prev == "S" and onset in DEASPIRATE:
            onsets = [(DEASPIRATE[onset], 0.0)]
    key = vowel + "0" if (vowel == "AH" and stress == "0") else vowel
    nuclei = NUCLEUS[key]
    out = []
    for ini, c1 in onsets:
        for fin, c2 in nuclei:
            c3 = 0.0
            if coda:
                cf, cc = NASAL_CODA[coda]
                if (fin, cf) not in FINAL_CODA:
                    continue
                fin = FINAL_CODA[(fin, cf)]
                c3 = cc
            sp = spell(ini, fin)
            if not sp:
                continue
            py, c4 = sp
            if py in HANZI:
                out.append((c1 + c2 + c3 + c4, py))
    return out


def transliterate_arpa(arpa: list[str], weight: float | None = None, tone_aware: bool | None = None) -> list[dict]:
    """ARPAbet 列表 → 谐音音节列表 (DP 选总代价最小的切分).

    weight：学到的先验的权重；None 时看 USE_LEARNED_PRIOR（默认关，即纯手写规则）。
    """
    if weight is None:
        weight = _prior()[1] if USE_LEARNED_PRIOR else 0.0
    phones = [(re.sub(r"\d", "", p), (re.findall(r"\d", p) or ["1"])[0]) for p in arpa]
    toks = ["AX" if (b == "AH" and st == "0") else b for b, st in phones]
    n = len(phones)
    INF = float("inf")
    best = [INF] * (n + 1)
    back: list = [None] * (n + 1)
    best[0] = 0.0
    is_v = [p in VOWELS for p, _ in phones]

    for i in range(n):
        if best[i] == INF:
            continue
        prev = phones[i - 1][0] if i > 0 else None
        # A) 辅音单独成音节（插入元音）
        if not is_v[i]:
            base = phones[i][0]
            cost = 1.0
            if base in ("L", "R") and i > 0 and is_v[i - 1] and not (i + 1 < n and is_v[i + 1]):
                cost = 0.5  # 元音后、非元音前的 l / r → '尔'
            py = STANDALONE[base]
            if best[i] + cost < best[i + 1]:
                best[i + 1] = best[i] + cost
                back[i + 1] = (i, py, True)
        # B) (onset) + vowel + (coda)
        for onset_len in (0, 1):
            v = i + onset_len
            if v >= n or not is_v[v]:
                continue
            if onset_len == 1 and is_v[i]:
                continue
            for coda_len in (0, 1):
                end = v + 1 + coda_len
                if coda_len:
                    if end > n or phones[v + 1][0] not in NASAL_CODA:
                        continue
                    if end < n and is_v[end]:
                        continue  # 后面是元音时, 鼻音做下一个音节的声母
                opts = _syllable_options(
                    phones[i][0] if onset_len else None, phones[v][0], phones[v][1],
                    phones[v + 1][0] if coda_len else None, prev,
                )
                glide_opts = []
                if onset_len == 0 and i > 0 and is_v[i - 1]:
                    # 元音连续时加过渡音：i 类元音后用 y，u 类元音后用 w（India → 因迪亚，不是 因迪阿）
                    g = "Y" if phones[i - 1][0] in FRONT_END else "W" if phones[i - 1][0] in BACK_END else None
                    if g:
                        glide_opts = _syllable_options(g, phones[v][0], phones[v][1],
                                                       phones[v + 1][0] if coda_len else None, None)
                if not opts and not glide_opts:
                    continue
                if glide_opts:
                    # 加过渡音不算 hiatus，用 −0.3 抵消下面统一加的 hiatus 惩罚
                    opts = list(opts) + [(c - 0.3 + 0.05, py) for c, py in glide_opts]
                if weight and not any(t in PRIOR_SKIP for t in toks[i:end]):
                    # 先验只决定这一段用哪种拼法；切分仍按手写代价（RERANK_ONLY=False 时先验也参与切分）
                    seg = " ".join(toks[i:end])
                    c, py, = min(opts, key=lambda o: o[0] + weight * prior_cost(seg, o[1]))
                    if not RERANK_ONLY:
                        c += weight * prior_cost(seg, py)
                else:
                    c, py = min(opts)
                if onset_len == 0 and i > 0 and is_v[i - 1]:
                    c += 0.3  # 元音连续 (hiatus) 轻微惩罚
                if best[i] + c < best[end]:
                    best[end] = best[i] + c
                    back[end] = (i, py, False)

    sylls = []
    j = n
    while j > 0:
        i, py, light = back[j]
        sylls.append({"start": i, "end": j, "pinyin": py, "light": light})
        j = i
    sylls.reverse()
    for s in sylls:
        default = STANDALONE_HANZI.get(s["pinyin"], HANZI[s["pinyin"]]) if s["light"] else HANZI[s["pinyin"]]
        stress = next((phones[k][1] for k in range(s["start"], s["end"]) if is_v[k]), None)
        # 声调选字：重读音节用第四/一声的字，弱读用半三/二声的字（见 tones.py）
        s["hanzi"], s["tone"] = tones.pick(s["pinyin"], default, tones.english_role(stress, s["light"]), tone_aware)
        s["pinyin_mark"] = tones.mark(s["pinyin"], s["tone"])
    return sylls


def phone_dangers(phones: list[tuple[str, str]], idx: int) -> list[str]:
    p = phones[idx][0]
    after_vowel = idx > 0 and phones[idx - 1][0] in VOWELS
    before_vowel = idx + 1 < len(phones) and phones[idx + 1][0] in VOWELS
    d = {
        "TH": "th_voiceless", "DH": "th_voiced", "V": "v", "AE": "ae", "IH": "ih", "UH": "uh",
        "ER": "er", "Z": "z_voiced",
    }.get(p)
    if p == "R":
        d = "r" if before_vowel else ("r_coda" if after_vowel else "r")
    if p == "L" and not before_vowel:
        d = "dark_l"
    return [d] if d else []


_G2P_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _g2p_cached():
    from g2p_en import G2p
    return G2p()


def _g2p():
    # NLTK 的 CMUdict 懒加载不是线程安全的：服务启动预加载和第一个请求同时初始化会崩，所以加锁
    with _G2P_LOCK:
        return _g2p_cached()


def to_ipa(base: str, stress: str, is_last: bool) -> str:
    if base == "AH" and stress == "0":
        return "ə"
    if base == "ER" and stress != "0":
        return "ɜː"
    if base == "IY" and stress == "0":
        return "i"
    return ARPA_IPA[base]


def analyze(text: str, tone_aware: bool | None = None, features=None, pron=None) -> list[dict]:
    """整句 → 每个词的音标、危险音、谐音音节。

    features：句子级处理开关（见 sentence.py：norm 数字规范化 / weak 虚词弱读 / link 连读），默认 norm + weak；
    pron(word)：读音函数，默认 g2p_en（一致性测试里换成只查 CMUdict，和在线版一样）。
    """
    if features is None:
        features = (sentence.DEFAULT + (("link",) if LINK else ())) if SENTENCE_LEVEL else ("norm",)
    if pron is None:
        g2p = _g2p()
        pron = lambda w: [p for p in g2p(w) if re.sub(r"\d", "", p) in ARPA_IPA]  # noqa: E731
    toks = sentence.plan(text, pron, VOWELS, features)
    out = []
    prev_phone = None
    for t in toks:
        arpa = [p for p in (t["arpa"] or []) if re.sub(r"\d", "", p) in ARPA_IPA]
        if not arpa:
            continue
        phones = [(re.sub(r"\d", "", p), (re.findall(r"\d", p) or ["1"])[0]) for p in arpa]
        tl = [p for p in t["translit"] if re.sub(r"\d", "", p) in ARPA_IPA]
        tphones = [re.sub(r"\d", "", p) for p in tl]
        sylls = transliterate_arpa(tl, tone_aware=tone_aware)
        phone_list = []
        for k, (b, st) in enumerate(phones):
            phone_list.append({"ipa": to_ipa(b, st, k == len(phones) - 1), "arpa": b,
                               "danger": phone_dangers(phones, k)})
        off = 1 if t["borrowed"] else 0  # 借来的辅音在 translit 的第 0 位，不属于这个词自己的音素
        syll_list = []
        for s in sylls:
            dangers, own = [], []
            for j in range(s["start"], s["end"]):
                src = prev_phone if j < off else phone_list[j - off]
                if j >= off:
                    own.append(j - off)
                for d in (src["danger"] if src else []):
                    if d not in dangers:
                        dangers.append(d)
            if s["light"] and tphones[s["start"]] not in ("N", "NG", "M", "L", "R"):
                dangers.append("cluster")
            syll_list.append({"hanzi": s["hanzi"], "pinyin": s["pinyin"], "pinyin_mark": s["pinyin_mark"],
                              "tone": s["tone"], "light": s["light"], "linked": s["start"] < off,
                              "phones": own, "danger": dangers})
        out.append({"text": t["text"], "phones": phone_list, "syllables": syll_list,
                    "weak": t["weak"]})
        prev_phone = phone_list[-1]
    return out
