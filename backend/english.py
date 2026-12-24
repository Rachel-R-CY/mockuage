"""English → 普通话谐音.

流程：g2p_en (CMUdict + neural OOV) → ARPAbet → 音节重组 + 代价最小化 DP → 拼音 → 汉字。
每个谐音字都记录它覆盖的音素下标 (phone indices)，供危险音标红和跟读反馈复用。
"""
from __future__ import annotations

import re
from functools import lru_cache

from hanzi_table import HANZI

ARPA_IPA = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "EH": "ɛ", "ER": "ɚ",
    "EY": "eɪ", "IH": "ɪ", "IY": "iː", "OW": "oʊ", "OY": "ɔɪ", "UH": "ʊ", "UW": "uː",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
    "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}
NASAL_CODA = {"N": ("n", 0.0), "NG": ("ng", 0.0), "M": ("n", 1.2)}

# 辅音 → 声母候选 (initial, cost)
ONSET = {
    "P": [("p", 0)], "B": [("b", 0)], "T": [("t", 0)], "D": [("d", 0)], "K": [("k", 0)], "G": [("g", 0)],
    "F": [("f", 0)], "V": [("w", 0.6), ("f", 0.8)], "TH": [("s", 0.8), ("x", 1.0)],
    "DH": [("d", 0.8), ("z", 1.0)], "S": [("s", 0), ("x", 0.3)], "Z": [("z", 0.3), ("s", 0.5), ("x", 0.6)],
    "SH": [("sh", 0), ("x", 0.3)], "ZH": [("r", 0.5), ("sh", 0.6)], "CH": [("ch", 0), ("q", 0.3)],
    "JH": [("zh", 0.3), ("j", 0.2)], "HH": [("h", 0)], "M": [("m", 0)], "N": [("n", 0)], "NG": [("n", 0.5)],
    "L": [("l", 0)], "R": [("r", 0.5), ("l", 0.8)], "W": [("w", 0)], "Y": [("y", 0)],
}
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


def transliterate_arpa(arpa: list[str]) -> list[dict]:
    """ARPAbet 列表 → 谐音音节列表 (DP 选总代价最小的切分)."""
    phones = [(re.sub(r"\d", "", p), (re.findall(r"\d", p) or ["1"])[0]) for p in arpa]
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
                if not opts:
                    continue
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
        s["hanzi"] = STANDALONE_HANZI.get(s["pinyin"], HANZI[s["pinyin"]]) if s["light"] else HANZI[s["pinyin"]]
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


@lru_cache(maxsize=1)
def _g2p():
    from g2p_en import G2p
    return G2p()


def to_ipa(base: str, stress: str, is_last: bool) -> str:
    if base == "AH" and stress == "0":
        return "ə"
    if base == "ER" and stress != "0":
        return "ɜː"
    if base == "IY" and stress == "0":
        return "i"
    return ARPA_IPA[base]


def analyze(text: str) -> list[dict]:
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    out = []
    g2p = _g2p()
    for w in words:
        arpa = [p for p in g2p(w) if re.sub(r"\d", "", p) in ARPA_IPA]
        if not arpa:
            continue
        phones = [(re.sub(r"\d", "", p), (re.findall(r"\d", p) or ["1"])[0]) for p in arpa]
        sylls = transliterate_arpa(arpa)
        phone_list = []
        for k, (b, st) in enumerate(phones):
            phone_list.append({"ipa": to_ipa(b, st, k == len(phones) - 1), "arpa": b,
                               "danger": phone_dangers(phones, k)})
        syll_list = []
        for s in sylls:
            dangers = []
            for k in range(s["start"], s["end"]):
                for d in phone_list[k]["danger"]:
                    if d not in dangers:
                        dangers.append(d)
            if s["light"] and phones[s["start"]][0] not in ("N", "NG", "M", "L", "R"):
                dangers.append("cluster")
            syll_list.append({"hanzi": s["hanzi"], "pinyin": s["pinyin"], "light": s["light"],
                              "phones": list(range(s["start"], s["end"])), "danger": dangers})
        out.append({"text": w, "phones": phone_list, "syllables": syll_list})
    return out
