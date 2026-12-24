"""句子级处理：把"一个词一个词查字典"改成"按整句真实的读法"转写。

三件事（features 可以单独开关，方便做消融评估）：
  norm  文本规范化：数字、时间、a.m./p.m.、Wi-Fi 等转成要念的英文词（以前数字会被直接丢掉）
  weak  虚词弱读：to/a/the/of/and/for/can… 在句中用弱读音（to → tə 特，而不是 tuː 兔）
  link  连读：前一个词以辅音结尾、后一个词以元音开头，就把这个辅音挪给后一个词（Can I → kə | naɪ）

规则表 (WEAK / OVERRIDES / 数字词) 会被 tools/build_web.py 导出给在线版的 engine.js，两边逻辑一一对应。
"""
from __future__ import annotations

import re

FEATURES = ("norm", "weak", "link")
# 默认开启的：travel100 评估里 norm 显著有效；weak 无显著差别但读法正确、显示清楚，保留；
# link 无显著收益，而且让字错位、更难认（What time is it → 泰 密兹），默认关（MOCKUAGE_LINK=1 打开）
DEFAULT = ("norm", "weak")

# 词 → 句中弱读（ARPAbet）。元组 = (辅音前, 元音前)；只在后面还有词（不在句末/停顿前）时使用
WEAK = {
    "a": ("AH0", "AH0"), "an": ("AH0 N", "AH0 N"), "the": ("DH AH0", "DH IY0"),
    "to": ("T AH0", "T UW0"), "of": ("AH0 V", "AH0 V"), "and": ("AH0 N", "AH0 N D"),
    "for": ("F ER0", "F ER0"), "from": ("F R AH0 M", "F R AH0 M"), "at": ("AH0 T", "AH0 T"),
    "can": ("K AH0 N", "K AH0 N"), "was": ("W AH0 Z", "W AH0 Z"), "were": ("W ER0", "W ER0"),
    "are": ("ER0", "ER0"), "some": ("S AH0 M", "S AH0 M"), "than": ("DH AH0 N", "DH AH0 N"),
    "as": ("AH0 Z", "AH0 Z"), "or": ("ER0", "ER0"), "your": ("Y ER0", "Y ER0"),
    "does": ("D AH0 Z", "D AH0 Z"), "but": ("B AH0 T", "B AH0 T"), "them": ("DH AH0 M", "DH AH0 M"),
}
# 词典里没有、或者读法特殊的写法
OVERRIDES = {"wi-fi": "W AY1 F AY2", "a.m.": "EY1 EH1 M", "p.m.": "P IY1 EH1 M", "ok": "OW2 K EY1"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# 不挪的辅音：NG/HH 当不了声母；词尾的 L 是暗 l（舌根音），挪过去念成清晰的 l 反而不像
NO_LINK = {"NG", "HH", "L"}

TOKEN_RE = re.compile(r"[ap]\.m\.?|[A-Za-z]+(?:['\-][A-Za-z]+)*|\d+(?::\d\d)?|[,.!?;:()\"]", re.I)


def number_words(n: int) -> list[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [ONES[n // 100], "hundred"] + (number_words(n % 100) if n % 100 else [])
    if n < 10000:
        return number_words(n // 1000) + ["thousand"] + (number_words(n % 1000) if n % 1000 else [])
    return [ONES[int(d)] for d in str(n)]  # 太长的数字逐位念


def spoken(tok: str) -> list[str]:
    """一个显示的词 → 要念的词（小写）。"""
    t = tok.lower()
    if re.fullmatch(r"[ap]\.m\.?", t):
        return [t.rstrip(".") + "."]  # a.m. / p.m. 走 OVERRIDES
    m = re.fullmatch(r"(\d+):(\d\d)", t)
    if m:
        h, mm = int(m.group(1)), int(m.group(2))
        return number_words(h) + ([] if mm == 0 else ["oh"] + number_words(mm) if mm < 10 else number_words(mm))
    if t.isdigit():
        return number_words(int(t))
    if "-" in t and t not in OVERRIDES:
        return t.split("-")  # check-in → check + in
    return [t]


def tokenize(text: str, norm: bool = True) -> list[dict]:
    """→ [{text, words, brk}]；brk=True 表示这个词前面有标点停顿（不连读）。"""
    out, brk = [], True
    for m in TOKEN_RE.finditer(text):
        t = m.group(0)
        if re.fullmatch(r"[,.!?;:()\"]", t):
            brk = True
            continue
        if not norm and not re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", t):
            # 关掉 norm = 旧行为：只认纯字母词（数字丢掉，连字符词拆开）
            for part in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t):
                out.append({"text": part, "words": [part.lower()], "brk": brk})
                brk = False
            continue
        out.append({"text": t, "words": spoken(t), "brk": brk})
        brk = False
    return out


def plan(text: str, pron, vowels, features=FEATURES) -> list[dict]:
    """整句规划：每个显示词的音素 (arpa，用于音标/危险音) 和用于谐音转写的音素 (translit)。

    pron(word) → ARPAbet 列表或 None（查不到）。
    返回 [{text, arpa, translit, borrowed: bool, gave: bool}]；查不到读音的词 arpa=None。
    """
    feats = set(features)
    toks = tokenize(text, "norm" in feats)
    for k, t in enumerate(toks):
        arpa = []
        for w in t["words"]:
            p = OVERRIDES[w].split() if w in OVERRIDES and "norm" in feats else pron(w)
            if not p:
                arpa = None
                break
            arpa += p
        t["arpa"] = arpa
    base = lambda p: re.sub(r"\d", "", p)  # noqa: E731
    for k, t in enumerate(toks):
        if t["arpa"] is None:
            continue
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        phrase_goes_on = nxt is not None and not nxt["brk"] and nxt["arpa"]
        w = t["text"].lower()
        if "weak" in feats and w in WEAK and phrase_goes_on and len(t["words"]) == 1:
            before_vowel = base(nxt["arpa"][0]) in vowels
            t["arpa"] = WEAK[w][1 if before_vowel else 0].split()
            t["weak"] = True
        t.setdefault("weak", False)
        t["translit"], t["borrowed"], t["gave"] = list(t["arpa"]), False, False
    if "link" in feats:
        for k in range(1, len(toks)):
            a, b = toks[k - 1], toks[k]
            # 不连环连读：一个词要么借进一个辅音，要么借出一个，不能都有（不然 flight is at → 夫赖 替 泽 泰…，词认不出来）
            if b["brk"] or a["arpa"] is None or b["arpa"] is None or a["gave"] or a["borrowed"]:
                continue
            last = base(a["translit"][-1]) if a["translit"] else None
            if (len(a["translit"]) >= 2 and last not in vowels and last not in NO_LINK
                    and base(b["translit"][0]) in vowels):
                b["translit"] = [a["translit"][-1]] + b["translit"]
                a["translit"] = a["translit"][:-1]
                a["gave"], b["borrowed"] = True, True
    return toks
