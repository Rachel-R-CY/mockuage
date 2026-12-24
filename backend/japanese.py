"""Japanese → 普通话谐音.

流程：pykakasi (汉字→假名) → 助词修正 → mora 切分 → 查表得到 IPA + 汉字谐音。
日语是 CV mora 结构，与普通话音节天然接近，所以用确定性的查表而不是 DP。

规则说明：
- 词中的 か/た 行不送气，更接近普通话 g/d（ありがとう → 阿里嘎多），这也正是清浊危险音的来源。
- ん 并入前一个字作鼻韵尾（こん → 空）。
- 长音在汉字后加 '～'，促音 っ 用 '·' 表示停顿。
"""
from __future__ import annotations

from functools import lru_cache

import tones
from hanzi_table import HANZI

# 每行：假名 | IPA (空格分隔) | 词首 汉字:拼音 | 词中 汉字:拼音 (空=同词首) | 危险音
_TABLE = """
あ|a|阿:a||
い|i|伊:yi||
う|ɯ|乌:wu||u_jp
え|e|诶:ei||
お|o|哦:o||
か|k a|卡:ka|嘎:ga|voicing
き|k i|奇:qi|吉:ji|ki_gi
く|k ɯ|库:ku|古:gu|
け|k e|开:kai|该:gai|
こ|k o|扣:kou|够:gou|
が|ɡ a|嘎:ga||voicing
ぎ|ɡ i|吉:ji||voicing,ki_gi
ぐ|ɡ ɯ|古:gu||voicing
げ|ɡ e|该:gai||voicing
ご|ɡ o|够:gou||voicing
さ|s a|萨:sa||
し|ɕ i|西:xi||
す|s ɯ|斯:si||u_jp
せ|s e|赛:sai||
そ|s o|搜:sou||
ざ|z a|扎:za||voicing
じ|dʑ i|吉:ji||
ず|z ɯ|兹:zi||voicing
ぜ|z e|贼:zei||voicing
ぞ|z o|邹:zou||voicing
た|t a|他:ta|搭:da|voicing
ち|tɕ i|七:qi||
つ|ts ɯ|次:ci||tsu
て|t e|太:tai|得:dei|voicing
と|t o|托:tuo|多:duo|voicing
だ|d a|搭:da||voicing
ぢ|dʑ i|吉:ji||
づ|z ɯ|兹:zi||voicing
で|d e|得:dei||voicing
ど|d o|多:duo||voicing
な|n a|那:na||
に|n i|尼:ni||
ぬ|n ɯ|奴:nu||
ね|n e|内:nei||
の|n o|诺:nuo||
は|h a|哈:ha||
ひ|ç i|希:xi||
ふ|ɸ ɯ|夫:fu||fu
へ|h e|黑:hei||
ほ|h o|吼:hou||
ば|b a|巴:ba||voicing
び|b i|比:bi||voicing
ぶ|b ɯ|布:bu||voicing
べ|b e|贝:bei||voicing
ぼ|b o|波:bo||voicing
ぱ|p a|帕:pa||
ぴ|p i|皮:pi||
ぷ|p ɯ|普:pu||
ぺ|p e|佩:pei||
ぽ|p o|坡:po||
ま|m a|马:ma||
み|m i|密:mi||
む|m ɯ|木:mu||
め|m e|美:mei||
も|m o|摸:mo||
や|j a|呀:ya||
ゆ|j ɯ|优:you||
よ|j o|哟:yo||
ら|ɾ a|拉:la||ra
り|ɾ i|里:li||ra
る|ɾ ɯ|卢:lu||ra
れ|ɾ e|雷:lei||ra
ろ|ɾ o|洛:luo||ra
わ|w a|哇:wa||
を|o|哦:o||
きゃ|k j a|恰:qia|加:jia|ki_gi
きゅ|k j ɯ|秋:qiu|久:jiu|ki_gi
きょ|k j o|巧:qiao|娇:jiao|ki_gi
ぎゃ|ɡ j a|加:jia||voicing
ぎゅ|ɡ j ɯ|久:jiu||voicing
ぎょ|ɡ j o|娇:jiao||voicing
しゃ|ɕ a|夏:xia||
しゅ|ɕ ɯ|修:xiu||
しょ|ɕ o|小:xiao||
じゃ|dʑ a|加:jia||
じゅ|dʑ ɯ|久:jiu||
じょ|dʑ o|娇:jiao||
ちゃ|tɕ a|恰:qia||
ちゅ|tɕ ɯ|秋:qiu||
ちょ|tɕ o|巧:qiao||
にゃ|ɲ a|娘:niang||
にゅ|ɲ ɯ|纽:niu||
にょ|ɲ o|鸟:niao||
ひゃ|ç a|夏:xia||
ひゅ|ç ɯ|修:xiu||
ひょ|ç o|小:xiao||
みゃ|m j a|喵:miao||
みゅ|m j ɯ|缪:miu||
みょ|m j o|妙:miao||
りゃ|ɾ j a|俩:lia||ra
りゅ|ɾ j ɯ|刘:liu||ra
りょ|ɾ j o|辽:liao||ra
ふぁ|ɸ a|法:fa||fu
ふぃ|ɸ i|菲:fei||fu
てぃ|t i|提:ti||
でぃ|d i|迪:di||
"""

MORA = {}
for line in _TABLE.strip().splitlines():
    kana, ipa, ini, med, dang = line.split("|")
    h1, p1 = ini.split(":")
    h2, p2 = med.split(":") if med else (h1, p1)
    MORA[kana] = {"ipa": ipa.split(), "init": (h1, p1), "med": (h2, p2),
                  "danger": [d for d in dang.split(",") if d]}

SMALL = set("ゃゅょぁぃぅぇぉ")
VOWEL_OF = {"a": "a", "i": "i", "ɯ": "ɯ", "e": "e", "o": "o"}
LONG_IPA = {"a": "aː", "i": "iː", "ɯ": "ɯɯ", "e": "eː", "o": "oː"}
# ん 作韵尾：拼音韵母 → 加 n/ng 后的韵母
N_CODA = {"a": "an", "ia": "ian", "i": "in", "u": "un", "ei": "en", "ai": "an", "o": "ong", "uo": "ong",
          "ou": "ong", "iao": "iang", "iu": "in"}
import re

PARTICLE_WA = re.compile(r"(これ|それ|あれ|どれ|ここ|そこ|あそこ|わたし|ぼく|きょう|では|には|とは)は")
LEXICON = {"こんにちは": "こんにちわ", "こんばんは": "こんばんわ"}


def kata2hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


@lru_cache(maxsize=1)
def _kks():
    import pykakasi
    return pykakasi.kakasi()


def to_chunks(text: str) -> list[tuple[str, str]]:
    """原文 → [(原文片段, 平假名读音)]，并修正助词 は/へ/を。"""
    for k, v in LEXICON.items():
        text = text.replace(k, v)
    chunks = []
    for item in _kks().convert(text):
        orig, hira = item["orig"], kata2hira(item["hira"])
        if not any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" or c == "ー" for c in orig):
            continue
        if chunks and hira[:1] in ("は", "へ") and len(hira) > 0:
            # 紧跟在实词后、位于片段开头的 は/へ 视为助词
            hira = ("わ" if hira[0] == "は" else "え") + hira[1:]
        hira = hira.replace("を", "お")
        hira = PARTICLE_WA.sub(lambda m: m.group(1) + "わ", hira)
        # 送假名 / 短助词并入前一个片段（待っ + て → 待って）
        short_kana = len(orig) <= 2 and all("\u3040" <= c <= "\u309f" for c in orig) and orig[0] not in "わおえ"
        if chunks and (short_kana or chunks[-1][1].endswith("っ")):
            po, ph = chunks[-1]
            chunks[-1] = (po + orig, ph + hira)
            continue
        chunks.append((orig, hira))
    return chunks


def split_mora(hira: str) -> list[str]:
    out = []
    for c in hira:
        if c in SMALL and out:
            out[-1] += c
        else:
            out.append(c)
    return out


def analyze(text: str, tone_aware: bool | None = None) -> list[dict]:
    words = []
    for orig, hira in to_chunks(text):
        phones: list[dict] = []
        sylls: list[dict] = []
        pending_sokuon = False
        morae = split_mora(hira)
        for k, m in enumerate(morae):
            last_vowel = phones[-1]["ipa"] if phones and phones[-1]["ipa"] in VOWEL_OF else None
            if m == "っ":
                sylls.append({"hanzi": "·", "pinyin": "", "light": True, "phones": [], "danger": ["sokuon"]})
                pending_sokuon = True
                continue
            if m == "ー" or (last_vowel and _is_long(last_vowel, m)):
                if last_vowel:
                    phones[-1]["ipa"] = LONG_IPA[last_vowel]
                    if "chouon" not in phones[-1]["danger"]:
                        phones[-1]["danger"].append("chouon")
                    s = sylls[-1]
                    s["hanzi"] += "～"
                    if "chouon" not in s["danger"]:
                        s["danger"].append("chouon")
                continue
            if m == "ん":
                phones.append({"ipa": "ɴ", "danger": []})
                prev = sylls[-1] if sylls and sylls[-1]["pinyin"] else None
                merged = False
                if prev:
                    ini, fin = _split_pinyin(prev["pinyin"])
                    nf = N_CODA.get(fin)
                    nxt = morae[k + 1] if k + 1 < len(morae) else ""
                    if nf and nxt and nxt[0] in "かきくけこがぎぐげご" and nf.endswith("n") and ini + nf + "g" in HANZI:
                        nf = nf + "g"  # ん 在 k/g 前读 [ŋ]
                    if nf:
                        py = ini + nf
                        if py in HANZI:
                            prev["pinyin"], prev["hanzi"] = py, HANZI[py]
                            prev["phones"].append(len(phones) - 1)
                            merged = True
                if not merged:
                    sylls.append({"hanzi": "恩", "pinyin": "en", "light": False,
                                  "phones": [len(phones) - 1], "danger": []})
                continue
            info = MORA.get(m)
            if info is None:
                if len(m) > 1:  # 罕见拗音：拆开
                    info = MORA.get(m[0])
                if info is None:
                    continue
            h, py = info["init"] if k == 0 else info["med"]
            start = len(phones)
            for p in info["ipa"]:
                phones.append({"ipa": p, "danger": list(info["danger"])})
            dangers = list(info["danger"])
            if pending_sokuon:
                dangers.append("sokuon")
                pending_sokuon = False
            sylls.append({"hanzi": h, "pinyin": py, "light": False,
                          "phones": list(range(start, len(phones))), "danger": dangers})
        for s in sylls:
            # 声调选字：日语每拍音高比较平，优先第一声的字（见 tones.py）；长音记号～保留在字后
            if s["pinyin"]:
                tail = "～" if s["hanzi"].endswith("～") else ""
                ch, tone = tones.pick(s["pinyin"], s["hanzi"].rstrip("～"), "flat", tone_aware)
                s["hanzi"], s["tone"] = ch + tail, tone
            else:
                s["tone"] = 0
            s["pinyin_mark"] = tones.mark(s["pinyin"], s["tone"])
        if phones:
            words.append({"text": orig, "reading": hira, "phones": phones, "syllables": sylls})
    return words


def _is_long(last_vowel: str, m: str) -> bool:
    """ああ / いい / うう / えい / おう / おお 视为长音."""
    pairs = {("a", "あ"), ("i", "い"), ("ɯ", "う"), ("e", "い"), ("e", "え"), ("o", "う"), ("o", "お")}
    return (last_vowel, m) in pairs


_INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r",
             "z", "c", "s", "y", "w"]


def _split_pinyin(py: str) -> tuple[str, str]:
    for ini in _INITIALS:
        if py.startswith(ini):
            fin = py[len(ini):]
            return ini, fin
    return "", py
