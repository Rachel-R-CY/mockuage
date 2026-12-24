"""中文 → 外语翻译 + 回译（本地开源模型，不需要 API key）。

用户不会外语，所以主要输入是中文：先翻译成目标语言，再把译文译回中文给用户核对意思。
- 英语：Helsinki-NLP opus-mt-zh-en（翻译）/ opus-mt-en-zh（回译），MarianMT，各约 300 MB
- 日语：facebook/m2m100_418M（一个模型做两个方向），约 1.9 GB
- 可选的更强正向翻译：Qwen2.5-7B-Instruct 4-bit（MLX，约 4 GB，只能在 Apple Silicon 上跑）。
  travel100 上意思错误 7 → 3（见 docs/EVAL.md）。有模型且装了 mlx-lm 时自动使用；
  输出不像目标语言（例如夹着没翻译的中文）时自动退回 opus-mt / m2m100。
  回译仍然用 opus-mt / m2m100：用另一个独立的模型核对，才不会把同一个模型的错误掩盖掉。
  设 MOCKUAGE_MT=small 可以强制只用小模型。
模型放在 models/（不进 git），由 README 里的 curl 命令下载；第一次用到时才加载。
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from pathlib import Path

MODELS = Path(os.environ.get("MOCKUAGE_MT_DIR", Path(__file__).resolve().parent.parent / "models"))
_lock = threading.Lock()

# 目标语言 → (正向引擎, 回译引擎)。引擎：("marian", 目录) 或 ("m2m", 目录, 源语言, 目标语言)
ENGINES = {
    "en": (("marian", "opus-mt-zh-en"), ("marian", "opus-mt-en-zh")),
    "ja": (("m2m", "m2m100_418M", "zh", "ja"), ("m2m", "m2m100_418M", "ja", "zh")),
}
ENGINE_NAME = {"en": "opus-mt-zh-en", "ja": "m2m100_418M"}
LLM_LANGS = {"en"}  # 日语是否也用 LLM：看 eval/mt_compare.py --ja 的结果


LLM_DIR = MODELS / "qwen2.5-7b-instruct-4bit"
LLM_NAME = "Qwen2.5-7B-Instruct 4-bit"
LANG_NAME = {"en": "English", "ja": "Japanese"}
PROMPT = ("Translate the Chinese sentence into natural, everyday spoken {lang}. "
          "Keep the meaning exactly; do not add or drop information. Output only the {lang} sentence.")
# 译文看起来像目标语言吗：英语里不能夹汉字；日语里要有假名
LOOKS_RIGHT = {"en": lambda s: bool(s) and not re.search(r"[\u3400-\u9fff]", s),
               "ja": lambda s: bool(re.search(r"[\u3040-\u30ff]", s))}


def llm_available() -> bool:
    if os.environ.get("MOCKUAGE_MT") == "small" or not (LLM_DIR / "config.json").exists():
        return False
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _load_llm():
    from mlx_lm import load
    return load(str(LLM_DIR))


def _llm(text: str, lang: str) -> str:
    from mlx_lm import generate
    with _lock:  # MLX 的模型不做并发调用
        model, tok = _load_llm()
        msgs = [{"role": "system", "content": PROMPT.format(lang=LANG_NAME[lang])}, {"role": "user", "content": text}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = generate(model, tok, prompt=prompt, max_tokens=96, verbose=False)
    return out.strip().split("\n")[0].strip().strip('"“”「」')


def available(lang: str) -> bool:
    return lang in ENGINES and all((MODELS / e[1] / "config.json").exists() for e in ENGINES[lang])


@lru_cache(maxsize=4)
def _load(kind: str, name: str):
    import torch  # noqa: F401
    path = MODELS / name
    if kind == "marian":
        from transformers import MarianMTModel, MarianTokenizer
        return MarianTokenizer.from_pretrained(path), MarianMTModel.from_pretrained(path).eval()
    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
    return M2M100Tokenizer.from_pretrained(path), M2M100ForConditionalGeneration.from_pretrained(path).eval()


def _run(engine: tuple, texts: list[str]) -> list[str]:
    import torch
    kind, name = engine[0], engine[1]
    with _lock:  # 防止预加载线程和请求线程同时加载同一个模型
        tok, model = _load(kind, name)
    kw = {"num_beams": 4, "max_length": 160}
    if kind == "m2m":
        tok.src_lang = engine[2]
        kw["forced_bos_token_id"] = tok.get_lang_id(engine[3])
    with torch.inference_mode():
        batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        out = model.generate(**batch, **kw)
    return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]


def translate(texts: list[str], lang: str, back: bool = False) -> list[str]:
    """zh → lang；back=True 时 lang → zh。"""
    return _run(ENGINES[lang][1 if back else 0], texts)


def zh_to(text: str, lang: str) -> dict:
    out, engine = None, ENGINE_NAME[lang]
    if lang in LLM_LANGS and llm_available():
        cand = _llm(text, lang)
        if LOOKS_RIGHT[lang](cand):
            out, engine = cand, LLM_NAME
    if out is None:
        out = translate([text], lang)[0]
    # 回译按句切开再译：opus-mt 遇到多句输入常常只译第一句，会让用户以为后面的意思丢了
    parts = [x for x in re.split(r"(?<=[.!?。！？])\s*", out) if x.strip()] or [out]
    back = "".join(translate(parts, lang, back=True))
    return {"text": out, "back": back, "engine": engine}
