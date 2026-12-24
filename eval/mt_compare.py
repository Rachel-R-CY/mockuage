"""换更强的翻译模型：在 travel100 上对比 zh→en。

系统：opus-mt-zh-en（现在用的，结果来自 eval/travel_eval.py mt）、NLLB-200-distilled-600M、
      Qwen3-0.6B、Qwen2.5-1.5B-Instruct、Qwen3-1.7B、Qwen2.5-7B-Instruct 4-bit (MLX)（模型文件放在 models/ 下）。
LLM 用同一个简单提示词（不含测试集里的任何例子），贪心解码；Qwen3 关闭 thinking。
输出：chrF、平均每句耗时、所有译文（供人工标注意思错误，标注见 data/eval/travel100_mt_labels.json）。
运行：.venv/bin/python eval/mt_compare.py [system ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "eval" / "results"
DATA = [json.loads(l) for l in open(ROOT / "data/eval/travel100.jsonl", encoding="utf-8")]

PROMPT = ("Translate the Chinese sentence into natural, everyday spoken English. "
          "Keep the meaning exactly; do not add or drop information. Output only the English sentence.")
MLX = {"qwen2.5-7b-4bit": "qwen2.5-7b-instruct-4bit"}
LLMS = {"qwen3-0.6b": "qwen3-0.6b", "qwen2.5-1.5b": "qwen2.5-1.5b-instruct", "qwen3-1.7b": "qwen3-1.7b"}


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_llm(name: str) -> tuple[list[str], float]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = MODELS / LLMS[name]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to(device()).eval()
    outs, t0 = [], time.time()
    for d in DATA:
        msgs = [{"role": "system", "content": PROMPT}, {"role": "user", "content": d["zh"]}]
        kw = {"enable_thinking": False} if "qwen3" in name else {}
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            o = model.generate(**ids, max_new_tokens=64, do_sample=False)
        s = tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        s = s.split("\n")[0].strip().strip('"“”')
        outs.append(s)
    return outs, (time.time() - t0) / len(DATA)


def run_mlx(name: str) -> tuple[list[str], float]:
    """MLX 4-bit 量化模型（Apple Silicon）：7B 级别在 18 GB 内存的 Mac 上也能跑。"""
    from mlx_lm import generate, load
    model, tok = load(str(MODELS / MLX[name]))
    outs, t0 = [], time.time()
    for d in DATA:
        msgs = [{"role": "system", "content": PROMPT}, {"role": "user", "content": d["zh"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        s = generate(model, tok, prompt=text, max_tokens=64, verbose=False).strip()
        outs.append(s.split("\n")[0].strip().strip('"“”'))
    return outs, (time.time() - t0) / len(DATA)


def run_nllb() -> tuple[list[str], float]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    path = MODELS / "nllb-200-distilled-600M"
    tok = AutoTokenizer.from_pretrained(path, src_lang="zho_Hans")
    model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
    outs, t0 = [], time.time()
    for d in DATA:
        b = tok(d["zh"], return_tensors="pt")
        with torch.inference_mode():
            o = model.generate(**b, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"), num_beams=4, max_length=160)
        outs.append(tok.decode(o[0], skip_special_tokens=True).strip())
    return outs, (time.time() - t0) / len(DATA)


def tatoeba(n: int = 300):
    """Tatoeba 短句（和 eval/mt_eval.py 同一批 300 句）：小模型 vs 7B，en 和 ja 都比。"""
    import numpy as np
    from sacrebleu.metrics import CHRF
    sys.path.insert(0, str(ROOT / "eval")); sys.path.insert(0, str(ROOT / "backend"))
    import mt_eval
    import translate
    chrf, cmn, rng = CHRF(), mt_eval.read_sentences("cmn"), np.random.default_rng(0)
    lines = [f"Tatoeba zh→X, n = {n}: small model vs {translate.LLM_NAME} (chrF, max over references)"]
    for lang in ("en", "ja"):
        data = mt_eval.pairs(lang, n, cmn)
        src = [x for x, _ in data]
        small = [h for k in range(0, n, 16) for h in translate.translate(src[k:k + 16], lang)]
        t0 = time.time()
        llm = [translate._llm(x, lang) for x in src]
        sec = (time.time() - t0) / n
        bad = sum(not translate.LOOKS_RIGHT[lang](h) for h in llm)
        llm_fb = [h if translate.LOOKS_RIGHT[lang](h) else s for h, s in zip(llm, small)]
        sc = {k: np.array([max(chrf.sentence_score(h, [r]).score for r in refs) for h, (_, refs) in zip(v, data)])
              for k, v in (("small", small), ("llm+fallback", llm_fb))}
        d = sc["llm+fallback"] - sc["small"]
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        lines.append(f"  [{lang}] {translate.ENGINE_NAME[lang]} {sc['small'].mean():.1f} → 7B {sc['llm+fallback'].mean():.1f}"
                     f"  Δ {d.mean():+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]"
                     f"  · 7B {sec:.2f}s/sent · fallback used {bad}/{n}")
        for i in np.argsort(d)[:3].tolist() + np.argsort(-d)[:3].tolist():
            lines.append(f"     {src[i]} | small: {small[i]} | 7B: {llm_fb[i]} | ref: {data[i][1][0]}")
    (OUT / "mt_compare_tatoeba.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    import sacrebleu
    if sys.argv[1:] == ["--tatoeba"]:
        return tatoeba()
    res_path = OUT / "mt_compare.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    if "opus-mt" not in res:
        rows = [json.loads(l) for l in open(OUT / "travel_mt.jsonl", encoding="utf-8")]
        res["opus-mt"] = {"out": [r["beam"] for r in rows], "sec": None}
    for name in sys.argv[1:] or ["nllb", *LLMS]:
        outs, sec = run_nllb() if name == "nllb" else run_mlx(name) if name in MLX else run_llm(name)
        res[name] = {"out": outs, "sec": sec}
        res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"{name}: {sec:.2f}s/sentence", flush=True)
    ref = [d["en"] for d in DATA]
    for name, r in res.items():
        print(f"{name:14s} chrF {sacrebleu.corpus_chrf(r['out'], [ref]).score:.1f}"
              + (f"  {r['sec']:.2f}s/sent" if r["sec"] else ""))


if __name__ == "__main__":
    main()
