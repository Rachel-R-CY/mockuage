"""实验：n-best 回译重排（beam 8 取前 4 个候选，各自回译成中文，选回译和原句最像的）。结论：修好 2 个错、又弄坏 2 个，净收益为 0，没有采用。
运行：.venv/bin/python eval/mt_rerank_experiment.py（需要先跑 eval/travel_eval.py mt）
"""
import json, sys, torch, sacrebleu
sys.path.insert(0, "backend")
import translate as T
rows=[json.loads(l) for l in open("eval/results/travel_mt.jsonl")]
tok, model = T._load("marian", "opus-mt-zh-en")
out=[]
for r in rows:
    b = tok([r["zh"]], return_tensors="pt")
    with torch.inference_mode():
        o = model.generate(**b, num_beams=8, num_return_sequences=4, max_length=160)
    cands = list(dict.fromkeys(s.strip() for s in tok.batch_decode(o, skip_special_tokens=True)))
    backs = T.translate(cands, "en", back=True)
    sims = [sacrebleu.sentence_chrf(" ".join(bk), [" ".join(r["zh"])]).score for bk in backs]
    # 回译相似度为主，排名靠后的候选扣一点分（-2/名），避免为了回译像而选不通顺的句子
    best = max(range(len(cands)), key=lambda i: sims[i] - 2 * i)
    out.append({"zh": r["zh"], "beam": r["beam"], "rerank": cands[best], "cands": cands, "sims": sims})
json.dump(out, open("eval/results/travel_mt_rerank.json", "w"), ensure_ascii=False, indent=1)
for o in out:
    if o["rerank"] != o["beam"]: print(o["zh"], "|", o["beam"], "→", o["rerank"])
