# 评估 / Evaluation

## 阶段 1 · Baseline：speechocean762（2026-12-23）

**数据**：speechocean762 测试集，2500 条录音，47,369 个音素。录音来自普通话母语者朗读英语，每个音素有 0–2 的人工准确度评分（多位专家打分的平均）。
本文把人工分 < 1.0 的音素算作"念错"（mispronounced），占 4.2%。

**设置**：零样本 (zero-shot)。打分用 `wav2vec2-xlsr-53-espeak` + CTC forced alignment + GOP，**没有用 speechocean762 的训练集做任何训练或调参**。期望音素直接用数据集标注的 ARPAbet，经 `english.to_ipa` 转成 IPA。

复现：

```bash
.venv/bin/python eval/speechocean762.py
```

### 总体结果 / Overall

| 指标 | 数值 |
|---|---|
| 音素级 PCC（原始 GOP vs 人工） | **0.413** |
| 音素级 PCC（App 显示的 0–100 分 vs 人工） | 0.376 |
| 音素级 Spearman（GOP vs 人工） | 0.464 |
| 念错检测 AUC（GOP 越低越可能念错） | **0.860** |
| 念错检测最佳 F1（阈值 GOP < −5.2） | 0.321（P 0.27 / R 0.39） |
| 句子级 PCC（App 总分 vs 人工 accuracy） | 0.592 |

### 发现 / Findings

1. **排序能力不错，但阈值太严。**
   AUC 0.86，说明念错的音素 GOP 大多更低，模型能把它们排在前面。
   但 App 现在的规则（低于 60 分就提示）会标出 **25.5%** 的音素，而人工只认为 4.2% 念错了：precision 只有 13%。这就是"冤枉用户"，打击开口的信心，和产品理念正好相反。
   *Ranking is decent (AUC 0.86), but the app's current threshold flags 25.5% of phones vs. 4.2% truly wrong (precision 13%).*

2. **把 GOP 映射成 0–100 分的函数让相关性下降**（PCC 从 0.413 降到 0.376）。
   `gop_to_score` 是用 macOS TTS 拍脑袋定的指数函数，需要用数据重新拟合。

3. **危险音的检测和平均水平相当。**
   th、æ、ɪ、ʊ、z 的 AUC 在 0.88–0.92；L（0.83）和 V（0.84）偏弱。

4. **最弱的是弱读元音 AH（PCC 0.16，AUC 0.67）和 T（AUC 0.82）。**
   可能原因：CMUdict 里的 AH0 被转成 [ə]，而母语者常常把它弱化、甚至省略；词尾 t 常常不爆破，或者闪音化。这两类问题更多出在"期望音素"上，而不是用户真的念错了。

### 下一步 / Next steps

- [ ] **校准 (calibration)**：在 speechocean762 训练集上拟合 P(念对 | GOP, 音素)（逐音素的 logistic regression，或 isotonic regression），用它替换 `gop_to_score`，再在测试集上报告结果。
- [ ] **提示阈值**：按"precision ≥ 0.5"之类的目标为每个音素选阈值，宁可少提示也不要冤枉用户。
- [ ] **期望音素**：AH0、词尾 T、L 加上可接受变体（如 ə 可省略、t 可接受 ɾ/ʔ），再看 AUC 能否提升。
- [ ] 对照：同样设置下跑 L2-ARCTIC 的普通话说话人。
