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
| 念错检测 AUC（GOP 越低越可能念错） | **0.843** |
| 句子级 PCC（App 总分 vs 人工 accuracy） | 0.592 |

### 发现 / Findings

1. **排序能力不错，但阈值太严。**
   AUC 0.84，说明念错的音素 GOP 大多更低，模型能把它们排在前面。
   但 App 现在的规则（低于 60 分就提示）会标出 **25.5%** 的音素，而人工只认为 4.2% 念错了：precision 只有 13%。这就是"冤枉用户"，打击开口的信心，和产品理念正好相反。
   *Ranking is decent (AUC 0.84), but the app's current threshold flags 25.5% of phones vs. 4.2% truly wrong (precision 13%).*

2. **把 GOP 映射成 0–100 分的函数让相关性下降**（PCC 从 0.413 降到 0.376）。
   `gop_to_score` 是用 macOS TTS 拍脑袋定的指数函数，需要用数据重新拟合。

3. **危险音的检测和平均水平相当。**
   th、æ、ɪ、ʊ 的 AUC 在 0.89–0.92；R（0.77）、L（0.78）、V（0.82）偏弱。

4. **最弱的是弱读元音 AH（PCC 0.16，AUC 0.67）和 T（AUC 0.82）。**
   可能原因：CMUdict 里的 AH0 被转成 [ə]，而母语者常常把它弱化、甚至省略；词尾 t 常常不爆破，或者闪音化。这两类问题更多出在"期望音素"上，而不是用户真的念错了。

> **更正（同日）**：最初报告的 AUC 是 0.860，危险音的逐音素 AUC 也偏高。原因是当时自己写的 AUC 函数没有处理并列值，而 GOP 有大量恰好为 0 的值。改用平均秩之后，正确值是 0.843，上面的数字都已更新。

### 下一步（已在下一节完成前两项）/ Next steps

- [x] **校准 (calibration)**：在 speechocean762 训练集上拟合 P(念对 | GOP, 音素)（逐音素的 logistic regression，或 isotonic regression），用它替换 `gop_to_score`，再在测试集上报告结果。
- [x] **提示阈值**：按"precision ≥ 0.5"之类的目标为每个音素选阈值，宁可少提示也不要冤枉用户。
- [ ] **期望音素**：AH0、词尾 T、L 加上可接受变体（如 ə 可省略、t 可接受 ɾ/ʔ），再看 AUC 能否提升。
- [ ] 对照：同样设置下跑 L2-ARCTIC 的普通话说话人。

---

## 阶段 1 · 校准：speechocean762 训练集 → 测试集（2026-12-23）

**方法**（`eval/calibrate.py`）：
- 先在训练集（另外 125 位说话人，和测试集不重叠）上跑同样的 GOP。
- 拟合逐音素的 logistic regression：logit P(念对) = (a + aₚ) + (b + bₚ)·GOP。
- L2 正则把每个音素的参数收缩到全局曲线，样本少的音素就退回全局曲线。正则强度用按说话人分组的 5 折交叉验证选。
- App 显示的分数 = 100·P(念对)。
- 提示阈值有两个：
  - 普通音：在训练集上最大化 F0.5（偏重 precision），得到 τ = 0.62。
  - 危险音：最大化 F2（偏重 recall），得到 τ_danger = 0.87。

复现：

```bash
.venv/bin/python eval/speechocean762.py --split train
.venv/bin/python eval/calibrate.py
```

### 测试集结果 / Test results

| 指标 | 校准前 | 校准后 |
|---|---|---|
| 音素级 PCC（分数 vs 人工） | 0.376 | **0.484** |
| 念错检测 AUC | 0.843 | **0.864** |
| 句子级 PCC | 0.592 | **0.631** |
| 被提示的音素比例（人工认为念错：4.2%） | 25.5% | **5.1%** |
| 提示的 precision / recall | 0.13 / 0.81 | **0.32 / 0.39** |
| 只看危险音：提示比例 · P · R | 29.1% · 0.13 · 0.82 | 11.8% · 0.22 · 0.56 |

如果所有音都只用一个阈值 τ = 0.62：被提示比例 2.6%，P 0.47 / R 0.29；但危险音的召回只有 0.23。所以危险音单独设了阈值。

### 发现 / Findings

1. **校准有效。** 相关性、AUC、句子级 PCC 全部提升，被提示的比例从 25.5% 降到 5.1%，和人工判断的念错比例接近。用 macOS 语音做的对照测试里，标准发音（英语 3 句、日语 2 句）一个音都没被误标。
   *Calibration improves every metric and cuts false alarms from 25.5% to 5.1% of phones.*

2. **标注标准和产品目标不一致。** 这是本阶段最重要的发现。下表是测试集里模型听到的典型替换，以及人工给这些音的评分（0–2）：

| 期望 → 模型听到 | 次数 | 人工平均分 | 人工判为念错 |
|---|---|---|---|
| θ → s | 186 | 1.80 | 1% |
| ð → z | 327 | 1.92 | 1% |
| ð → d | 113 | 1.78 | 5% |
| v → w | 34 | 1.65 | 3% |
| ɹ → l | 38 | 1.40 | 21% |
| θ → t | 13 | 0.54 | 77% |

   speechocean762 的标注员（以可懂度为标准）基本**接受** th→s、ð→z、v→w 这类"中式替换"。而这些恰恰是华音想教的危险音。所以拿这份数据校准，模型也会学着"放过"它们。例如用中文语音念"三克油"，th 校准后得 88 分，不会被提示。
   *The annotators largely accept th→s, ð→z, v→w (≤5% judged wrong). A model calibrated to them inherits that leniency, which conflicts with the product goal of teaching exactly these sounds.*

### 下一步 / Next steps

- [ ] **产品决定**：危险音的目标标准是"听得懂"还是"接近母语"？如果是后者，可以加一条基于替换类型的规则：模型明确听到 θ→s、v→w 等已知中式替换时，无论校准分多少都提示。这条规则不能用 speechocean762 验证，需要另找标注（或做小规模人工评估）。
- [ ] 日语目前直接沿用英语的校准（日语特有的音用全局曲线），还没有日语的人工标注数据可以验证。
- [ ] 期望音素：给 AH0、词尾 T、L 加可接受变体。
- [ ] L2-ARCTIC 普通话说话人：它标注的是具体的替换类型，可以检查上面的规则。
