# 华音 Huayin — Roadmap

> 原则：MVP 已证明 **能做出来 (feasibility)**；接下来证明 **有用、做得对 (validity)**。
> 每个阶段开始前写一页：要验证什么假设、用什么指标、怎样算成功。

## 核心假设 / Hypotheses

| # | 假设 | 验证方式 |
|---|---|---|
| H1 | 谐音能帮人更快开口 | 小规模用户测试：有谐音 vs 无谐音 |
| H2 | 谐音"念起来像" | 人工打分 + 自动指标（中文 TTS 念谐音字 → 打分模型评分） |
| H3 | 打分与人工判断一致 | speechocean762 / L2-ARCTIC 上的相关性、P/R |
| H4 | 辅助可以逐步撤掉 | 同一用户的分数曲线 + 自动降档记录 |

## 阶段 1：打分 Ground Truth（H3）
- [x] `eval/speechocean762.py`：在 speechocean762（中国人读英语，音素级人工评分）上跑 GOP → 结果见 [EVAL.md](EVAL.md)
- [x] 指标：phone-level PCC 0.413，AUC 0.843，sentence-level PCC 0.592（零样本 baseline）
- [x] 基于数据校准（`eval/calibrate.py`）：PCC 0.376→0.484，被提示比例 25.5%→5.1%
- [x] 产品决定：危险音按"接近母语"标准，加已知中式替换规则（见 EVAL.md）
- [ ] 用真人录音 / L2-ARCTIC 验证替换规则的误报
- [ ] （可选）L2-ARCTIC 普通话说话人：mispronunciation detection 的 precision / recall
- 成功标准：得到 baseline 数字并写进 `docs/EVAL.md`；校准后相关性高于 baseline

## 阶段 2：谐音质量 + 数据驱动映射（H2）
- [ ] 收集"外文名 ↔ 汉字"音译对照（如外国人名译名表）
- [ ] 对齐 phoneme ↔ pinyin，估计 P(pinyin | phoneme)，cost = −log P，替换手写代价
- [ ] 评估：5–10 人"像不像"打分 + 自动指标
- 成功标准：学到的映射在人工评分上不低于手写版

## 阶段 3：自适应淡出（功能 3，H4）
- [ ] 每个音素一个掌握度，用 Bayesian Knowledge Tracing / Beta 后验更新
- [ ] 三档：完整谐音 → 只给难音谐音 → 只有原文 + 音频
- [ ] 前端记录练习历史（localStorage 起步）
- 成功标准：模拟用户 + 真人测试里，谐音会随练习被逐步撤掉

## 阶段 4：用户测试 + 作品集
- [ ] 5–8 人，各练 3–5 天，记录学习曲线
- [ ] 项目网站：demo 视频、评估表、学习曲线、技术取舍
- [ ] 加到个人网站 Projects 区

## 暂不做 / Deferred
- 功能 5 场景速成包、功能 6 实时对话（工程量为主）
- 粤语映射（等评估流程跑通后，用来展示"母语参数化"）
