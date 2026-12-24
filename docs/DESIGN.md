# Mockuage — 技术方案 / Technical Design (MVP)

> 一句话：用母语的发音去念外语的"拐杖"，用熟了逐步撤掉。
> MVP 范围：普通话母语 → 英语 / 日语；只做功能 1（谐音转写）、2（危险音标红）、4（跟读打分）。

---

## 0. 总体流程 / Pipeline Overview

```
外语文本 ──► G2P ──► 目标语音素序列 (IPA)
                          │
                          ├──► 音节重组 (Re-syllabification, 按普通话音节结构)
                          │         └──► 拼音音节 ──► 汉字谐音 (功能 1)
                          │
                          ├──► 危险音检测 (Inventory diff + 规则) ──► 标红 + 提示 (功能 2)
                          │
                          └──► 作为"标准答案"用于跟读打分
                                        ▲
用户录音 ──► 16 kHz wav ──► 多语种 phoneme CTC 模型 ──► Forced Alignment + GOP ──► 逐音素打分
                                                    └──► Free decoding 看"实际念成了什么" ──► 中文反馈 (功能 4)
```

TTS（标准音频）在浏览器端用 Web Speech API 播放。

---

## 1. G2P / IPA

| 语言 | 推荐 | 理由 |
|---|---|---|
| 英语 | **`g2p_en`**（CMUdict 查词 + 神经网络处理 OOV），输出 ARPAbet，再映射到 IPA | CMUdict 覆盖 13 万词，准确；OOV（人名、新词）有 seq2seq 兜底；纯 Python，无需系统依赖 |
| 日语 | **`pykakasi`**（汉字→假名）+ 自写 **假名→音素** 规则表 | 日语假名到音素几乎是确定性的（mora 级），规则表比通用 G2P 更可控；pykakasi 纯 Python、轻量 |

备选与取舍：
- `phonemizer` + `espeak-ng`：一套覆盖多语言，但需要 brew 装系统库，英语质量不如 CMUdict，日语汉字读音弱。放到"扩展更多语言"阶段再用。
- 日语更准的读音：`fugashi` + `unidic`（MeCab 形态分析），能处理多音字、连浊；MVP 先用 pykakasi，遇到错读再升级。
- 统一内部表示用 **IPA**，因为后面打分模型（espeak 风格 IPA 词表）也用 IPA，可以直接对齐。

---

## 2. 音素 → 汉字谐音 / Phoneme-to-Hanzi Mapping

核心难点：英语音节结构（如 `str-`、`-nks`）普通话没有，必须先**重组音节**，再选字。

**推荐方案：规则 + 代价最小化（cost-based DP），不是端到端模型。**

步骤：
1. **Re-syllabification（音节重组）**：普通话音节 = (声母) + 韵母，只允许 -n / -ng 结尾。
   - 辅音丛拆开并插入元音（epenthesis）：`str` → s(i) + t(e) + r…，英语 "street" → 斯-特-里-特。
   - 词尾塞音补元音或弱化：`-t` → 特/the 轻读，`-k` → 克。
   - 日语天然是 CV mora，基本一对一：あ→阿、り→里、が→嘎、と→多。
2. **音素 → 拼音音节候选**：手写映射表，每条带代价（cost）。例：`θ` → s(代价 2)/f(代价 3)；`v` → w(代价 2)/f(代价 2)；`r` → l(代价 2)/r(代价 1.5)。
3. **DP 选最优路径**：在所有切分和候选组合里选总代价最小的拼音序列（Viterbi 式）。
4. **拼音 → 汉字**：每个拼音音节配一个"音译常用字"（参考新华社外国人名译名用字习惯：斯、特、克、尔、丽、娜…），优先读音唯一、无歧义、笔画简单的字；避免多音字和不雅字。
5. **母语参数化**：映射表按母语分文件（`zh-cmn.json`），以后加 `zh-yue.json`（粤语用粤拼 + 粤语用字）即可，满足"母语不同转写不同"。

为什么不用 LLM / 端到端：
- 可解释：每个谐音字能追溯到哪个音素，危险音标红、跟读反馈都依赖这个对应关系（alignment）。
- 稳定、离线、零成本。
- LLM 可以作为后期"润色层"（让谐音更顺口），但不作为核心。

---

## 3. 危险音检测 / "Danger Sound" Detection

**推荐：音素库差集（phoneme inventory diff）+ 手写规则，按母语配置。**

- 每个音素在映射表里记录"谐音近似误差"等级：`exact` / `close` / `danger`。
- `danger` = 普通话母语者高频出错、谐音必然不准的音，附带：
  - 中文说明（"这里谐音不准，要这样念"）
  - 口型/舌位提示（MVP 用文字 + emoji/简图；后期换口型动画）
  - 最小对立词对（minimal pair）对比音频，用 TTS 现场合成，如 think / sink。

MVP 首批危险音清单：

| 语言 | 危险音 | 普通话者常见错误 |
|---|---|---|
| 英语 | θ / ð (th) | 念成 s / z / d |
| 英语 | v | 念成 w |
| 英语 | ɹ (r) vs l | 混用；词尾 r 加"儿"化 |
| 英语 | 词尾辅音 / 辅音丛 | 加元音（"特""克"） |
| 英语 | æ vs ɛ, ɪ vs iː, ʊ vs uː | 长短元音不分 |
| 日语 | 浊音 vs 清音（が/か, だ/た） | 普通话靠送气区分，不靠浊音，ga→嘎 实际偏 ka |
| 日语 | 促音 っ | 漏掉停顿 |
| 日语 | 长音 ー | 念短 |
| 日语 | ら行 (ɾ 闪音) | 念成 l 或 r |
| 日语 | ふ (ɸ) / つ (ts) | 念成 hu / ci |

---

## 4. TTS（标准音频）

| 阶段 | 推荐 | 理由 |
|---|---|---|
| **MVP** | **浏览器 Web Speech API (`speechSynthesis`)** | 零成本、零部署、离线可用（macOS 自带英/日语音），可调语速（慢速跟读很重要） |
| 产品化 | Azure Neural TTS / Google Cloud TTS，或离线 **Piper** | 音质与一致性更好，支持 SSML、音素级控制（可单独念一个危险音） |

---

## 5. 跟读打分：ASR + 音素级打分 / ASR + Phoneme-level Scoring

**推荐：多语种 phoneme CTC 模型 + forced alignment + GOP。**

- 模型：`facebook/wav2vec2-xlsr-53-espeak-cv-ft`（HuggingFace，免费）
  - 直接输出 **IPA 音素**（不是单词），英语、日语共用一个模型。
  - 约 1.2 GB，CPU 可跑（几秒音频 < 1–2 s）。
- **Forced Alignment**：自己实现的 CTC Viterbi 对齐（`scoring.ctc_force_align`，不依赖新版 torchaudio 里已弃用的 `forced_align`），把"标准音素序列"对齐到 CTC 帧上，得到每个音素的时间段。
- **GOP (Goodness of Pronunciation)**：每个音素在对齐段内的
  `GOP = mean log P(期望音素) − mean log max P(任意音素)`，越接近 0 越好；映射成 0–100 分。
- **Free decoding**：同时做一次 greedy CTC 解码，看用户"实际念成了什么"（如 θ 被识别为 s），生成具体反馈：
  - "th 念成了 s（像'斯'）。舌尖放在上下齿之间轻轻吹气，像'斯'但舌头伸出来一点。"
- 反馈的"谐音调整"直接复用第 2 节映射表：把识别出的音素和期望音素分别转成汉字，告诉用户"你念得像 X，应该更像 Y"。

备选与取舍：
- **Whisper**：识别"单词"很准，但它会自动纠错（念错也识别成对的词），不适合音素级打分。可作为"整句可懂度"辅助分。
- **Kaldi / Montreal Forced Aligner (MFA)**：经典 GOP 方案，但安装重、按语言单独训练声学模型。
- 商用 API（Azure Pronunciation Assessment、Speechace）：效果好、直接给音素分，但收费、需 key、黑盒。适合产品化阶段对照。

已知局限（会写进 README）：
- 模型是在母语者数据上训的，对口音 GOP 偏严或偏松，需要阈值校准。
- espeak 风格 IPA 与 CMUdict→IPA 有细微差别（如 `oʊ` vs `əʊ`），需要做 token 对齐表。

---

## 6. 前后端架构与技术选型 / Architecture

```
mockuage/
├── backend/            FastAPI (Python)
│   ├── g2p/            english.py, japanese.py   → IPA
│   ├── transliterate/  syllabify + DP + zh-cmn 映射表
│   ├── danger/         危险音规则 + 提示文案
│   ├── scoring/        wav2vec2 CTC + forced align + GOP
│   └── app.py          /api/transliterate, /api/score
├── frontend/           单页 HTML + 原生 JS（无构建步骤）
│   └── index.html      输入 → 谐音卡片（危险音标红）→ 播放 → 录音 → 逐音素打分
├── data/               phrasebook（中文 → 英/日常用句，用于"输入中文"演示）
└── docs/DESIGN.md      本文档
```

| 层 | 选型 | 理由 |
|---|---|---|
| 后端 | **FastAPI + uvicorn** | ML 生态都在 Python；自带类型校验与 `/docs` 接口文档，作品集展示友好 |
| 前端 | **原生 HTML/JS 单页**，由后端静态托管 | MVP 无需 React 构建链，`python run` 一条命令起；之后可迁移到 React/Next.js |
| 录音 | 浏览器 `MediaRecorder` → webm → 后端 `ffmpeg` 转 16 kHz mono wav | 本机已装 ffmpeg |
| TTS | Web Speech API | 见第 4 节 |
| 环境 | `venv --system-site-packages`（复用本机已装 torch 2.11） | 少下载、隔离新依赖 |
| 模型文件 | 放在 `models/`（已 gitignore） | 1.2 GB 不进 git |
| 中文→外语翻译 | 常用句优先（人工核对）；其他句子用本地开源模型翻译（opus-mt 中↔英、m2m100 中↔日）并显示回译供用户核对，不接外部 API、不需要 key。评估见 EVAL.md | 用户不会外语，主要输入必须是中文；本地模型不引入 secrets |

---

## 7. 后续路线 / Roadmap（MVP 之外）

- 功能 3 三档淡出：每个音素记录历史 GOP，连续 N 次达标即隐藏该处谐音（第 2 档），全部达标进入第 3 档。
- 粤语映射表（粤拼 + 粤语用字），验证"母语参数化"设计。
- 口型动画（SVG 舌位图 / 短视频）。
- 场景速成包（离线 JSON + 预合成音频）、实时对话模式（ASR 中文 → MT → 本管线）。

---

## 8. MVP 实测 / What was built and measured (2026-12-16)

- 用 macOS TTS 生成对照音频：标准发音（Samantha / Kyoko）得 87–100 分；用中文语音 Tingting 念谐音字得 23–42 分。
- 模型对中文腔会输出普通话带调 token（如 `a5`、`ou5`），这本身就是"口音"的直接证据；反馈前会去掉声调标记再显示。
- 为了不冤枉母语者，长元音 / 闪音 / ɴ 等允许"可接受变体"（如 `oː` 也接受 `o`）。
- 反馈排序：危险音优先，其次按分数从低到高。
