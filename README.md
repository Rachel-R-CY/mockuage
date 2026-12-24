# Mockuage

> 用母语的发音去念外语 —— 开口的拐杖，用熟了就撤掉。
> Read any foreign language with your native-language sounds, then fade the crutch away.

MVP：**普通话母语 → English / 日本語**，实现了三个核心功能：

1. **母语谐音转写**：`ありがとう → 阿里嘎多～`，`very good → 威瑞 古德`。**默认直接输入中文**（你想说的话），先用本地翻译模型译成外语，再给出谐音；同时显示回译，让不懂外语的用户也能确认意思没被译错。常用句用人工核对过的翻译
   - **句子级处理**：数字、时间、缩写会转成英文再转写（8:30、2 p.m.、Wi-Fi）；虚词在句中按弱读转写（to → 特，不是 兔），显示成灰色中号字
   - **声调选字**：同一个拼音按英语重音选字（重读用第四/一声），拼音带调号显示；可以切换"汉字谐音 / 只看拼音 / 只看原文"三档提示
2. **危险音标红**：普通话里没有的音（th、v、r、æ、が/か 清浊、っ、ら行…）标红，点开看口型提示，并可用 TTS 播放最小对立词对比（think / sink）
3. **跟读打分**：录音（或上传音频）→ 逐音素打分 → 指出"哪个音念成了什么"，并给出调整建议

技术方案见 [docs/DESIGN.md](docs/DESIGN.md)，路线图见 [docs/ROADMAP.md](docs/ROADMAP.md)。

项目介绍页：https://rachel-r-cy.github.io/mockuage/
**在线试用（英语，打开就能用）：https://rachel-r-cy.github.io/mockuage/app/**

![跟读打分](docs/assets/en_score.png)

## 运行 / Run

需要：Python 3.10+、`ffmpeg`、约 3.9 GB 磁盘空间存放模型（打分 1.2 GB，翻译：英语 2×0.3 GB、日语 1.9 GB）。

```bash
git clone https://github.com/Rachel-R-CY/mockuage.git && cd mockuage
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

下载打分模型（HuggingFace，免费，约 1.2 GB）：

```bash
mkdir -p models/xlsr53-espeak && cd models/xlsr53-espeak && for f in config.json vocab.json preprocessor_config.json tokenizer_config.json special_tokens_map.json pytorch_model.bin; do curl -sSLO https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft/resolve/main/$f; done
```

下载翻译模型（中文输入功能用；不下载也能用常用句和外语输入）：

```bash
# $(echo $3)：macOS 默认的 zsh 不会自动把 "$3" 按空格拆开，这样写 bash / zsh 都能用
get() { mkdir -p models/$2 && for f in $(echo $3); do curl -sSL -o models/$2/$f https://huggingface.co/$1/resolve/main/$f; done; }
get Helsinki-NLP/opus-mt-zh-en opus-mt-zh-en "config.json generation_config.json pytorch_model.bin source.spm target.spm tokenizer_config.json vocab.json"
get Helsinki-NLP/opus-mt-en-zh opus-mt-en-zh "config.json generation_config.json pytorch_model.bin source.spm target.spm tokenizer_config.json vocab.json"
get facebook/m2m100_418M m2m100_418M "config.json generation_config.json pytorch_model.bin sentencepiece.bpe.model special_tokens_map.json tokenizer_config.json vocab.json"
```

可选：更强的中→英翻译（Apple Silicon Mac；约 4 GB 磁盘、运行时约 5 GB 内存）。travel100 上意思错误从 7 句降到 3 句。下载后自动使用，输出不正常时自动退回 opus-mt：

```bash
.venv/bin/pip install mlx-lm
get mlx-community/Qwen2.5-7B-Instruct-4bit qwen2.5-7b-instruct-4bit "added_tokens.json config.json merges.txt model.safetensors model.safetensors.index.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json"
```

启动，然后打开 http://localhost:8000 ：

```bash
./run.sh
```

接口文档在 http://localhost:8000/docs 。

## 部署 / Deploy

- 项目介绍页：GitHub Pages，从 `main` 分支的 `/docs` 目录发布
- 演示视频：`docs/assets/demo.mp4`，嵌在项目介绍页里
- **在线版（英语）**：`docs/app/`，纯前端，跟着 GitHub Pages 一起发布
  - 转写引擎 `docs/app/engine.js` 是 `backend/english.py` + `tones.py` 的 JS 移植；规则表、字表、危险音、常用句由 `tools/build_web.py` 从 Python 导出到 `docs/app/data/`，数据只有一份来源
  - 一致性：`tools/parity_test.py` 在 5000+ 个 CMUdict 词上逐字段比较 Python 和 JS 的输出，**100% 一致**
  - 中文输入：先查常用句，查不到时用 transformers.js 在浏览器里运行同一个 opus-mt-zh-en 模型（int8 量化，第一次用要下载约 113 MB，回译模型再约 113 MB，在后台加载）
  - 和本地版的差别：读音只查 CMUdict（约 12 万词，查不到的词会提示，本地版会用 g2p_en 神经网络猜）；同形异音词总是用第一个读音；不提供日语和跟读打分
  - 改了 `backend/` 或 `frontend/` 之后：`.venv/bin/python tools/build_web.py && .venv/bin/python tools/parity_test.py`
- 在线完整 demo（含打分）：暂未部署。Hugging Face 的 Docker Space 需要付费账单；`Dockerfile` 和 `deploy/push_space.sh <hf-user>/<space-name>` 已备好，开通后可直接用

## 结构 / Layout

```
backend/
  app.py          FastAPI: /api/transliterate（中文输入 → 翻译 → 谐音）, /api/score, /api/phrasebook
  translate.py    本地翻译 + 回译：opus-mt（中↔英）、m2m100_418M（中↔日）；可选 Qwen2.5-7B 4-bit（MLX）做中→英
  sentence.py     句子级处理：数字规范化、虚词弱读、连读（默认关）
  tones.py        声调选字（候选字表 hanzi_candidates.json）+ 拼音调号
  english.py      g2p_en → ARPAbet → 音节重组 + cost-based DP → 拼音 → 汉字
  japanese.py     pykakasi → 假名 → mora 查表 → IPA + 汉字（词中 か/た 不送气 → 嘎/多）
  hanzi_table.py  拼音 → 音译用字（新华社译名用字风格）
  danger.py       危险音目录、IPA 中文提示、常见混淆的调整建议
  scoring.py      wav2vec2 phoneme CTC → Viterbi forced alignment → GOP
frontend/         原生 HTML/JS 单页（Web Speech API 做 TTS，MediaRecorder 录音）
data/phrasebook.json  中文 → 英/日常用句
eval/             评估脚本：speechocean762 打分（阶段 1）、人名音译学习 + 往返可懂度（阶段 2）、翻译（Tatoeba）
docs/DESIGN.md    技术方案；docs/EVAL.md 全部评估结果
```

## 验证结果 / Sanity check

正式评估（speechocean762，校准前后对比）见 [docs/EVAL.md](docs/EVAL.md)。下表是最早的、校准前的 TTS 对照：

用 macOS 自带 TTS 生成"标准发音"（Samantha / Kyoko）和"中文腔"（Tingting 念谐音字）做对照：

| 句子 | 标准发音 | 中文腔（念谐音字） | 抓到的问题 |
|---|---|---|---|
| thank you | 95 | 40 (三克油) | th→s, æ→a |
| very good | 100 | 23 (威瑞古德) | v→w, d→t, ʊ→u |
| Where is the bathroom | 99 | 32 | ð→t, ɪ→i, θ→s |
| ありがとう | 87 | 42 (阿里嘎多) | ら→l, が→か |
| トイレはどこですか | 92 | 38 | ら→l, 词首 t 偏差 |

## 已知局限 / Known limitations

- 打分模型在母语者数据上训练，对长短元音、日语 ɯ / 句尾弱化的 す 判断偏严，已用"可接受变体"缓解，但阈值还需要真人录音校准。
- 日语汉字读音用 pykakasi，多音字可能读错；助词 は→わ 用规则处理，不覆盖所有情况。
- 中文→外语翻译用本地开源模型（不接外部 API，不需要 key）。英语：opus-mt 在旅行句测试集上有 7% 意思错误，装了可选的 7B 模型后降到 3%（在线版只能用 opus-mt）；"约会"这类语境词所有模型都会译错。日语 (m2m100_418M) 偏弱，会译错词（如"花生"→"花"）、语气偏随便，界面上标为实验性。回译能帮用户发现明显错误，但不是可靠的自动质量判断（见 EVAL.md）。
- 谐音字表是手写的，粤语等其他母语需要新增一套映射表。
