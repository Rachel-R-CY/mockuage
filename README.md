# Mockuage

> 用母语的发音去念外语 —— 开口的拐杖，用熟了就撤掉。
> Read any foreign language with your native-language sounds, then fade the crutch away.

MVP：**普通话母语 → English / 日本語**，实现了三个核心功能：

1. **母语谐音转写**：`ありがとう → 阿里嘎多～`，`very good → 威瑞 古德`；也可以从常用句里选中文，自动给出外语原文
2. **危险音标红**：普通话里没有的音（th、v、r、æ、が/か 清浊、っ、ら行…）标红，点开看口型提示，并可用 TTS 播放最小对立词对比（think / sink）
3. **跟读打分**：录音（或上传音频）→ 逐音素打分 → 指出"哪个音念成了什么"，并给出调整建议

技术方案见 [docs/DESIGN.md](docs/DESIGN.md)，路线图见 [docs/ROADMAP.md](docs/ROADMAP.md)。

项目介绍页：https://rachel-r-cy.github.io/mockuage/

![跟读打分](docs/assets/en_score.png)

## 运行 / Run

需要：Python 3.10+、`ffmpeg`、约 1.3 GB 磁盘空间存放打分模型。

```bash
git clone https://github.com/Rachel-R-CY/mockuage.git && cd mockuage
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

下载打分模型（HuggingFace，免费，约 1.2 GB）：

```bash
mkdir -p models/xlsr53-espeak && cd models/xlsr53-espeak && for f in config.json vocab.json preprocessor_config.json tokenizer_config.json special_tokens_map.json pytorch_model.bin; do curl -sSLO https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft/resolve/main/$f; done
```

启动，然后打开 http://localhost:8000 ：

```bash
./run.sh
```

接口文档在 http://localhost:8000/docs 。

## 部署 / Deploy

- 项目介绍页：GitHub Pages，从 `main` 分支的 `/docs` 目录发布
- 演示视频：`docs/assets/demo.mp4`，嵌在项目介绍页里
- 在线完整 demo：暂未部署。Hugging Face 的 Docker Space 需要付费账单；`Dockerfile` 和 `deploy/push_space.sh <hf-user>/<space-name>` 已备好，开通后可直接用

## 结构 / Layout

```
backend/
  app.py          FastAPI: /api/transliterate, /api/score, /api/phrasebook
  english.py      g2p_en → ARPAbet → 音节重组 + cost-based DP → 拼音 → 汉字
  japanese.py     pykakasi → 假名 → mora 查表 → IPA + 汉字（词中 か/た 不送气 → 嘎/多）
  hanzi_table.py  拼音 → 音译用字（新华社译名用字风格）
  danger.py       危险音目录、IPA 中文提示、常见混淆的调整建议
  scoring.py      wav2vec2 phoneme CTC → Viterbi forced alignment → GOP
frontend/         原生 HTML/JS 单页（Web Speech API 做 TTS，MediaRecorder 录音）
data/phrasebook.json  中文 → 英/日常用句
docs/DESIGN.md    技术方案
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
- 中文→外语翻译目前只支持内置常用句（不接外部 API，也就不需要 key）。
- 谐音字表是手写的，粤语等其他母语需要新增一套映射表。
