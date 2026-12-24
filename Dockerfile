# Hugging Face Spaces (Docker SDK) / 任意容器平台
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && rm -rf /var/lib/apt/lists/*

# HF Spaces 要求以 uid 1000 运行
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt \
 && python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True); nltk.download('averaged_perceptron_tagger', quiet=True); nltk.download('cmudict', quiet=True)"

# 打分模型 (~1.2 GB)：构建时下载进镜像
RUN mkdir -p models/xlsr53-espeak && cd models/xlsr53-espeak && \
    for f in config.json vocab.json preprocessor_config.json tokenizer_config.json special_tokens_map.json pytorch_model.bin; do \
      curl -sSLfO https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft/resolve/main/$f; done

COPY --chown=user . .
EXPOSE 7860
CMD ["sh", "-c", "cd backend && uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
