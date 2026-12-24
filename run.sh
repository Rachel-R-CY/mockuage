#!/bin/bash
# 启动 Mockuage MVP：http://localhost:8000
cd "$(dirname "$0")/backend" && exec ../.venv/bin/uvicorn app:app --host 127.0.0.1 --port "${PORT:-8000}"
