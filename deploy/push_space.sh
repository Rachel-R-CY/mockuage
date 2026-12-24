#!/bin/bash
# 把当前代码推到 Hugging Face Space（需先在 huggingface.co 建好 Docker Space，并配置好 git 凭据 / token）
# 用法: deploy/push_space.sh <hf-username>/<space-name>
set -euo pipefail
SPACE="${1:?usage: deploy/push_space.sh <hf-user>/<space-name>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
git -C "$ROOT" archive HEAD | tar -x -C "$TMP"
cp "$ROOT/deploy/hf-space/README.md" "$TMP/README.md"
rm -rf "$TMP/deploy" "$TMP/docs/assets"
cd "$TMP" && git init -q -b main && git add -A && git commit -q -m "Deploy from GitHub $(git -C "$ROOT" rev-parse --short HEAD)"
git push --force "https://huggingface.co/spaces/$SPACE" main
echo "Pushed to https://huggingface.co/spaces/$SPACE"
