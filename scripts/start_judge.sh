#!/usr/bin/env bash
# Start a disposable CPU-only model. Only loopback is published.
set -euo pipefail
model_dir="$HOME/.cache/harbor-judge"
mkdir -p "$model_dir"
model=qwen2.5-1.5b-instruct-q4_k_m.gguf
digest=6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
if [[ ! -f "$model_dir/$model" ]]; then
  curl --fail --location --silent --show-error --retry 4 --max-time 240 \
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/$model" \
    --output "$model_dir/$model.part"
  mv "$model_dir/$model.part" "$model_dir/$model"
fi
printf '%s  %s\n' "$digest" "$model_dir/$model" | shasum -a 256 -c -
docker run -d --rm --name harbor-judge -p 127.0.0.1:8081:8081 \
  -v "$model_dir:/models:ro" ghcr.io/ggml-org/llama.cpp:server@sha256:1eef6a3a759a0c400eb31cd67ce1a2b881be9fb5f0e1d35368909d2f14fd3316 \
  --host 0.0.0.0 --port 8081 -m "/models/$model" -c 8192 -np 4 -t 4 \
  --alias qwen2.5-1.5b-instruct
for attempt in {1..90}; do
  if curl -fs http://127.0.0.1:8081/health >/dev/null; then
    echo "Judge ready on localhost."
    exit 0
  fi
  sleep 1
done
echo "Model server did not become ready." >&2
exit 2
