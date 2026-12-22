#!/usr/bin/env bash
# SaladCloud entrypoint：先起 relay（health 返回 503 not_ready，探针不放行），
# 并行下载 Klein 三件套，下载完拉起 ComfyUI，health 自动转 200。
# 日志全部打 stdout，Salad 日志浏览器可见。下载失败明确报错退出，不空转烧钱。
set -u

COMFY_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"
MODELS="$COMFY_DIR/models"

log() { echo "[entrypoint $(date +%H:%M:%S)] $*"; }

# ---- 鉴权 token：不设则随机生成并打印（只在 Salad 日志里，部署后从日志抄）----
if [ -z "${RELAY_TOKEN:-}" ]; then
  RELAY_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  export RELAY_TOKEN
  log "RELAY_TOKEN not set, generated: $RELAY_TOKEN"
fi
export RELAY_TTL_SECONDS="${RELAY_TTL_SECONDS:-7200}"

# ---- 先起 relay，health 503 期间 readiness probe 不放行流量 ----
log "starting relay on [::]:${RELAY_PORT:-6008} (health=503 until models+ComfyUI ready)"
python3 /opt/relay/relay.py &
RELAY_PID=$!

# ---- Klein 三件套（URL 与大小 2026-12-22 HF API 核实，同 bootstrap 生图档）----
# 主模型 gated：HF_TOKEN 账号须先在 HF 接受 FLUX Non-Commercial 许可。
if [ -z "${HF_TOKEN:-}" ]; then
  log "ERROR: HF_TOKEN not set. Klein 9B main model is gated; set HF_TOKEN env (account must accept licence at https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8). Exiting."
  kill "$RELAY_PID" 2>/dev/null
  exit 1
fi

# download <url> <dest> <expected_bytes> <auth:yes|no>
download() {
  local url="$1" dest="$2" want="$3" auth="$4"
  if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$want" ]; then
    log "skip (already complete): $dest"
    return 0
  fi
  log "downloading $dest ($want bytes)"
  local args=(-L --fail --retry 5 --retry-delay 10 -C - -o "$dest.part")
  if [ "$auth" = "yes" ]; then
    args+=(-H "Authorization: Bearer $HF_TOKEN")
  fi
  if ! curl "${args[@]}" "$url"; then
    log "ERROR: download failed: $url (gated licence not accepted? HF_TOKEN wrong?)"
    return 1
  fi
  local got
  got="$(stat -c%s "$dest.part")"
  if [ "$got" != "$want" ]; then
    log "ERROR: size mismatch $dest: got $got want $want"
    return 1
  fi
  mv "$dest.part" "$dest"
  log "done: $dest"
}

mkdir -p "$MODELS/diffusion_models/flux" "$MODELS/text_encoders" "$MODELS/vae"

download "https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8/resolve/main/flux-2-klein-9b-fp8.safetensors" \
  "$MODELS/diffusion_models/flux/flux-2-klein-9b-fp8.safetensors" 9433061528 yes &
P1=$!
download "https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/resolve/main/split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors" \
  "$MODELS/text_encoders/qwen_3_8b_fp8mixed.safetensors" 8664848742 no &
P2=$!
download "https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/resolve/main/split_files/vae/flux2-vae.safetensors" \
  "$MODELS/vae/flux2-vae.safetensors" 336211292 no &
P3=$!

FAIL=0
for p in $P1 $P2 $P3; do
  wait "$p" || FAIL=1
done
if [ "$FAIL" != "0" ]; then
  log "ERROR: model download failed, exiting instead of idling (GPU billing)."
  kill "$RELAY_PID" 2>/dev/null
  exit 1
fi
log "all Klein model files ready"

# ---- 拉起 ComfyUI（只对内 127.0.0.1:6006）----
log "starting ComfyUI on 127.0.0.1:6006"
cd "$COMFY_DIR" || exit 1
python3 main.py --listen 127.0.0.1 --port 6006 &
COMFY_PID=$!

# 任一进程退出则容器退出（Salad 会按策略重启/报错，不留半死状态）
wait -n "$RELAY_PID" "$COMFY_PID"
CODE=$?
log "a process exited (code $CODE), shutting down container"
kill "$RELAY_PID" "$COMFY_PID" 2>/dev/null
exit "$CODE"
