#!/usr/bin/env bash
# Start jade's OpenAI-compatible server in the foreground (Ctrl-C stops it). Run ./setup.sh once first.
#
#   ./run.sh                    Qwen4-35B-A3B, text only, http://127.0.0.1:8087/v1, model id Qwen4-35B-A3B
#   ./run.sh --model glimmer    Muse Glimmer 1.5 30B instead (model id Muse-Glimmer-1.5-30B; needs
#                               ./setup.sh --model glimmer); also JADE_MODEL=glimmer
#   ./run.sh --vision           also accept images (the vision tower on a second GPU if there is one, else on the one
#                               GPU when it has 48 GB or more (RTX PRO 6000), else the CPU;
#                               needs ./setup.sh --vision, with --model glimmer for Glimmer)
#   ./run.sh --port 9000        another port (or JADE_PORT); --host 0.0.0.0 listens on every interface (no auth!)
#   ./run.sh --dry-run          check the setup and print the engine command, start nothing
#
# Settings come from the environment: JADE_DATA (the weights, default ~/jade-data), the context length
# (QWEN4_MAX_CTX, default 262144; GLIMMER_MAX_CTX, default 131072), and the rest in docs/ENV.md. The engine uses CUDA
# device 0, the RTX 5090. One model is served at a time.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
export JADE_ROOT=$ROOT
export JADE_DATA=${JADE_DATA:-$HOME/jade-data}
export JADE_PORT=${JADE_PORT:-8087}
export JADE_HOST=${JADE_HOST:-127.0.0.1}
VISION=0 DRY=0 MODEL=${JADE_MODEL:-qwen4}
args=()
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=${2:?--model needs qwen4 or glimmer}; shift 2 ;;
        --vision) VISION=1; shift ;;
        --dry-run) DRY=1; shift ;;
        --port) JADE_PORT=${2:?--port needs a number}; shift 2 ;;
        --host) JADE_HOST=${2:?--host needs an address}; shift 2 ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) args+=("$1"); shift ;;
    esac
done

die() { printf 'error: %s\n' "$1" >&2; shift; for l in "$@"; do printf '       %s\n' "$l" >&2; done; exit 1; }
[ -x "$ROOT/jade" ] || die "./jade is not built." "Run ./setup.sh first."
[ -x "$ROOT/.venv/bin/python" ] || die "no .venv." "Run ./setup.sh first."
case $MODEL in
    qwen4)
        [ -s "$JADE_DATA/Qwen4-35B-A3B-${JADE_GGUF:-UD-Q4_K_XL}-00002-of-00002.gguf" ] && [ -s "$JADE_DATA/dflash2/model.safetensors" ] ||
            die "the weights are not in $JADE_DATA." "Run ./setup.sh (or set JADE_DATA to where they are)." ;;
    glimmer)
        G=$JADE_DATA/glimmer
        [ -s "$G/Muse-Glimmer-1.5-30B-NVFP4/model-00004-of-00005.safetensors" ] && [ -s "$G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ] ||
            die "the Muse Glimmer weights are not in $G." "Run ./setup.sh --model glimmer (or set JADE_DATA to where they are)." ;;
    *) die "--model $MODEL: qwen4 or glimmer." ;;
esac
if (exec 3<>"/dev/tcp/127.0.0.1/$JADE_PORT") 2>/dev/null; then
    [ $DRY = 1 ] && echo "note: port $JADE_PORT is in use now" ||
    die "port $JADE_PORT is already in use (is jade.service running? systemctl status jade)." \
        "Stop that, or pick another port: ./run.sh --port 8090"
fi

# The engine always runs on device 0 (CUDA numbers the fastest GPU first: the 5090).
if [ "$MODEL" = glimmer ]; then
    export JADE_FAMILY=glimmer
    export JADE_ENGINE_CMD=${JADE_ENGINE_CMD:-"env CUDA_VISIBLE_DEVICES=0 $(printf '%q' "$ROOT/jade") --model $(printf '%q' "$G/Muse-Glimmer-1.5-30B-NVFP4") --draft $(printf '%q' "$G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf") --serve"}
    ID=Muse-Glimmer-1.5-30B
else
    export JADE_ENGINE_CMD=${JADE_ENGINE_CMD:-"env CUDA_VISIBLE_DEVICES=0 $ROOT/jade --serve"}
    ID=Qwen4-35B-A3B
fi
ID=${JADE_MODEL_ID:-$ID}
if [ $VISION = 1 ]; then
    if [ "$MODEL" = glimmer ]; then
        "$ROOT/.venv/bin/python" -c 'import torch, safetensors, PIL, numpy, transformers.models.muse_glimmer' 2>/dev/null ||
            [ -n "${JADE_GLIMMER_TRANSFORMERS:-}" ] ||
            die "image input for Muse Glimmer needs torch and transformers >= 5.27 in .venv." "Run ./setup.sh --model glimmer --vision"
        export JADE_GLIMMER_VISION_WEIGHTS=${JADE_GLIMMER_VISION_WEIGHTS:-$G/vision}
        [ -s "$JADE_GLIMMER_VISION_WEIGHTS/model.safetensors" ] || [ -s "$JADE_GLIMMER_VISION_WEIGHTS/model.safetensors.index.json" ] ||
            die "no vision weights in $JADE_GLIMMER_VISION_WEIGHTS." "Run ./setup.sh --model glimmer --vision"
    else
        "$ROOT/.venv/bin/python" -c 'import torch, safetensors, PIL, numpy' 2>/dev/null ||
            die "image input needs torch and friends in .venv." "Run ./setup.sh --vision"
        [ -s "$JADE_DATA/vision/visual.safetensors" ] || die "no vision weights in $JADE_DATA/vision." "Run ./setup.sh --vision"
    fi
    # The server sees every GPU: with two or more, the tower takes the last one; with one of 48 GB or more it shares
    # that GPU with the engine (Qwen4); else it runs on the CPU.
    export JADE_VISION=1
else
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi

echo "jade: http://$JADE_HOST:$JADE_PORT/v1 (model $ID, data $JADE_DATA$([ $VISION = 1 ] && echo ', image input on'))"
echo "      loading takes up to a minute (a few minutes the first time); GET /health answers 200 when ready"
if [ $DRY = 1 ]; then
    echo "dry run: would start server/run.sh with JADE_FAMILY=${JADE_FAMILY:-qwen4}"
    echo "         JADE_ENGINE_CMD=$JADE_ENGINE_CMD"
    [ $VISION = 1 ] && [ "$MODEL" = glimmer ] && echo "         JADE_GLIMMER_VISION_WEIGHTS=$JADE_GLIMMER_VISION_WEIGHTS"
    exit 0
fi
exec "$ROOT/server/run.sh" ${args[@]+"${args[@]}"}
