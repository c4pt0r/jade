#!/bin/bash
# Download everything jade needs into its data directory ($JADE_DATA, default ~/jade-data), pinned to the exact
# revisions jade was verified with, and check every large file's sha256.
#
#   tools/download.sh                 # Qwen4-35B-A3B: model GGUF (36 GB), DFlash2 drafter (0.8 GB), vision tower (0.9 GB)
#   tools/download.sh --model glimmer # Muse Glimmer 1.5 30B: NVFP4 checkpoint (15.7 GB), DFlash-2 drafter (1.9 GB),
#                                     # vision encoder (3.8 GB); everything under $JADE_DATA/glimmer/
#   tools/download.sh --no-vision     # without image input's weights
#   tools/download.sh --from DIR      # take files from an existing data directory first (hard links on the same
#                                     # filesystem, else copies; e.g. --from ~/minillm-data), download the rest. For
#                                     # Glimmer DIR may also hold the Hugging Face repos as downloaded (DIR/Muse-Glimmer-
#                                     # 1.5-30B-NVFP4/, DIR/Muse-Glimmer-1.5-30B-GGUF/, DIR/Muse-Glimmer-1.5-30B/)
#   tools/download.sh --check         # only verify what is there
#
# Sources (Hugging Face; HF_TOKEN is sent if set, HF_ENDPOINT overrides https://huggingface.co):
#   Qwen4 (--model qwen4, the default; also $JADE_MODEL):
#   unsloth/Qwen4-35B-A3B-GGUF      UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf, or with
#                                   JADE_GGUF=UD-Q6_K_XL its UD-Q6_K_XL (52 GB; for a GPU with room: RTX PRO 6000)
#   RadixArk/Qwen4-35B-A3B-Dflash2  model.safetensors (+ config.json, LICENSE, README.md)
#   Qwen/Qwen4-35B-A3B              the model.visual.* tensors only, by range requests (tools/fetch_vision.py)
#   Muse Glimmer (--model glimmer):
#   meta-models/Muse-Glimmer-1.5-30B-NVFP4   model-0000{1..4}-of-00005.safetensors (the language model; shard 5 is the
#                                            quantized vision encoder, not used), config.json, tokenizer.json, LICENSE,
#                                            USAGE_POLICY.md
#   meta-models/Muse-Glimmer-1.5-30B-GGUF    dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (the drafter)
#   meta-models/Muse-Glimmer-1.5-30B         config.json and the BF16 vision tensors, by range requests
# Shipped in this tree (data/): the Qwen4 draft vocabulary lists. Optional and not downloadable:
# dflash2/model-ft.safetensors, a drafter fine-tuned locally (QWEN4_DF_WEIGHTS=ft); --from copies it if the source has
# it, else it is reported as absent and the engine's default drafter (orig) is used.
# Resumable: partial downloads continue where they stopped (curl -C -).
set -euo pipefail

HF=${HF_ENDPOINT:-https://huggingface.co}
DATA=${JADE_DATA:-$HOME/jade-data}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
FROM= VISION=1 CHECK=0 MODEL=${JADE_MODEL:-qwen4}
while [ $# -gt 0 ]; do
    case $1 in
        --model) MODEL=$2; shift 2 ;;
        --from) FROM=$2; shift 2 ;;
        --no-vision) VISION=0; shift ;;
        --check) CHECK=1; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

case $MODEL in qwen4|glimmer) ;; *) echo "--model $MODEL: qwen4 or glimmer" >&2; exit 2 ;; esac

# Pinned revisions. unsloth's later commits (2026-12-07 "Official Qwen4 MTP update") rewrote shard 1; jade is verified
# with the shard of 85a5118 (the same as the first release, 93903a4).
GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_REV=85a51187d937d87d799be9a10fa30732ee31432c
DF_REPO=RadixArk/Qwen4-35B-A3B-Dflash2 DF_REV=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8

# path in DATA | sha256 | url ("" = fetched another way or not downloadable; "optional" = local only, never required)
# | the path in a --from directory laid out as the Hugging Face repos (Glimmer), when not the same as in DATA
if [ "$MODEL" = qwen4 ]; then
GQ=${JADE_GGUF:-UD-Q4_K_XL}
case $GQ in
    UD-Q4_K_XL) SHA1=c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8 SHA2=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 ;;
    UD-Q6_K_XL) SHA1=078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d SHA2=537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e ;;
    *) echo "JADE_GGUF=$GQ: jade knows UD-Q4_K_XL and UD-Q6_K_XL" >&2; exit 2 ;;
esac
FILES=(
  "Qwen4-35B-A3B-$GQ-00001-of-00002.gguf|$SHA1|$HF/$GGUF_REPO/resolve/$GGUF_REV/$GQ/Qwen4-35B-A3B-$GQ-00001-of-00002.gguf"
  "Qwen4-35B-A3B-$GQ-00002-of-00002.gguf|$SHA2|$HF/$GGUF_REPO/resolve/$GGUF_REV/$GQ/Qwen4-35B-A3B-$GQ-00002-of-00002.gguf"
  "dflash2/model.safetensors|50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d|$HF/$DF_REPO/resolve/$DF_REV/model.safetensors"
  "dflash2/config.json||$HF/$DF_REPO/resolve/$DF_REV/config.json"
  "dflash2/LICENSE||$HF/$DF_REPO/resolve/$DF_REV/LICENSE"
  "dflash2/README.md||$HF/$DF_REPO/resolve/$DF_REV/README.md"
  "dflash2/model-ft.safetensors|77f6f460ddcbf7d6ac125bc7a1d8ec84bbd44d503e10c576a0b07e45093cc139|optional"
)
VIS=("vision/visual.safetensors|07622263cb935bd05f45e54f5d212708c59896ee83382f30b1bbbd9947590b7f|")
DIRS=("$DATA/dflash2" "$DATA/vision")
else
# Meta's official checkpoints (2026-12-18). The NVFP4 one is what jade serves; the drafter is the INT4 DFlash-2 GGUF
# (it accepts as many drafts on this target as the NVFP4 drafter, docs/GLIMMER.md section 16).
NV_REPO=meta-models/Muse-Glimmer-1.5-30B-NVFP4 NV_REV=10be8b0abc62ea899ac715f7d9ad29517b203604
GG_REPO=meta-models/Muse-Glimmer-1.5-30B-GGUF GG_REV=916bf4e6737f6e99751310a7d4c569f21da516aa
BF_REPO=meta-models/Muse-Glimmer-1.5-30B BF_REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
NV=Muse-Glimmer-1.5-30B-NVFP4 DFG=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
nv() { echo "glimmer/$NV/$1|${2:-}|$HF/$NV_REPO/resolve/$NV_REV/$1|$NV/$1"; }
FILES=(
  "$(nv model-00001-of-00005.safetensors 577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc)"
  "$(nv model-00002-of-00005.safetensors 902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d)"
  "$(nv model-00003-of-00005.safetensors e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd)"
  "$(nv model-00004-of-00005.safetensors 8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b)"
  "$(nv config.json 9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e)"
  "$(nv tokenizer.json c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d)"
  "$(nv LICENSE)"
  "$(nv USAGE_POLICY.md)"
  "glimmer/$DFG|f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2|$HF/$GG_REPO/resolve/$GG_REV/$DFG|Muse-Glimmer-1.5-30B-GGUF/$DFG"
)
VIS=("glimmer/vision/config.json|31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e|$HF/$BF_REPO/resolve/$BF_REV/config.json|Muse-Glimmer-1.5-30B/config.json"
     "glimmer/vision/model.safetensors|b30153bd3e51357fd19bc05ed21f826b63fd9d96e479366f20aa616a4f00c683|")
DIRS=("$DATA/glimmer/$NV" "$DATA/glimmer/vision")
fi

mkdir -p "${DIRS[@]}"
auth=()
[ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
missing=0

ok() {   # file sha256: verified (an empty sha only needs the file)
    [ -s "$1" ] || return 1
    [ -z "$2" ] && return 0
    echo "  checking $(basename "$1") ..." >&2
    [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]
}

src() {   # rel alt: the file for rel in the --from directory, if there is one
    [ -n "$FROM" ] || return 1
    if [ -s "$FROM/$1" ]; then echo "$FROM/$1"
    elif [ -n "$2" ] && [ -s "$FROM/$2" ]; then echo "$FROM/$2"
    else return 1; fi
}

fetch() {   # rel sha url alt
    local rel=$1 sha=$2 url=$3 alt=${4:-} dst="$DATA/$1" from
    if ok "$dst" "$sha"; then echo "ok       $rel"; return; fi
    if [ "$url" = optional ] && [ ! -e "$dst" ] && ! src "$rel" "$alt" >/dev/null; then
        echo "absent   $rel (optional)"; return
    fi
    if [ $CHECK = 1 ]; then
        [ -e "$dst" ] && echo "BAD      $rel (sha256 mismatch)" || echo "MISSING  $rel"
        missing=1; return
    fi
    [ -e "$dst" ] && { echo "BAD      $rel (sha256 mismatch: moved to $dst.bad)"; mv -f "$dst" "$dst.bad"; }
    if from=$(src "$rel" "$alt") && ok "$from" "$sha"; then
        ln -f "$from" "$dst" 2>/dev/null || cp "$from" "$dst"
        echo "linked   $rel (from ${from%/*})"; return
    fi
    if [ -z "$url" ] || [ "$url" = optional ]; then
        if [ "$rel" = vision/visual.safetensors ]; then
            python3 -I "$ROOT/tools/fetch_vision.py" --out "$dst"
            echo "fetched  $rel"; return
        fi
        if [ "$rel" = glimmer/vision/model.safetensors ]; then   # cut from a local BF16 checkpoint if --from has one
            local s=(); [ -n "$FROM" ] && [ -s "$FROM/Muse-Glimmer-1.5-30B/model.safetensors.index.json" ] &&
                s=(--src "$FROM/Muse-Glimmer-1.5-30B")
            python3 -I "$ROOT/tools/fetch_vision.py" --model glimmer --out "$dst" ${s[@]+"${s[@]}"} 2>&1 | tr '\r' '\n' | tail -1
            [ -s "$dst" ] || { echo "FAILED   $rel" >&2; exit 1; }
            echo "fetched  $rel"; return
        fi
        echo "MISSING  $rel (not downloadable: copy it with --from DIR)"; missing=1; return
    fi
    echo "download $rel"
    curl -fL --retry 5 --retry-delay 5 -C - "${auth[@]}" -o "$dst.part" "$url"
    if [ -n "$sha" ] && [ "$(sha256sum "$dst.part" | cut -d' ' -f1)" != "$sha" ]; then
        mv -f "$dst.part" "$dst.bad"
        echo "FAILED   $rel: sha256 mismatch (kept as $dst.bad)" >&2; exit 1
    fi
    mv -f "$dst.part" "$dst"
    echo "ok       $rel"
}

for f in "${FILES[@]}"; do IFS='|' read -r rel sha url alt <<< "$f"; fetch "$rel" "$sha" "$url" "$alt"; done
if [ $VISION = 1 ]; then
    for f in "${VIS[@]}"; do IFS='|' read -r rel sha url alt <<< "$f"; fetch "$rel" "$sha" "$url" "$alt"; done
fi

if [ "$MODEL" = qwen4 ]; then
# the draft vocabulary lists shipped in data/ (the engine reads both from <data>/dflash2/)
for v in qwen4-mtp.txt extra_vocab.txt; do
    if cmp -s "$ROOT/data/dflash2/$v" "$DATA/dflash2/$v"; then echo "ok       dflash2/$v"
    elif [ $CHECK = 1 ]; then echo "MISSING  dflash2/$v"; missing=1
    else cp "$ROOT/data/dflash2/$v" "$DATA/dflash2/$v"; echo "copied   dflash2/$v"; fi
done
fi

echo
echo "data directory: $DATA ($(du -sh "$DATA" | cut -f1))"
[ "$MODEL" = qwen4 ] &&
    echo "the routed experts' Q4_K copies (requant/, ~11 GB) are written by the engine's first load (a few minutes on the CPU)"
[ $missing = 0 ] || { echo "some files are missing (above)"; exit 1; }
