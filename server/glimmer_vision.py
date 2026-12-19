"""Image input for Muse Glimmer 1.5: the vision encoder in PyTorch beside the engine (docs/GLIMMER.md section 16).

The checkpoint's perception encoder (a 50-layer ViT-G/14, width 1536, windowed and full attention, 2-D RoPE) with its
adapter (two GELU linears), projection to the text width (6656) and weightless RMSNorm turns an image into one row
per 2 x 2 merged patch (28 x 28 pixels, at most 4096 rows). The modules are transformers' own (`MuseGlimmerVisionModel`,
`MuseGlimmerVisionAdapter`), loaded with the BF16 checkpoint's weights (`$JADE_DATA/glimmer/vision`, written by
`tools/fetch_vision.py --model glimmer`, or the whole checkpoint's directory) onto `JADE_VISION_DEVICE` (the second GPU when the
server sees two). transformers >= 5.27 must be importable: from the server's Python or from `JADE_GLIMMER_TRANSFORMERS`
(a directory holding transformers, regex and huggingface_hub with their dist-info, put first on sys.path).

Preprocessing follows `MuseGlimmerImageProcessor`: RGB, the aspect-preserving resize to whole 28-pixel cells under the
4096-row cap (LANCZOS, here Pillow's), x / 255 normalized with mean = std = 0.5, 14-pixel patches laid out (temporal 2,
channel, y, x). The rows go to the engine as a file (serve protocol, `img=`):

    "MGIMG1\\0\\0"  u32 n_images  u32 6656
    n_images x u32 rows                    the image's run of <|patch|> ids has that many
    sum(rows) x 6656 bf16                  image after image
"""
from __future__ import annotations

import collections
import hashlib
import io
import math
import os
import struct
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIDTH = 6656
PATCH, MERGE, MAX_TOKENS = 14, 2, 4096


def _transformers():
    p = os.environ.get("JADE_GLIMMER_TRANSFORMERS")
    if p and p not in sys.path:
        sys.path.insert(0, p)
    from transformers.models.muse_glimmer import configuration_muse_glimmer as C, modeling_muse_glimmer as M
    return C, M


def smart_resize(height: int, width: int, cell: int = PATCH * MERGE, max_tokens: int = MAX_TOKENS) -> tuple[int, int]:
    """transformers' muse_glimmer smart_resize: the cell grid closest to the aspect ratio under the token cap"""
    ih, iw = height / cell, width / cell
    ratio = iw / ih if ih > 0 else 1.0
    if ih * iw > max_tokens:
        ih = (max_tokens / ratio) ** 0.5
        iw = ih * ratio
    cand = {(h, w) for h in (math.floor(ih), math.ceil(ih)) for w in (math.floor(iw), math.ceil(iw))}
    cand = [(h, w) for h, w in cand if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not cand:
        cand = [(max(1, round(ih)), max(1, round(iw)))]
    h, w = min(cand, key=lambda g: abs(g[0] / g[1] - height / width))
    return h * cell, w * cell


def preprocess(data: bytes):
    """(pixel_values [grid_h * grid_w][2 * 3 * 14 * 14] float32, (1, grid_h, grid_w)) of an encoded image"""
    from PIL import Image, ImageOps
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    th, tw = smart_resize(im.height, im.width)
    if (th, tw) != (im.height, im.width):
        im = im.resize((tw, th), Image.LANCZOS)
    x = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5          # [H][W][3]
    gh, gw = th // PATCH, tw // PATCH
    x = x.transpose(2, 0, 1).reshape(3, gh, PATCH, gw, PATCH).transpose(1, 3, 0, 2, 4)   # [gh][gw][3][14][14]
    x = np.broadcast_to(x[:, :, None], (gh, gw, 2, 3, PATCH, PATCH)).reshape(gh * gw, 2 * 3 * PATCH * PATCH)
    return np.ascontiguousarray(x), (1, gh, gw)


@dataclass
class Picture:
    data: bytes
    digest: str


class GlimmerVision:
    def __init__(self, weights: str, device: str | None = None):
        import torch
        from safetensors import safe_open
        C, M = _transformers()
        self.torch = torch
        if device is None:
            device = os.environ.get("JADE_VISION_DEVICE") or ("cuda:1" if torch.cuda.device_count() > 1 else "cpu")
        self.device = torch.device(device)
        cfg = C.MuseGlimmerConfig.from_pretrained(weights)
        cfg.vision_config._attn_implementation = "sdpa"
        # JADE_VISION_DTYPE: fp32 (default), tf32 (fp32 with TF32 matmuls) or bf16 (some rows drift: cosine 0.35 against fp32)
        mode = os.environ.get("JADE_VISION_DTYPE", "fp32")
        dt = torch.bfloat16 if mode == "bf16" else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
        torch.backends.cudnn.allow_tf32 = mode == "tf32"
        self.dt = dt
        with torch.device("meta"):
            tower = M.MuseGlimmerVisionModel(cfg.vision_config)
            adapter = M.MuseGlimmerVisionAdapter(cfg)
            proj = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False)
        inv = tower.rotary_emb.compute_axial_rope_parameters(cfg.vision_config)[0]   # (the buffers the checkpoint lacks)
        tower.rotary_emb.inv_freq = inv.clone()
        tower.rotary_emb.original_inv_freq = inv.clone()
        mods = {"model.vision_tower.": tower, "model.vision_adapter.": adapter, "model.vision_projection.": proj}
        # a checkpoint directory (its index names the shards), or jade's vision directory (config.json and one
        # model.safetensors holding only these tensors: tools/fetch_vision.py --model glimmer)
        ix = Path(weights) / "model.safetensors.index.json"
        index = __import__("json").load(open(ix))["weight_map"] if ix.exists() else None
        for prefix, mod in mods.items():
            state = {}
            files = sorted({f for k, f in index.items() if k.startswith(prefix)}) if index else ["model.safetensors"]
            for fn in files:
                with safe_open(str(Path(weights) / fn), "pt") as f:
                    for k in f.keys():
                        if k.startswith(prefix):
                            state[k[len(prefix):]] = f.get_tensor(k).to(dt)
            mod.load_state_dict(state, strict=True, assign=True)
            mod.to(self.device)
            mod.eval()
        self.tower, self.adapter, self.proj = tower, adapter, proj
        self.eps = cfg.text_config.rms_norm_eps
        self.lock = threading.Lock()
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.cache_bytes = int(float(os.environ.get("JADE_VISION_CACHE_MB", "1024")) * 1e6)

    def picture(self, data: bytes) -> Picture:
        return Picture(data, hashlib.sha256(data).hexdigest())

    def rows(self, pic: Picture) -> np.ndarray:
        """the image's rows, [n][6656] bf16 (as uint16), cached by content"""
        with self.lock:
            if pic.digest in self.cache:
                self.cache.move_to_end(pic.digest)
                return self.cache[pic.digest]
            torch = self.torch
            pv, thw = preprocess(pic.data)
            with torch.no_grad():
                x = torch.from_numpy(pv).to(self.device, self.dt)
                g = torch.tensor([thw], device=self.device)
                h = self.tower(pixel_values=x, grid_thw=g).last_hidden_state
                h = self.proj(self.adapter(h)).float()
                h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)   # perception_emb_norm (no weight)
                r = h.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
            self.cache[pic.digest] = r
            while sum(v.nbytes for v in self.cache.values()) > self.cache_bytes and len(self.cache) > 1:
                self.cache.popitem(last=False)
            return r

    def rows_file(self, pics: list[Picture]) -> str:
        rows = [self.rows(p) for p in pics]
        fd, path = tempfile.mkstemp(prefix="glimg-", suffix=".bin", dir=os.environ.get("JADE_VISION_TMP") or
                                    ("/dev/shm" if os.path.isdir("/dev/shm") else None))
        with os.fdopen(fd, "wb") as f:
            f.write(b"MGIMG1\0\0" + struct.pack("<II", len(rows), WIDTH))
            for r in rows:
                f.write(struct.pack("<I", r.shape[0]))
            for r in rows:
                f.write(r.astype("<u2").tobytes())
        return path


if __name__ == "__main__":   # glimmer_vision.py WEIGHTS IMAGE [OUT.npy]: the rows of one image
    v = GlimmerVision(sys.argv[1])
    r = v.rows(v.picture(open(sys.argv[2], "rb").read()))
    print(r.shape)
    if len(sys.argv) > 3:
        np.save(sys.argv[3], r.view(np.uint16))
