#!/usr/bin/env python3
"""Fetch a vision tower's weights out of an official checkpoint without downloading all its shards: the shards'
safetensors headers are read with HTTP range requests, then only the vision tensors' byte ranges, and the result is
written as one safetensors file (keys in sorted order, header padded to 8 bytes, as safetensors writes it). Standard
library only.

  --model qwen4    the `model.visual.*` tensors of Qwen/Qwen4-35B-A3B (~0.9 GB of 33 shards, ~70 GB)
  --model glimmer  the `model.vision_tower.*`, `model.vision_adapter.*` and `model.vision_projection.*` tensors of
                   meta-models/Muse-Glimmer-1.5-30B (BF16, ~3.8 GB of 12 shards, ~58 GB)

    python3 tools/fetch_vision.py [--model qwen4|glimmer] [--out FILE] [--rev <commit>] [--src DIR]

--src DIR reads a local copy of the checkpoint (its model.safetensors.index.json and shards) instead of the network;
the file written is the same, byte for byte.

HF_TOKEN (optional) is sent as a bearer token; HF_ENDPOINT overrides https://huggingface.co.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request

# model -> repo, the revision jade's file was cut from, the sha256 of the file this script writes, tensor prefixes,
# the default output under JADE_DATA
MODELS = {
    "qwen4": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8",   # 2026-12-11
              "07622263cb935bd05f45e54f5d212708c59896ee83382f30b1bbbd9947590b7f",
              ("model.visual.",), "vision/visual.safetensors"),
    "glimmer": ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",   # 2026-12-18
                "b30153bd3e51357fd19bc05ed21f826b63fd9d96e479366f20aa616a4f00c683",
                ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."),
                "glimmer/vision/model.safetensors"),
}


def get(url, start=None, end=None, tries=5):
    """The bytes of url (or of its range [start, end], inclusive), with retries."""
    headers = {"User-Agent": "jade-fetch-vision"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                data = r.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError(f"short range read: {len(data)} of {end - start + 1} bytes")
            return data
        except Exception as e:   # noqa: BLE001 - retried, then raised
            if i + 1 == tries:
                raise
            print(f"  retry {i + 1} after: {e}", file=sys.stderr)
            time.sleep(2 * (i + 1))


def get_local(path, start=None, end=None):
    """The bytes of a local file (or of its range [start, end], inclusive)."""
    with open(path, "rb") as f:
        if start is None:
            return f.read()
        f.seek(start)
        data = f.read(end - start + 1)
    if len(data) != end - start + 1:
        raise IOError(f"{path}: short read")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    data = os.environ.get("JADE_DATA") or os.path.expanduser("~/jade-data")
    ap.add_argument("--model", choices=sorted(MODELS), default="qwen4")
    ap.add_argument("--out")
    ap.add_argument("--repo")
    ap.add_argument("--rev")
    ap.add_argument("--src", help="a local copy of the checkpoint to read instead of the network")
    a = ap.parse_args()
    repo, rev, sha256, prefixes, out = MODELS[a.model]
    a.out = a.out or os.path.join(data, out)
    a.repo = a.repo or repo
    a.rev = a.rev or rev
    if a.src:
        base, fetch = os.path.join(os.path.expanduser(a.src), ""), get_local
    else:
        base, fetch = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{a.repo}/resolve/{a.rev}/", get

    index = json.loads(fetch(base + "model.safetensors.index.json"))["weight_map"]
    keys = sorted(k for k in index if k.startswith(prefixes))
    if not keys:
        sys.exit(f"no {', '.join(p + '*' for p in prefixes)} tensors in the checkpoint's index")
    src = {}   # key -> (shard, absolute start, end exclusive, dtype, shape)
    for shard in sorted({index[k] for k in keys}):
        n = struct.unpack("<Q", fetch(base + shard, 0, 7))[0]
        head = json.loads(fetch(base + shard, 8, 8 + n - 1))
        for k in keys:
            if index[k] == shard:
                t = head[k]
                s, e = t["data_offsets"]
                src[k] = (shard, 8 + n + s, 8 + n + e, t["dtype"], t["shape"])
        print(f"{shard}: {sum(1 for k in keys if index[k] == shard)} vision tensors", file=sys.stderr)

    header, off = {}, 0
    for k in keys:
        _, s, e, dtype, shape = src[k]
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + e - s]}
        off += e - s
    hj = json.dumps(header).encode()
    hj += b" " * (-len(hj) % 8)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".part"
    h = hashlib.sha256()
    with open(tmp, "wb") as f:
        for chunk in (struct.pack("<Q", len(hj)), hj):
            f.write(chunk)
            h.update(chunk)
        done = 0
        for k in keys:   # tensors in key order; one range request each
            shard, s, e, _, _ = src[k]
            b = fetch(base + shard, s, e - 1)
            f.write(b)
            h.update(b)
            done += len(b)
            print(f"\r  {done / 1e6:8.1f} / {off / 1e6:.1f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    digest = h.hexdigest()
    os.replace(tmp, a.out)
    if a.repo == repo and a.rev == rev:   # --src: assumed to be that revision; the digest says whether it is
        if digest != sha256:
            os.replace(a.out, a.out + ".bad")
            sys.exit(f"{a.out}: sha256 {digest}, expected {sha256} (kept as {a.out}.bad)")
        print(f"{a.out}: {len(keys)} tensors, sha256 OK", file=sys.stderr)
    else:
        print(f"{a.out}: {len(keys)} tensors, sha256 {digest} (another revision: not checked)", file=sys.stderr)


if __name__ == "__main__":
    main()
