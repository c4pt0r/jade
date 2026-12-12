#!/usr/bin/env python3
"""Fetch the Qwen4 vision tower's weights (the `model.visual.*` tensors, ~0.9 GB) out of the official checkpoint
Qwen/Qwen4-35B-A3B without downloading its 33 shards (~70 GB): the shards' safetensors headers are read with HTTP
range requests, then only the vision tensors' byte ranges, and the result is written as one safetensors file (keys in
sorted order, header padded to 8 bytes, as safetensors writes it). Standard library only.

    python3 tools/fetch_vision.py [--out ~/jade-data/vision/visual.safetensors] [--rev <commit>]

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

REPO = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"   # the revision jade's visual.safetensors was cut from (2026-12-11)
SHA256 = "07622263cb935bd05f45e54f5d212708c59896ee83382f30b1bbbd9947590b7f"   # of the file this script writes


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    data = os.environ.get("JADE_DATA") or os.path.expanduser("~/jade-data")
    ap.add_argument("--out", default=os.path.join(data, "vision", "visual.safetensors"))
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--rev", default=REV)
    a = ap.parse_args()
    base = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{a.repo}/resolve/{a.rev}/"

    index = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    keys = sorted(k for k in index if k.startswith("model.visual."))
    if not keys:
        sys.exit("no model.visual.* tensors in the checkpoint's index")
    src = {}   # key -> (shard, absolute start, end exclusive, dtype, shape)
    for shard in sorted({index[k] for k in keys}):
        n = struct.unpack("<Q", get(base + shard, 0, 7))[0]
        head = json.loads(get(base + shard, 8, 8 + n - 1))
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
            b = get(base + shard, s, e - 1)
            f.write(b)
            h.update(b)
            done += len(b)
            print(f"\r  {done / 1e6:8.1f} / {off / 1e6:.1f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    digest = h.hexdigest()
    os.replace(tmp, a.out)
    if a.repo == REPO and a.rev == REV:
        if digest != SHA256:
            sys.exit(f"{a.out}: sha256 {digest}, expected {SHA256}")
        print(f"{a.out}: {len(keys)} tensors, sha256 OK", file=sys.stderr)
    else:
        print(f"{a.out}: {len(keys)} tensors, sha256 {digest} (another revision: not checked)", file=sys.stderr)


if __name__ == "__main__":
    main()
