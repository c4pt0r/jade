"""Minimal GGUF reader: parses the header / KV metadata / tensor directory; tensor data is exposed zero-copy via mmap.

GGUF file layout:
    magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
    n_kv x (key: string, type: u32, value)
    n_tensors x (name: string, n_dims: u32, dims: u64[n_dims], type: u32, offset: u64)
    padding to general.alignment (default 32)
    tensor data section (each tensor offset is relative to the start of this section)

Note: GGUF dims are in ggml order (ne0 = innermost/contiguous dim), so [in, out] maps to PyTorch (out, in).
"""
import mmap
import struct
from dataclasses import dataclass

import numpy as np

# ggml type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2),
}

_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class Tensor:
    name: str
    type: str
    shape: tuple          # PyTorch order (outermost first)
    data: np.ndarray      # raw bytes (uint8), mmap view

    @property
    def row_bytes(self):
        _, blk, nbytes = next(v for v in GGML_TYPES.values() if v[0] == self.type)
        return self.shape[-1] // blk * nbytes


class GGUF:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        assert self._read(4) == b"GGUF", "not a GGUF file"
        version, n_tensors, n_kv = self._unpack("<I"), self._unpack("<Q"), self._unpack("<Q")
        assert version == 3
        self.kv = {}
        for _ in range(n_kv):
            key = self._str()
            self.kv[key] = self._value(self._unpack("<I"))
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            dims = [self._unpack("<Q") for _ in range(self._unpack("<I"))]
            infos.append((name, dims, self._unpack("<I"), self._unpack("<Q")))
        align = self.kv.get("general.alignment", 32)
        base = (self.pos + align - 1) // align * align
        buf = np.frombuffer(self.mm, dtype=np.uint8)
        self.tensors = {}
        for name, dims, t, off in infos:
            tname, blk, nbytes = GGML_TYPES[t]
            n = int(np.prod(dims))
            size = n // blk * nbytes
            self.tensors[name] = Tensor(name, tname, tuple(reversed(dims)), buf[base + off: base + off + size])

    def _read(self, n):
        b = self.mm[self.pos:self.pos + n]
        self.pos += n
        return b

    def _unpack(self, fmt):
        return struct.unpack(fmt, self._read(struct.calcsize(fmt)))[0]

    def _str(self):
        return self._read(self._unpack("<Q")).decode("utf-8", errors="replace")

    def _value(self, t):
        if t in _SCALARS:
            return self._unpack(_SCALARS[t])
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._unpack("<I"), self._unpack("<Q")
            if et in _SCALARS:  # read numeric arrays in one go to avoid slow loops (e.g. 250k merges)
                fmt = _SCALARS[et]
                arr = np.frombuffer(self._read(n * struct.calcsize(fmt)), dtype=np.dtype(fmt))
                return arr.tolist()
            return [self._value(et) for _ in range(n)]
        raise ValueError(f"unknown gguf kv type {t}")


def open_model(paths):
    """Merge multiple shards into one {name: Tensor} dict; metadata comes from the first shard."""
    files = [GGUF(p) for p in paths]
    tensors = {}
    for g in files:
        tensors.update(g.tensors)
    return files[0].kv, tensors
