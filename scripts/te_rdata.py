"""XDR-v2 reader for the four numeric Rieth TE data frames."""
from __future__ import annotations

import struct

import numpy as np


class TEReader:
    def __init__(self, stream, max_run):
        self.stream = stream
        self.max_run = max_run
        self.references = []
        self.meta = []
        self.indices = None
        self.original_n = None

    def read(self, n):
        value = self.stream.read(n)
        if len(value) != n:
            raise ValueError("Truncated R serialization.")
        return value

    def integer(self):
        return struct.unpack(">i", self.read(4))[0]

    def object(self, column=None):
        flags = self.integer()
        kind = flags & 255
        attrs, tagged = bool(flags & 512), bool(flags & 1024)
        if kind == 254:
            return None
        if kind == 255:
            index = flags >> 8 or self.integer()
            if not 1 <= index <= len(self.references):
                raise ValueError("Invalid R symbol reference.")
            return self.references[index - 1]
        if kind == 1:
            value = self.object()
            if not isinstance(value, str):
                raise ValueError("Invalid symbol.")
            self.references.append(value)
            return value
        if kind == 2:
            if attrs:
                raise ValueError("Unexpected pairlist attributes.")
            tag = self.object() if tagged else None
            car, cdr = self.object(), self.object()
            if not isinstance(tag, str) or (cdr is not None and not isinstance(cdr, dict)):
                raise ValueError("Unexpected pairlist layout.")
            if cdr and tag in cdr:
                raise ValueError("Duplicate pairlist key.")
            return {tag: car, **(cdr or {})}
        if tagged:
            raise ValueError("Unexpected tag on non-pairlist.")
        if kind == 9:
            n = self.integer()
            value = None if n == -1 else self.read(n).decode("ascii")
        elif kind in (13, 14):
            n = self.integer()
            if n < 0:
                raise ValueError("Long vectors unsupported.")
            dtype = np.dtype(">i4" if kind == 13 else ">f8")
            raw = np.frombuffer(self.read(n * dtype.itemsize), dtype=dtype)
            if column is None:
                value = raw.astype(np.int64 if kind == 13 else np.float64)
            elif column < 3:
                if self.original_n is None:
                    self.original_n = n
                if n != self.original_n or not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
                    raise ValueError("Expected three same-length integer-valued metadata columns.")
                value = raw.astype(np.int32)
                if not np.equal(value, raw).all():
                    raise ValueError("Metadata integer overflow.")
                self.meta.append(value)
                if column == 2:
                    self.indices = np.flatnonzero((self.meta[1] >= 1) & (self.meta[1] <= self.max_run))
                    self.meta = [a[self.indices].copy() for a in self.meta]
            else:
                if n != self.original_n or kind != 14 or self.indices is None:
                    raise ValueError("Unexpected process column format.")
                value = raw[self.indices].astype(np.float64)
                if column % 10 == 0:
                    print(f"Decoded physical column {column - 2}/52", flush=True)
        elif kind in (16, 19):
            n = self.integer()
            if kind == 19 and n != 55:
                raise ValueError("Expected TE data frame with exactly 55 columns.")
            value = [self.object(column=i if kind == 19 else None) for i in range(n)]
            if kind == 19:
                value[:3] = self.meta
        else:
            raise ValueError(f"Unsupported R type {kind} at byte {self.stream.tell()}")
        attributes = self.object() if attrs else None
        if kind == 19:
            if not attributes or attributes.get("class") != ["data.frame"]:
                raise ValueError("Expected data.frame class.")
            expected = ["faultNumber", "simulationRun", "sample"] + [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]
            if attributes.get("names") != expected:
                raise ValueError(f"Unexpected column names: {attributes.get('names')}")
            return {"columns": expected, "values": value, "original_rows": self.original_n}
        if attributes is not None:
            raise ValueError("Unexpected atomic-vector attributes.")
        return value

    def load(self):
        if self.read(7) != b"RDX2\nX\n":
            raise ValueError("Only XDR v2 RData is accepted.")
        version, writer, minimum = self.integer(), self.integer(), self.integer()
        if version != 2:
            raise ValueError("Unsupported serialization version.")
        root = self.object()
        if self.stream.read(1):
            raise ValueError("Unexpected trailing serialized objects.")
        if len(root) != 1:
            raise ValueError("Expected one data frame.")
        return next(iter(root.values()))
