#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Diagnose slow huge rows in a reax14 ensemble (hfdi-speed-20261125): load ONCE, then replay rows under runtime variants of
the d3u part's memory settings, logging per-row wall time, per-part time, and torch peak allocated / reserved memory.

  python bench/diag_huge.py --config reax14/reax14f-trio-nv4w.json --model /workspace/model --rows diag.jsonl --out diag.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reax14"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup-rows")
    ap.add_argument("--variants", default="as_is,chunk8k,chunk4k,empty_each")
    a = ap.parse_args()
    import torch
    from reax14_engine import Reax14Engine
    from hfdi_speed import load_rows, row_id
    rows = load_rows([a.rows])
    eng = Reax14Engine(config=a.config, model=a.model, **({"warmup_rows": a.warmup_rows} if a.warmup_rows else {}))
    eng.warmup()
    parts = {p.name: p for p in eng.ensemble.parts}
    d3 = parts.get("d3u")
    d3be = d3.backend if d3 else None
    inner = getattr(d3be, "model", None) or getattr(d3be, "engine", None) or d3be
    def set_chunk(c):
        n = 0
        for obj in (d3be, inner, getattr(inner, "model", None)):
            if obj is not None and hasattr(obj, "mlp_chunk"):
                obj.mlp_chunk = c
                n += 1
        return n
    with open(a.out, "w") as f:
        for v in a.variants.split(","):
            if v == "chunk8k":
                hit = set_chunk(8192)
            elif v == "chunk4k":
                hit = set_chunk(4096)
            else:
                hit = None
            for r in rows:
                if v == "empty_each":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_alloc, base_res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                t = time.perf_counter()
                status, prov = "ok", None
                try:
                    _, prov = eng(r["state"], r["questions"])
                except ValueError as exc:
                    status = "unsupported:" + str(exc)[:100]
                torch.cuda.synchronize()
                ms = 1000.0 * (time.perf_counter() - t)
                rec = {"variant": v, "chunk_set_on": hit, "id": row_id(r), "status": status, "ms": round(ms, 1),
                       "parts_ms": (prov or {}).get("timings_ms"),
                       "tokens": {n: x.get("tokens") for n, x in ((prov or {}).get("parts") or {}).items() if isinstance(x, dict)},
                       "base_alloc_gib": round(base_alloc / 2**30, 2), "base_reserved_gib": round(base_res / 2**30, 2),
                       "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
                print(json.dumps(rec), flush=True)
                f.write(json.dumps(rec) + "\n")
    eng.close()


if __name__ == "__main__":
    main()
