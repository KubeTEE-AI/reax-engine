# SPDX-License-Identifier: MIT
"""Latency gate for reax14: per-request wall time over a fixed, benchmark-proportional sample, one request at a time.

Rule (Decision Index README): median, mean and p80 of the per-request wall time all <= 1,000 ms. Our budget: mean <= 800 ms.
p80 = linear-interpolated 80th percentile (numpy's default); the nearest-rank value is reported too. Startup, loading and
warm-up are excluded; each request is measured once, sequentially, in the given order.

    python reax14_latency.py --config reax14.json --model /model --rows lat750.jsonl --out latency.json [--warmup-rows ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

HF_LIMIT_MS = 1000.0
BUDGET_MEAN_MS = 800.0


def percentile(values, q):
    """Linear interpolation between closest ranks (numpy.percentile default)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("no values")
    pos = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def nearest_rank(values, q):
    xs = sorted(values)
    return xs[max(0, math.ceil(q / 100.0 * len(xs)) - 1)]


def stats(ms: list) -> dict:
    n = len(ms)
    return {"n": n, "median_ms": percentile(ms, 50), "mean_ms": math.fsum(ms) / n, "p80_ms": percentile(ms, 80),
            "p80_nearest_rank_ms": nearest_rank(ms, 80), "p95_ms": percentile(ms, 95), "max_ms": max(ms), "min_ms": min(ms)}


def gate(s: dict, limit=HF_LIMIT_MS, budget_mean=BUDGET_MEAN_MS) -> dict:
    hf = s["median_ms"] <= limit and s["mean_ms"] <= limit and s["p80_ms"] <= limit
    return {"hf_rule_pass": hf, "budget_mean_pass": s["mean_ms"] <= budget_mean, "pass": hf and s["mean_ms"] <= budget_mean,
            "limit_ms": limit, "budget_mean_ms": budget_mean}


def proportional_sample(rows: list, n: int, seed: int, key=lambda r: r["_evaluation"]["track"]) -> list:
    """Benchmark-proportional fixed sample: per stratum (track) round(n * share) rows (largest remainders fill up),
    drawn with a seeded RNG; returned in a seeded shuffled order."""
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    total = len(rows)
    quota = {k: n * len(v) / total for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - take[k]), k))[: n - sum(take.values())]:
        take[k] += 1
    rng = random.Random(seed)
    out = []
    for k in sorted(by):
        out.extend(rng.sample(by[k], min(take[k], len(by[k]))))
    rng.shuffle(out)
    return out


def measure(call, rows: list, clock=time.perf_counter, synchronize=None) -> list:
    """[(row id, wall ms, status)] for each row, sequential; `call(state, questions)` is the engine."""
    out = []
    for r in rows:
        if synchronize:
            synchronize()
        t = clock()
        status = "ok"
        try:
            call(r["state"], r["questions"])
        except ValueError as exc:      # kit Unsupported is a ValueError: measured and reported, not dropped silently
            status = "unsupported:" + type(exc).__name__
        if synchronize:
            synchronize()
        out.append((r.get("id") or r.get("_evaluation", {}).get("run_id"), 1000.0 * (clock() - t), status))
    return out


def report(results: list, rows_sha256: str = "") -> dict:
    ok = [ms for _, ms, st in results if st == "ok"]
    rep = {"rows_sha256": rows_sha256, "n_rows": len(results), "n_ok": len(ok),
           "n_unsupported": sum(st != "ok" for _, _, st in results)}
    if ok:
        s = stats(ok)
        rep.update(stats=s, gate=gate(s))
    return rep


def load_rows(path) -> list:
    import gzip
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup-rows", default=None)
    a = ap.parse_args(argv)
    from reax14_engine import Reax14Engine
    rows = load_rows(a.rows)
    sha = hashlib.sha256(Path(a.rows).read_bytes()).hexdigest()
    extra = {"warmup_rows": a.warmup_rows} if a.warmup_rows else {}
    eng = Reax14Engine(config=a.config, model=a.model, **extra)
    eng.warmup()
    import torch
    torch.cuda.reset_peak_memory_stats()
    res = measure(eng, rows, synchronize=torch.cuda.synchronize)
    rep = report(res, sha)
    rep["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    rep["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    rep["per_request"] = res
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_request"}, indent=1))
    eng.close()


if __name__ == "__main__":
    main()
