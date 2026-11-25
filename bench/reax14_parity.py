# SPDX-License-Identifier: MIT
"""reax14 GPU parity: each part vs its own registry engine (engine/serve.py over HTTP), the mixed output vs an offline mix,
latency and memory from the kit run.

  inputs  --dev FILE --lat FILE --out DIR        write dev300 (benchmark-proportional, seed 20261122), lat rows, a long
                                                 synthetic coverage probe and the combined kit rows file (run ids prefixed)
  ref     --url URL --rows FILE --out FILE       POST each row to a running registry server /v1/systemone; per-option probabilities
  compare --kit results.jsonl --ref part=FILE... [--ref-extra name=part:FILE...] --out parity.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reax14"))
import reax14_latency as L  # noqa: E402


def rows_of(path):
    p = Path(path)
    with (gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")) as f:
        return [json.loads(x) for x in f if x.strip()]


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tag(rows, prefix):
    out = []
    for r in rows:
        r = json.loads(json.dumps(r))
        r.setdefault("_evaluation", {})
        r["_evaluation"]["run_id"] = prefix + ":" + str(r["_evaluation"].get("run_id") or r.get("id"))
        out.append(r)
    return out


def probe_row():
    """A ~40k-token text request: above karpo's 32,768-token limit, inside d3-ultra's 131,072 (coverage rule on GPU)."""
    para = ("The quarterly maintenance log records routine inspections of pumps, valves and filters across the plant; "
            "each entry lists the inspector, the date, the reading and whether a follow-up visit was scheduled. ")
    state = {"document": para * 900, "task": "maintenance log review"}
    q = {"type": "choice", "instructions": "Does the log describe routine inspections or an emergency shutdown?",
         "criteria": {"routine": "Routine inspections", "emergency": "An emergency shutdown"}}
    return {"id": "probe:long-40k", "state": state, "questions": {"q": q},
            "_evaluation": {"run_id": "probe:long-40k", "track": "probe"}}


def cmd_inputs(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = L.proportional_sample(rows_of(a.dev), 300, seed=20261122)
    lat = rows_of(a.lat)
    write_rows(out / "dev300.jsonl", dev)
    write_rows(out / "lat.jsonl", lat)
    write_rows(out / "probe.jsonl", [probe_row()])
    write_rows(out / "kit-rows.jsonl", tag(lat, "lat") + tag(dev, "dev") + [probe_row()])
    write_rows(out / "warm.jsonl", dev[:20])
    print(json.dumps({"dev300": len(dev), "lat": len(lat), "tracks_dev300": len({r["_evaluation"]["track"] for r in dev})}))


def _probs_of(ans):
    """Per-option probabilities of a served answer (some setups shape noul as {noul: P(true)} without a map)."""
    if "probabilities" in ans:
        return ans["probabilities"]
    if ans.get("type") == "noul" or "noul" in ans:
        return {"false": 1.0 - float(ans["noul"]), "true": float(ans["noul"])}
    raise KeyError("probabilities")


def cmd_ref(a):
    rows = rows_of(a.rows)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            body = json.dumps({"state": r["state"], "questions": r["questions"]}).encode()
            req = urllib.request.Request(a.url.rstrip("/") + "/v1/systemone", data=body, headers={"Content-Type": "application/json"})
            t = time.perf_counter()
            rec = {"id": r["_evaluation"]["run_id"]}
            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    got = json.loads(resp.read())
                rec["probs"] = {q: _probs_of(ans) for q, ans in got["answers"].items()}
            except urllib.error.HTTPError as e:
                rec["error"] = f"HTTP {e.code}: {e.read()[:300]!r}"
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:300]
            rec["ms"] = 1000 * (time.perf_counter() - t)
            f.write(json.dumps(rec) + "\n")
    print("ref done", len(rows), a.out)


def argmax(d):
    return max(sorted(d), key=d.get)


def compare_dists(a: dict, b: dict) -> dict:
    """a, b: {row id: {qid: {key: p}}} on the same rows."""
    n_f = flips = 0
    mx = 0.0
    tot = 0.0
    n_v = 0
    worst = None
    for rid in a:
        if rid not in b:
            continue
        for q, da in a[rid].items():
            db = b[rid][q]
            if set(da) != set(db):
                raise ValueError(f"{rid}/{q}: option keys differ")
            n_f += 1
            flips += argmax(da) != argmax(db)
            for k in da:
                d = abs(da[k] - db[k])
                tot += d
                n_v += 1
                if d > mx:
                    mx, worst = d, (rid, q, k)
    return {"fields": n_f, "choice_flips": flips, "flip_rate": flips / n_f if n_f else None, "max_abs_dp": mx,
            "mean_abs_dp": tot / n_v if n_v else None, "worst": worst}


def mix_offline(parts: dict, weights: dict) -> dict:
    out = {}
    common = set.intersection(*(set(v) for v in parts.values()))
    for rid in common:
        out[rid] = {}
        for q in next(iter(parts.values()))[rid]:
            keys = list(next(iter(parts.values()))[rid][q])
            w = math.fsum(weights.values())
            p = {k: math.fsum(weights[n] * parts[n][rid][q][k] for n in parts) / w for k in keys}
            s = math.fsum(p.values())
            out[rid][q] = {k: v / s for k, v in p.items()}
    return out


def response_dists(resp: dict, payload_q: dict) -> dict:
    out = {}
    for q, ans in resp["answers"].items():
        if ans["type"] == "noul":
            out[q] = {"false": 1 - ans["noul"], "true": ans["noul"]}
        else:
            out[q] = dict(ans["probabilities"])
    return out


def load_ref(path):
    recs = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return {r["id"]: r["probs"] for r in recs if "probs" in r}, [r for r in recs if "error" in r], [r["ms"] for r in recs if "probs" in r]


def cmd_compare(a):
    kit = [json.loads(x) for x in open(a.kit, encoding="utf-8") if x.strip()]
    ok = [r for r in kit if r.get("status") == "ok"]
    by = {r["run_id"]: r for r in kit}
    rep = {"kit_rows": len(kit), "status_counts": {}}
    for r in kit:
        rep["status_counts"][r["status"]] = rep["status_counts"].get(r["status"], 0) + 1
    # reax14 part probabilities and mixed output (dev rows, ids without the "dev:" prefix to match the reference files)
    dev = {r["run_id"][4:]: r for r in ok if r["run_id"].startswith("dev:")}
    parts = {}
    for r in dev.values():
        for name, dist in r["raw_output"]["part_probabilities"].items():
            parts.setdefault(name, {})[r["run_id"][4:]] = dist
    mixed = {rid: response_dists(r["response"], r["payload"]["questions"]) for rid, r in dev.items()}
    weights = next(iter(dev.values()))["raw_output"]["weights_config"]
    rep["weights_config"] = weights
    rep["mixed_vs_offline_mix_of_own_parts"] = compare_dists(mixed, mix_offline(parts, weights))
    refs = {}
    for spec in a.ref:
        name, _, path = spec.partition("=")
        refs[name], errs, ms = load_ref(path)
        rep.setdefault("reference_errors", {})[name] = len(errs)
        rep.setdefault("reference_latency_ms", {})[name] = L.stats(ms) if ms else None
        rep.setdefault("part_vs_own_registry_engine", {})[name] = compare_dists(parts[name], refs[name])
        rep["part_vs_own_registry_engine"][name]["rows"] = len(set(parts[name]) & set(refs[name]))
    if len(refs) == len(parts):
        rep["mixed_vs_offline_mix_of_registry_engines"] = compare_dists(mixed, mix_offline(refs, weights))
    for spec in a.ref_extra or []:
        label, _, rest = spec.partition("=")
        part, _, path = rest.partition(":")
        ref, errs, ms = load_ref(path)
        rep.setdefault("extra_comparisons", {})[label] = {**compare_dists(parts[part], ref), "reference_errors": len(errs),
                                                          "reference_latency_ms": L.stats(ms) if ms else None}
    lat = [r for r in kit if r["run_id"].startswith("lat:")]
    lat_ok = [r["total_wall_ms"] for r in lat if r["status"] == "ok"]
    rep["latency_lat_rows"] = {"n": len(lat), "n_ok": len(lat_ok), "stats": L.stats(lat_ok) if lat_ok else None,
                               "gate": L.gate(L.stats(lat_ok)) if lat_ok else None}
    tim = {}
    for r in lat:
        if r["status"] == "ok":
            for k, v in r["raw_output"].get("timings_ms", {}).items():
                tim.setdefault(k, []).append(v)
    rep["latency_lat_rows"]["internal_timings_mean_ms"] = {k: math.fsum(v) / len(v) for k, v in tim.items()}
    peaks = [r["raw_output"].get("peak_allocated_bytes", 0) for r in ok]
    peaks_r = [r["raw_output"].get("peak_reserved_bytes", 0) for r in ok]
    rep["memory"] = {"peak_allocated_gib_max_over_requests": max(peaks) / 2**30 if peaks else None,
                     "peak_reserved_gib_max_over_requests": max(peaks_r) / 2**30 if peaks_r else None}
    probe = by.get("probe:long-40k")
    if probe:
        rep["coverage_probe"] = {"status": probe["status"], "error": probe.get("error"),
                                 "provenance": {k: probe.get("raw_output", {}).get(k) for k in ("coverage", "weights_used")} if probe.get("raw_output") else None,
                                 "parts": {n: {k: v for k, v in rec.items() if k in ("status", "reason", "tokens")}
                                           for n, rec in probe.get("raw_output", {}).get("parts", {}).items()} if probe.get("raw_output") else None,
                                 "wall_ms": probe.get("total_wall_ms"),
                                 "peak_allocated_gib": probe.get("raw_output", {}).get("peak_allocated_bytes", 0) / 2**30 if probe.get("raw_output") else None}
    cov = {}
    for r in ok:
        c = r["raw_output"].get("coverage")
        cov[c] = cov.get(c, 0) + 1
    rep["coverage_counts"] = cov
    if a.smi:
        mem = [int(x.split(",")[1]) for x in open(a.smi) if x.strip() and x.split(",")[1].strip().isdigit()]
        rep["memory"]["nvidia_smi_max_used_mib"] = max(mem) if mem else None
    if a.environment:
        env = json.load(open(a.environment))
        rep["environment"] = {k: env.get(k) for k in ("loaded_seconds", "gpu", "allocated", "reserved", "peak_load_bytes")}
        rep["environment"]["parts"] = {n: {k: v for k, v in rec.items() if k in ("registry_id", "registry_revision", "weights_revision",
                                                                                  "precision", "options", "load_s", "precision_after_load")}
                                       for n, rec in env.get("model_source", {}).get("parts", {}).items()}
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:6000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    s.add_argument("--dev", required=True)
    s.add_argument("--lat", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("ref")
    s.add_argument("--url", required=True)
    s.add_argument("--rows", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("compare")
    s.add_argument("--kit", required=True)
    s.add_argument("--ref", action="append", default=[], help="part=ref.jsonl (the part's own registry engine, same precision)")
    s.add_argument("--ref-extra", action="append", default=[], help="label=part:ref.jsonl (e.g. the bf16 registry engine)")
    s.add_argument("--smi")
    s.add_argument("--environment")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"inputs": cmd_inputs, "ref": cmd_ref, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
