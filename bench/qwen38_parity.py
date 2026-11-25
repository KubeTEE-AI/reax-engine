#!/usr/bin/env python3
"""Parity harness for the stock Qwen/Qwen3.8-27B template (family `qwen38`, registry id `qwen3.8-27b`), docker-free (one GPU pod).

Three subcommands. Item sets are given as specs: `p300`, `di:1000` (DI-1000 = 1000 evenly spaced states, 5,129 decisions), `di:1000@5`
(every 5th decision of that list = a subset of DI-1000), `file=/path/items.jsonl` (rows {id, state, question}); data from --data-dir /
$REAX_BENCH_DATA (bench/sets.py). Output files are `<out-dir>/<tag>-<mode>-<set>.jsonl`, e.g. ref-b1-native-p300.jsonl.

  ref      REFERENCE arm: transformers `Qwen3_5ForConditionalGeneration` (bf16, SDPA), the d3 prompt contract rendered with the
           stock tokenizer (engine/d3_contract.py), logits of the answer-code tokens at the last position, restricted softmax,
           T=1. `--batch 1` (default) = no padding = the exact reference; `--batch B` = length-sorted, left-padded batches
           (the reference's own batching noise). `--head native` = the model's bf16 lm_head; `--head fp32` = fp32 matmul of the
           final hidden state with the code rows of lm_head (the arithmetic of the REAX readout, isolates the layer stack).
  reax     REAX arm: engine.registry.build("qwen3.8-27b") in this process (one weight load, several sets/modes); `--modes c1` = one
           decision per step (matched with ref --batch 1), `batched` = K consecutive items per step packed up to the token budget
           (the production shape). `--repeat 2` runs every entry twice in the process (second file gets the suffix -r2).
  report   the whole comparison matrix of a pod run (reads <out-dir>, writes REPORT-*.json and summary.txt)
  compare  REF.jsonl CAND.jsonl: top-1 agreement, mean/max |dp|, max |d log p|, bit-identical count; with --set also the argmax
           accuracy against gold and a paired bootstrap CI of the accuracy delta (percent points).

Output rows (JSONL): {"id", "src", "keys", "probs", "n_tokens"} or {"id", "unsupported": reason}; `<out>.meta.json` holds timing,
peak GPU memory, library versions and the arguments. Run on the pod only (needs a GPU and the weights); `compare` is stdlib-only.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench import sets, stats  # noqa: E402
from engine import d3_contract  # noqa: E402

TEMPERATURE = 1.0
CAP = 8192


# ---------------------------------------------------------------------------------------------- shared pieces (stdlib only)
def restricted_softmax(logits, n_options: int, temperature: float = TEMPERATURE) -> list[float]:
    """Softmax over the first n_options code logits (floats), in float64 for the reference."""
    x = [float(v) / temperature for v in logits[:n_options]]
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def pack(lengths: list[int], k: int, budget: int) -> list[list[int]]:
    """Consecutive items -> steps of at most k items and at most `budget` tokens (an item over the budget runs alone)."""
    steps, cur, tok = [], [], 0
    for i, n in enumerate(lengths):
        if cur and (len(cur) >= k or tok + n > budget):
            steps.append(cur)
            cur, tok = [], 0
        cur.append(i)
        tok += n
    if cur:
        steps.append(cur)
    return steps


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_rows(path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(line) for line in open(path) if line.strip())}


def parse_spec(spec: str) -> tuple[str, str, int, int]:
    """'p300' | 'di:1000' | 'di:1000@5' | 'file=/path.jsonl' -> (name, file-or-'', limit, every)."""
    every = 1
    if "@" in spec:
        spec, _, k = spec.partition("@")
        every = int(k)
    if spec.startswith("file="):
        return "file", spec[5:], 0, every
    name, _, lim = spec.partition(":")
    if name not in sets.SETS or name == "s1":
        raise SystemExit(f"unknown set spec {spec!r}: p300 | public231 | di[:N][@K] | file=PATH")
    return name, "", int(lim) if lim else 0, every


def spec_label(spec: str) -> str:
    name, file, limit, every = parse_spec(spec)
    return (Path(file).stem if name == "file" else name + (str(limit) if limit else "")) + (f"e{every}" if every > 1 else "")


def load_items(spec: str, data_dir=None):
    name, file, limit, every = parse_spec(spec)
    items = sets.load("s1", file=file, limit=limit) if name == "file" else sets.load(name, data=data_dir, limit=limit)
    return items[::every]


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for m in ("torch", "transformers", "fla", "safetensors", "triton"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    try:
        out["repo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception:  # noqa: BLE001
        out["repo_head"] = None
    return out


def write_meta(a, t0, extra=None):
    import torch
    m = {"args": {k: v for k, v in vars(a).items() if k != "fn"}, "seconds": round(time.time() - t0, 2), "versions": versions()}
    if torch.cuda.is_available():
        m["gpu"] = torch.cuda.get_device_name(0)
        m["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        m["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    m.update(extra or {})
    Path(a.out_dir, f"{a.tag}.meta.json").write_text(json.dumps(m, indent=1))
    return m


# ---------------------------------------------------------------------------------------------- reference arm (transformers)
def load_hf(model_dir, device="cuda", attn="sdpa"):
    """The transformers reference for the checkpoint's own head class (Qwen 3.8 27B line, engine/stock_qwen.py HEAD_CLASSES):
    Qwen3_5ForConditionalGeneration (stock), Qwen3_5ForCausalLM (e.g. Jeffan-27B, cerno; transformers maps model.language_model.*),
    Qwen3_5Model (headless, e.g. d3-ultra: text under language_model.*, code rows from readout.safetensors). Never trust_remote_code."""
    import torch
    import transformers
    arch = (json.loads(Path(model_dir, "config.json").read_text()).get("architectures") or ["Qwen3_5ForConditionalGeneration"])[0]
    cls = {"Qwen3_5ForCausalLM": transformers.AutoModelForCausalLM, "Qwen3_5Model": getattr(transformers, "Qwen3_5Model", None)}.get(
        arch, getattr(transformers, "Qwen3_5ForConditionalGeneration", None) or transformers.AutoModelForCausalLM)
    kw = {} if device == "cpu" else {"device_map": {"": device}}   # straight to the GPU (needs accelerate, in the pod stack)
    model = cls.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation=attn, trust_remote_code=False, **kw).to(device).eval()
    if arch == "Qwen3_5Model":  # headless: the code rows are the checkpoint's 255-row readout (the engine reads the same rows, fp32)
        from safetensors.torch import load_file
        model.code_rows = load_file(str(Path(model_dir, "readout.safetensors")))["weight"].float().to(device)
        model.code_token_ids = json.loads(Path(model_dir, "decision_config.json").read_text())["token_ids"]
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    return model, tok


def _text_model(model):
    """the text stack (returns last_hidden_state after the final norm) of any of the three head classes"""
    return model.language_model if hasattr(model, "language_model") and not hasattr(model, "lm_head") else model.model


def hf_last_logits(model, ids_batch: list[list[int]], code_ids: list[int], pad_id: int, head: str, device: str):
    """code logits [B, 255] (float32) at the last position of each (left-padded) sequence."""
    import torch
    width = max(len(x) for x in ids_batch)
    ids = torch.tensor([[pad_id] * (width - len(x)) + x for x in ids_batch], device=device)
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids_batch], device=device)
    with torch.inference_mode():
        if getattr(model, "code_rows", None) is not None:  # headless Qwen3_5Model: fp32 hidden x fp32 readout rows (the code tokens)
            if list(model.code_token_ids) != list(code_ids):
                raise ValueError("readout.safetensors rows are not the template's answer-code tokens")
            hidden = _text_model(model)(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1].float()
            return hidden @ model.code_rows[: len(code_ids)].T
        if head == "fp32":  # final hidden state (after the final norm) x code rows of lm_head, both in fp32
            hidden = _text_model(model)(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1].float()
            rows = model.lm_head.weight[torch.tensor(code_ids, device=device)].float()
            return hidden @ rows.T
        out = model(input_ids=ids, attention_mask=mask, logits_to_keep=1)
        return out.logits[:, -1, :][:, torch.tensor(code_ids, device=device)].float()


def ref_rows(model, tok, items, a):
    codes, code_ids = d3_contract.answer_codes(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    rows, todo = [], []
    for it in items:
        try:
            n = d3_contract.normalize_question(it.question)
            ids = tok(d3_contract.render(tok, it.state, n.rendered, codes), add_special_tokens=False)["input_ids"]
        except ValueError as exc:
            rows.append({"id": it.key, "unsupported": str(exc)})
            continue
        if len(ids) > a.max_input_tokens:
            rows.append({"id": it.key, "unsupported": f"maximum context length exceeded: {len(ids)} > {a.max_input_tokens} tokens"})
            continue
        todo.append((it, n, ids))
    order = sorted(range(len(todo)), key=lambda i: len(todo[i][2])) if a.batch > 1 else list(range(len(todo)))
    for s in range(0, len(order), a.batch):
        chunk = [todo[i] for i in order[s:s + a.batch]]
        logits = hf_last_logits(model, [c[2] for c in chunk], code_ids, pad, a.head, a.device).cpu().tolist()
        for (it, n, ids), lg in zip(chunk, logits):
            rows.append({"id": it.key, "src": it.src, "keys": n.keys, "n_tokens": len(ids), "probs": restricted_softmax(lg, len(n.keys))})
    return rows, len(todo)


def run_ref(a):
    t0 = time.time()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    model, tok = load_hf(a.model, a.device, a.attn)
    info = {"load_seconds": round(time.time() - t0, 1), "entries": {}}
    for spec in a.sets.split(","):
        items = load_items(spec, a.data_dir)
        t1 = time.time()
        rows, answered = ref_rows(model, tok, items, a)
        out = Path(a.out_dir, f"{a.tag}-{spec_label(spec)}.jsonl")
        write_rows(out, rows)
        info["entries"][spec] = {"file": out.name, "items": len(items), "answered": answered, "seconds": round(time.time() - t1, 1)}
        print(f"ref {spec}: {answered}/{len(items)} answered in {time.time() - t1:.0f}s -> {out}", flush=True)
    write_meta(a, t0, info)


# ---------------------------------------------------------------------------------------------- REAX arm
def parse_opts(pairs):
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        try:
            out[k.replace("-", "_")] = json.loads(v)
        except json.JSONDecodeError:
            out[k.replace("-", "_")] = v
    return out


def reax_rows(be, items, mode: str, per_step: int, sync=lambda: None):
    """(rows, stats) for one set in one mode; `be` is a Qwen35Backend (or anything with encode/run/options/max_batch_tokens)."""
    rows, encs = [], []
    for it in items:
        try:
            encs.append((it, be.encode(it.state, it.question)))
        except ValueError as exc:
            rows.append({"id": it.key, "unsupported": str(exc)})
    steps = pack([e.n_tokens for _, e in encs], 1 if mode == "c1" else per_step, be.max_batch_tokens)
    sync()
    t1 = time.time()
    for step in steps:
        probs = be.run([encs[i][1] for i in step])
        for i, p in zip(step, probs):
            it, e = encs[i]
            rows.append({"id": it.key, "src": it.src, "keys": be.options(it.question), "n_tokens": e.n_tokens, "probs": p})
    sync()
    run_s = time.time() - t1
    return rows, {"decisions": len(encs), "unsupported": len(items) - len(encs), "steps": len(steps), "run_seconds": round(run_s, 2),
                  "decisions_per_s": round(len(encs) / run_s, 2) if run_s else None, "input_tokens": sum(e.n_tokens for _, e in encs)}


def run_reax(a):
    import torch
    from engine import registry
    t0 = time.time()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    opts = {"linear": a.linear, "max_input_tokens": a.max_input_tokens, "warm_steps": a.warm_steps, **parse_opts(a.opt)}
    if "batched" in a.modes.split(",") and "max_batch_items" not in opts:
        opts["max_batch_items"] = 0  # qwen38 serves one decision per step; the batched arm is a research arm (not parity-verified)
        print("reax: batched mode -> max_batch_items=0 (research arm; the template's scoring path is one decision per step)", flush=True)
    be = registry.build("qwen3.8-27b", a.model, **opts)
    info = {"load_seconds": round(time.time() - t0, 1), "opts": opts, "entries": {}}
    for spec in a.sets.split(","):
        items = load_items(spec, a.data_dir)
        for mode in a.modes.split(","):
            for rep in range(1, a.repeat + 1):
                rows, st = reax_rows(be, items, mode, a.items_per_step, torch.cuda.synchronize)
                out = Path(a.out_dir, f"{a.tag}-{mode}-{spec_label(spec)}{'' if rep == 1 else f'-r{rep}'}.jsonl")
                write_rows(out, rows)
                info["entries"][out.stem] = {"file": out.name, **st}
                print(f"reax {mode} {spec} r{rep}: {st['decisions']} decisions, {st['decisions_per_s']}/s -> {out}", flush=True)
    write_meta(a, t0, info)


# ---------------------------------------------------------------------------------------------- compare (stdlib only)
def compare(ref: dict[str, dict], cand: dict[str, dict], items=None) -> dict:
    ids = [i for i in ref if i in cand and "probs" in ref[i] and "probs" in cand[i]]
    pairs, identical, flips = [], 0, []
    for i in ids:
        ra, ca = ref[i], cand[i]
        keys = ra["keys"]
        assert keys == ca["keys"], f"option keys differ for {i}: {keys} vs {ca['keys']}"
        pa, pb = dict(zip(keys, ra["probs"])), dict(zip(keys, ca["probs"]))
        pr = stats.compare_pair(pa, pb)
        pairs.append(pr)
        identical += ra["probs"] == ca["probs"]
        if not pr["agree"]:
            flips.append(i)
    out = {"n": len(ids), "ref_only": len(set(ref) - set(cand)), "cand_only": len(set(cand) - set(ref)),
           "unsupported_ref": sum("unsupported" in r for r in ref.values()), "unsupported_cand": sum("unsupported" in r for r in cand.values()),
           "bit_identical": identical, "argmax_flips": flips[:20], **stats.summarize(pairs)}
    if "n_tokens" in next(iter(ref.values()), {}):
        out["token_count_mismatch"] = sum(ref[i].get("n_tokens") != cand[i].get("n_tokens") for i in ids)
    if items:
        gold = {it.key: it for it in items if it.gold is not None}
        gi = [i for i in ids if i in gold]
        if gi:
            def acc(rows):
                return [stats.gold_scores(dict(zip(rows[i]["keys"], rows[i]["probs"])), gold[i].gold)[0] for i in gi]
            x, y = acc(ref), acc(cand)
            out["gold"] = {"n": len(gi), "ref_acc": sum(x) / len(x), "cand_acc": sum(y) / len(y),
                           "delta": stats.paired_bootstrap(x, y, [gold[i].req for i in gi])}
    return out


def report_pairs(di: int = 1000, sub: int = 5, second: str = "") -> list[tuple[str, str, str, str]]:
    """(report name, reference file, candidate file, set spec) of the phase-B matrix (bench/qwen38_pod_parity.sh writes these files).
    `second` = a set spec that replaces DI-1000 and its every-Kth subset (e.g. "public231" when only public sets are on the pod)."""
    full, part = f"di{di}", f"di{di}e{sub}"
    full_spec, part_spec = f"di:{di}", f"di:{di}@{sub}"
    if second:
        full = part = spec_label(second)
        full_spec = part_spec = second
    out = []
    for lab, spec in (("p300", "p300"), (full, full_spec)):
        out += [(f"fp8-c1-vs-ref-b1-{lab}", f"ref-b1-native-{lab}", f"reax-fp8-a-c1-{lab}", spec),               # matched batching: the parity number
                (f"fp8-batched-vs-ref-b1-{lab}", f"ref-b1-native-{lab}", f"reax-fp8-a-batched-{lab}", spec)]     # production shape
    out.append(("golden-fp8-run1-vs-run2-p300", "reax-fp8-a-c1-p300", "reax-fp8-b-c1-p300", "p300"))            # fresh restart, same items
    out.append((f"golden-fp8-run1-vs-run2-{part}", f"reax-fp8-a-c1-{full}", f"reax-fp8-b-c1-{part}", part_spec))
    for lab, spec, refname in (("p300", "p300", "p300"), (part, part_spec, full)):
        r = f"ref-b1-native-{refname}"
        out += [(f"bf16-c1-vs-ref-b1-{lab}", r, f"reax-bf16-c1-{lab}", spec), (f"bf16-batched-vs-ref-b1-{lab}", r, f"reax-bf16-batched-{lab}", spec),
                (f"ref-fp32head-vs-ref-b1-{lab}", r, f"ref-b1-fp32-{lab}", spec),                                  # the reference's own bf16 head rounding
                (f"ref-b8-vs-ref-b1-{lab}", r, f"ref-b8-native-{lab}", spec),                                      # the reference's own batching noise
                (f"fp8-c1-vs-fp32head-{lab}", f"ref-b1-fp32-{lab}", f"reax-fp8-a-c1-{refname}", spec)]             # isolates the layer stack
    return out


def summary_line(name: str, r: dict) -> str:
    g = r.get("gold")
    acc = f" acc_delta={g['delta']['delta_pp']:+.2f}pp [{g['delta']['ci95'][0]:+.2f},{g['delta']['ci95'][1]:+.2f}]" if g else ""
    return (f"{name:<40} n={r['n']:<5} agree={r.get('top_choice_agreement', 0):.4f} identical={r['bit_identical']:<5} "
            f"mean|dp|={r.get('mean_abs_dp', 0):.5f} max|dp|={r.get('max_abs_dp', 0):.4f} tokmismatch={r.get('token_count_mismatch')}{acc}")


def run_report(a):
    out_dir, lines = Path(a.out_dir), []
    for name, ref, cand, spec in report_pairs(a.di, a.sub, a.second):
        rf, cf = out_dir / f"{ref}.jsonl", out_dir / f"{cand}.jsonl"
        if not (rf.is_file() and cf.is_file()):
            lines.append(f"{name:<40} skipped (missing {rf.name if not rf.is_file() else cf.name})")
            continue
        res = compare(read_rows(rf), read_rows(cf), load_items(spec, a.data_dir))
        (out_dir / f"REPORT-{name}.json").write_text(json.dumps(res, indent=1))
        lines.append(summary_line(name, res))
    for m in sorted(out_dir.glob("*.meta.json")):
        d = json.loads(m.read_text())
        lines.append(f"{m.name}: load {d.get('load_seconds')}s, peak alloc {d.get('peak_alloc_gib')} GiB, reserved {d.get('peak_reserved_gib')} GiB; "
                     + ", ".join(f"{k}: {v.get('decisions_per_s') or v.get('seconds')}" for k, v in d.get("entries", {}).items()))
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n")
    print(text)
    return 0


def run_compare(a):
    items = load_items(a.set, a.data_dir) if a.set else None
    res = compare(read_rows(a.ref), read_rows(a.cand), items)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, arm=True):
        if arm:
            p.add_argument("--model", required=True, help="directory of the pinned Qwen3.8-27B snapshot")
            p.add_argument("--sets", default="p300", help="comma list of set specs, e.g. p300,di:1000 (default p300)")
            p.add_argument("--out-dir", required=True)
            p.add_argument("--tag", required=True, help="file-name prefix of this run, e.g. ref-b1-native")
            p.add_argument("--max-input-tokens", type=int, default=CAP)
        p.add_argument("--data-dir", default=None, help="directory with the public evaluation files (or $REAX_BENCH_DATA)")

    r = sub.add_parser("ref", help="transformers reference arm")
    common(r)
    r.add_argument("--batch", type=int, default=1, help="1 = no padding (exact reference); B > 1 = length-sorted left-padded batches")
    r.add_argument("--head", choices=("native", "fp32"), default="native")
    r.add_argument("--attn", default="sdpa")
    r.add_argument("--device", default="cuda")
    r.set_defaults(fn=run_ref)

    e = sub.add_parser("reax", help="REAX engine arm (in process)")
    common(e)
    e.add_argument("--modes", default="c1", help="comma list of c1 | batched")
    e.add_argument("--items-per-step", type=int, default=8, help="batched mode: consecutive items per step (also limited by the token budget)")
    e.add_argument("--repeat", type=int, default=1, help="run every set/mode this many times in the process (files -r2, ...)")
    e.add_argument("--linear", choices=("fp8", "bf16"), default="fp8")
    e.add_argument("--warm-steps", type=int, default=0)
    e.add_argument("--opt", action="append", help="more backend options, key=value (JSON values), e.g. --opt compile=0")
    e.set_defaults(fn=run_reax)

    c = sub.add_parser("compare", help="agreement of two result files")
    common(c, arm=False)
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--set", default=None, help="set spec of the items (loads their gold labels: accuracy delta with CI)")
    c.add_argument("--out", default=None)
    c.set_defaults(fn=run_compare)
    rp = sub.add_parser("report", help="the whole comparison matrix of a pod run (reads <out-dir>, writes REPORT-*.json and summary.txt)")
    rp.add_argument("--out-dir", required=True)
    rp.add_argument("--data-dir", default=None)
    rp.add_argument("--di", type=int, default=1000)
    rp.add_argument("--sub", type=int, default=5, help="the every-Kth DI subset of the extra arms")
    rp.add_argument("--second", default="", help="set spec that replaces DI-1000 in the matrix, e.g. public231 (public sets only)")
    rp.set_defaults(fn=run_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
