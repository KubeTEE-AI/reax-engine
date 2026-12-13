#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU check that REAX14_PROFILE changes no answer: load one reax14 config once, answer every row twice in the same
process, once with profiling off and once on (alternating which goes first), and compare the mixed answers and every
part's distributions bit for bit (exact float equality). Exit status 1 on any difference.

  python bench/reax14_profile_ab.py --config /engine/reax14-b200.json --model /model --rows rows.jsonl [--limit 200] \
      [--out ab.jsonl]

Rows: one JSON object per line with "state" and "questions" (bench/hfdi_speed.py sample output, or the gateway's
/v1/systemone body). The per-row line records both wall times, so the profiling overhead can be read off too."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    for p in (str(ROOT / "reax14"), str(ROOT), "/engine", "/opt/reax"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from engine import req_profile as RP
    from reax14_engine import Reax14Engine
    import torch

    rows = [json.loads(line) for line in Path(a.rows).read_text().splitlines() if line.strip()]
    rows = rows[: a.limit] if a.limit else rows
    RP.set_enabled(False)
    eng = Reax14Engine(config=a.config, model=a.model)
    out = open(a.out, "w") if a.out else None
    diffs, n = 0, 0
    for i, r in enumerate(rows):
        res = {}
        for on in ((False, True) if i % 2 == 0 else (True, False)):
            RP.set_enabled(on)
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                resp, prov = eng(r["state"], r["questions"])
                res[on] = {"answers": resp["answers"], "parts": prov.get("part_probabilities"),
                           "ms": 1000 * (time.perf_counter() - t), "profiled": "profile" in prov}
            except ValueError as exc:                 # the kit's Unsupported
                res[on] = {"unsupported": str(exc)[:200], "ms": 1000 * (time.perf_counter() - t)}
        RP.set_enabled(False)
        same = {k: v for k, v in res[False].items() if k not in ("ms", "profiled")} == \
               {k: v for k, v in res[True].items() if k not in ("ms", "profiled")}
        n += 1
        diffs += not same
        rec = {"i": i, "identical": same, "ms_off": round(res[False]["ms"], 1), "ms_on": round(res[True]["ms"], 1),
               "profiled_on": res[True].get("profiled"), "profiled_off": res[False].get("profiled")}
        if out:
            out.write(json.dumps(rec) + "\n")
    if out:
        out.close()
    print(json.dumps({"rows": n, "different": diffs, "result": "PASS" if diffs == 0 and n else "FAIL"}))
    return 0 if diffs == 0 and n else 1


if __name__ == "__main__":
    sys.exit(main())
