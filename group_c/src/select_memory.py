#!/usr/bin/env python3
"""
Group C design selection on the validation period: which memory should the online model refit on?

Why: a first version refitted PCA and the Q threshold on the 20,000 most recently completed blocks only.
On clean data its threshold jumped between about 0.4 and 23 from one update to the next and false alarms
rose sharply, because HDFS blocks complete in bursts of similar blocks (for example mass deletions), so a
short window of recent blocks is much less varied than the training data. The memory is therefore chosen
here, on the validation period (the 20% of blocks between training and test, not used by any group),
before any group C test result is produced.

How (no labels, no test data):
  * Same drift generator as the experiments, injected into the validation period instead of the test
    period: no drift, sudden_high and gradual_high (the hardest cases for groups A and B), onset at 25% and
    ramp over 50% of the validation-period lines.
  * Validation blocks stream in completion order exactly as test blocks do in run_drift_c.py, starting
    from group B's model, refitting every 5,000 completed blocks (ungated).
  * Candidates: sliding windows of the most recent 20k, 50k, 100k or 200k blocks, and anchored memories
    (all training blocks plus the most recent 20k, 50k, 100k or 200k blocks); the frozen model as reference.
  * Criterion (label-free): the share of blocks flagged.
      eligible : alarm rate without drift not above the frozen model's (no extra false alarms on clean data)
      choose   : lowest mean alarm rate after drift onset over the two drift scenarios; differences below
                 0.001 count as ties, and ties go to the smaller memory.

Usage (from the project root, after group B; parses the validation and test periods 3 times, about 15-20 minutes):
  python group_c/src/select_memory.py --log data/HDFS.log --counts results/counts.csv

Outputs: group_c/results/selection/memory_selection.csv and .json (the chosen design and every candidate),
plus caches in group_c/results/selection/cache/ (ignored by git).
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_drift_c as C  # noqa: E402  (also puts group A's and group B's code on the path)

SCENARIOS = ("none", "sudden_high", "gradual_high")
CANDIDATES = [("frozen", 0)] + [(m, w) for m in ("sliding", "anchored") for w in (20000, 50000, 100000, 200000)]
TIE = 0.001


def validation_period(log, first_val_block, meta, path):
    """Byte offset where the validation period starts and its number of block lines (for onset and ramp)."""
    if os.path.exists(path):
        return json.load(open(path))
    first, off, n, voff, vbefore = first_val_block.encode(), 0, 0, None, None
    with open(log, "rb") as f:
        for raw in f:
            if b"blk_" in raw:
                if voff is None and first in raw:
                    voff, vbefore = off, n
                n += 1
            off += len(raw)
            if off >= meta["test_offset"]:
                break
    vm = {"test_offset": voff, "test_lines": meta["lines_before_test"] - vbefore}
    json.dump(vm, open(path, "w"))
    return vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--counts", default="results/counts.csv")
    ap.add_argument("--cache-dir", default="group_b/results/drift", help="group B's clean-parse and embedding caches")
    ap.add_argument("--out-dir", default="group_c/results/selection")
    ap.add_argument("--update-every", type=int, default=C.UPDATE_EVERY)
    a = ap.parse_args()
    cache = os.path.join(a.out_dir, "cache")
    os.makedirs(cache, exist_ok=True)
    t_start = time.time()

    ids, _, y_all, _, cut, ts = C.load_counts(a.counts)
    M_all, meta = C.clean_parse(a.log, {b: i for i, b in enumerate(ids)}, ids[ts], a.cache_dir)
    emb = C.Embedder("sbert", C.MODEL, os.path.join(a.cache_dir, "embeddings_sbert.npz"))
    E = emb.matrix(meta["vocab"])
    M_tr = M_all[:cut]
    idf, seen = C.idf_from_training(M_tr)
    w_clean, _ = C.weights_for(meta["vocab"], E, idf, seen, "nearest")
    spe0, q0, info0 = C.fit_pca_q_dense(M_tr @ sparse.diags(w_clean), E)
    df = np.asarray((M_tr > 0).sum(axis=0)).ravel().astype(np.float64)
    vm = validation_period(a.log, ids[cut], meta, os.path.join(cache, "validation_period.json"))
    val_ids, y_val = ids[cut:ts], y_all[cut:ts]
    val_index = {b: i for i, b in enumerate(val_ids)}
    args = types.SimpleNamespace(log=a.log, onset=C.ONSET, ramp=C.RAMP, gradual_seed=0, max_test_lines=0)
    print(f"validation period: {len(val_ids):,} blocks, {vm['test_lines']:,} lines; drift onset at "
          f"{int(C.ONSET * vm['test_lines']):,}", flush=True)

    rows = []
    for name in SCENARIOS:
        mp, zp, lp = (os.path.join(cache, f"val_{name}{s}") for s in ("_M.npz", ".json", "_last_pos.npy"))
        if os.path.exists(mp) and os.path.exists(zp) and os.path.exists(lp):
            M, z, last_val = sparse.load_npz(mp).tocsr(), json.load(open(zp)), np.load(lp)
        else:
            print(f"parsing the validation period with drift '{name}' ...", flush=True)
            vocab = {t: j for j, t in enumerate(meta["vocab"])}
            M, _, last_val, _, stats, onset, _ = C.run_scenario(C.parse_scenario(name), args,
                                                               {**meta, **vm}, val_index, vocab)
            z = {"vocab": list(vocab), "onset": onset, "lines_reworded": stats["lines_reworded"]}
            sparse.save_npz(mp, M)
            np.save(lp, last_val)
            json.dump(z, open(zp, "w"))
        vl, onset = z["vocab"], z["onset"]       # last_val: line (from the validation start) completing each block
        Et = emb.matrix(vl)
        w0, _ = C.weights_for(vl, Et, idf, seen, "nearest")
        model0 = {"spe": spe0, "q": q0, "w": w0, "info": info0, "n": cut,
                  "df": np.concatenate([df, np.zeros(len(vl) - len(df))])}
        order = np.argsort(last_val, kind="stable")
        for memory, W in CANDIDATES:
            lo = 0 if memory == "anchored" else max(0, cut - max(W, 1))
            tail = (C.pad_cols(M_all[lo:cut], len(vl)), y_all[lo:cut])
            ratio, ups, _ = C.stream("frozen" if memory == "frozen" else "ungated", M, Et, vl, last_val, y_val,
                                     model0, tail, a.update_every, max(W, 1),
                                     "anchored" if memory == "anchored" else "sliding")
            flag = ratio > 1.0
            chunks = [float(flag[order[k:k + a.update_every]].mean()) for k in range(0, len(order), a.update_every)]
            qs = [u["q_threshold"] for u in ups if "q_threshold" in u]
            rows.append({"scenario": name, "memory": memory, "fit_window": W,
                         "alarm_rate": float(flag.mean()),
                         "alarm_rate_after_onset": float(flag[last_val >= onset].mean()),
                         "alarm_rate_before_onset": float(flag[last_val < onset].mean()),
                         "max_chunk_alarm_rate": max(chunks), "q_min": min(qs), "q_max": max(qs),
                         "chunk_alarm_rates": " ".join(f"{c:.3f}" for c in chunks)})
            print(f"  {name:13s} {memory:8s} {W:>7,}  alarm rate {rows[-1]['alarm_rate']:.4f}  after onset "
                  f"{rows[-1]['alarm_rate_after_onset']:.4f}  worst chunk {max(chunks):.3f}  "
                  f"Q {min(qs):.2f}-{max(qs):.2f}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out_dir, "memory_selection.csv"), index=False)
    clean = d[d.scenario == "none"].set_index(["memory", "fit_window"])["alarm_rate"]
    drift = d[d.scenario != "none"].groupby(["memory", "fit_window"])["alarm_rate_after_onset"].mean()
    ref = clean[("frozen", 0)]
    table = []
    for (memory, W) in CANDIDATES[1:]:
        table.append({"memory": memory, "fit_window": W, "clean_alarm_rate": float(clean[(memory, W)]),
                      "eligible": bool(clean[(memory, W)] <= ref),
                      "mean_alarm_rate_after_drift_onset": float(drift[(memory, W)])})
    elig = [t for t in table if t["eligible"]]
    best = min(t["mean_alarm_rate_after_drift_onset"] for t in elig)
    chosen = min((t for t in elig if t["mean_alarm_rate_after_drift_onset"] <= best + TIE),
                 key=lambda t: (t["fit_window"], t["memory"]))
    out = {"criterion": "eligible if clean alarm rate <= frozen model's; choose lowest mean alarm rate after "
                        f"drift onset (sudden_high, gradual_high); differences < {TIE} are ties, ties go to the "
                        "smaller memory. No labels and no test data are used.",
           "frozen_clean_alarm_rate": float(ref), "candidates": table,
           "chosen": {"memory": chosen["memory"], "fit_window": chosen["fit_window"]}}
    json.dump(out, open(os.path.join(a.out_dir, "memory_selection.json"), "w"), indent=2)
    print(f"\nfrozen model, clean alarm rate {ref:.4f}")
    for t in table:
        print(f"  {t['memory']:8s} {t['fit_window']:>7,}  clean {t['clean_alarm_rate']:.4f} "
              f"{'eligible' if t['eligible'] else 'NOT eligible'}  after drift {t['mean_alarm_rate_after_drift_onset']:.4f}")
    print(f"chosen: {chosen['memory']} memory, {chosen['fit_window']:,} blocks "
          f"(run_drift_c.py defaults: --memory {C.MEMORY} --fit-window {C.FIT_WINDOW})  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
