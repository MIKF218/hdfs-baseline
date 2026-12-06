#!/usr/bin/env python3
"""
Group C follow-up design (triggered updating): choose the trigger level and the message weights on the
validation period, without labels, by a rule fixed before any run.

Why: the main group C design refits after every 5,000 completed blocks. On the test period this let the model
recover from high-magnitude drift, but (1) refitting when nothing has changed widened the Q threshold and cost
detections, and (2) re-estimated message weights caused a false-alarm burst under low and medium drift. In
triggered updating the model refits only when the share of blocks it flagged in the last chunk is above a level
tau. Without drift or under mild drift it should therefore stay group B's model; after a large format change the
share jumps (close to 100%) and refitting starts. Everything else is the main design: anchored memory (all
training blocks + 100,000 recent blocks), updates checked every 5,000 completed blocks, h0 validity check.

How (no labels, no test data):
  * The drift generator of the experiments is injected into the validation period (the 20% of blocks between
    training and test, used by no group's model): no drift, sudden and gradual drift at low, medium and high
    magnitude. The first selection (select_memory.py) only used high drift; low and medium are added here
    because that is where the main design went wrong.
  * Candidates: tau in {0.10, 0.15, 0.20, 0.30, 0.50} x message weights {fixed, cumulative}.
    References (reported, not candidates): frozen model (group B), refit after every chunk with cumulative
    weights (main design) and with fixed weights.
  * Every measure is a share of blocks the model itself flags; labels are never read.
      retention : on clean data, the share of the frozen model's alarms the candidate still raises
                  (guards against losing detections, which a plain alarm count cannot see)
  * Rule (fixed before any run):
      eligible : retention on clean data >= 0.95,
                 alarm share on clean data <= the frozen model's + 0.01, and
                 under each low and medium drift scenario, alarm share after the onset <= the frozen model's
                 clean alarm share after the onset + 0.01 (no false-alarm burst; 0.01 = the tolerance of the
                 recovery measure)
      choose   : among eligible candidates, the lowest mean alarm share after the onset over sudden_high and
                 gradual_high; differences below 0.001 are ties, broken by fewer refits in total, then the
                 larger tau
      if no candidate is eligible, none is chosen and the main design stands.

Usage (from the project root, after select_memory.py, whose validation caches are reused; parses 4 new
validation scenarios and evaluates 13 configurations on 7 scenarios, roughly 30-40 minutes; it resumes where it
stopped if interrupted):
  python group_c/src/select_trigger.py --log data/HDFS.log --counts results/counts.csv

Outputs: group_c/results/selection/trigger_selection.csv and .json (every configuration, the rule, the chosen
design and the command to run it), caches in group_c/results/selection/cache/ (ignored by git).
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
from select_memory import validation_period  # noqa: E402

SCENARIOS = ("none", "sudden_low", "sudden_medium", "sudden_high", "gradual_low", "gradual_medium", "gradual_high")
MILD = ("sudden_low", "sudden_medium", "gradual_low", "gradual_medium")
SEVERE = ("sudden_high", "gradual_high")
TAUS = (0.10, 0.15, 0.20, 0.30, 0.50)
CANDIDATES = [(idf, tau) for idf in ("fixed", "cumulative") for tau in TAUS]
REFERENCES = [("frozen", None), ("cumulative", None), ("fixed", None)]     # None = refit after every chunk
RETENTION, DELTA, TIE = 0.95, 0.01, 0.001


def key(idf, tau):
    if idf == "frozen":
        return "frozen"
    return f"{idf}_" + ("always" if tau is None else f"trig{tau:g}")


def load_validation(name, cache, meta, vm, val_index, args):
    """Validation period with the scenario's drift injected; same cache files as select_memory.py."""
    mp, zp, lp = (os.path.join(cache, f"val_{name}{s}") for s in ("_M.npz", ".json", "_last_pos.npy"))
    if os.path.exists(mp) and os.path.exists(zp) and os.path.exists(lp):
        return sparse.load_npz(mp).tocsr(), json.load(open(zp)), np.load(lp)
    print(f"parsing the validation period with drift '{name}' ...", flush=True)
    vocab = {t: j for j, t in enumerate(meta["vocab"])}
    M, _, last_val, _, stats, onset, _ = C.run_scenario(C.parse_scenario(name), args, {**meta, **vm},
                                                       val_index, vocab)
    z = {"vocab": list(vocab), "onset": onset, "lines_reworded": stats["lines_reworded"]}
    sparse.save_npz(mp, M)
    np.save(lp, last_val)
    json.dump(z, open(zp, "w"))
    return M, z, last_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--counts", default="results/counts.csv")
    ap.add_argument("--cache-dir", default="group_b/results/drift", help="group B's clean-parse and embedding caches")
    ap.add_argument("--out-dir", default="group_c/results/selection")
    a = ap.parse_args()
    cache = os.path.join(a.out_dir, "cache")
    evals = os.path.join(cache, "trigger_eval")
    os.makedirs(evals, exist_ok=True)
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
    val_ids, y_val = ids[cut:ts], y_all[cut:ts]     # y_val is passed on for update reports only, never used here
    val_index = {b: i for i, b in enumerate(val_ids)}
    args = types.SimpleNamespace(log=a.log, onset=C.ONSET, ramp=C.RAMP, gradual_seed=0, max_test_lines=0)
    print(f"validation period: {len(val_ids):,} blocks; memory: {C.MEMORY}, {C.FIT_WINDOW:,} recent blocks; "
          f"checks every {C.UPDATE_EVERY:,} completed blocks", flush=True)

    configs = REFERENCES + CANDIDATES
    frozen_clean = None
    rows = []
    for name in SCENARIOS:
        M = z = last_val = None
        for idf_mode, tau in configs:
            k = key(idf_mode, tau)
            p = os.path.join(evals, f"{name}__{k}.json")
            fp = os.path.join(evals, f"{name}__{k}_flags.npy")
            if os.path.exists(p) and (name != "none" or os.path.exists(fp)):
                r = json.load(open(p))
                flag = np.load(fp) if name == "none" else None
            else:
                if M is None:
                    M, z, last_val = load_validation(name, cache, meta, vm, val_index, args)
                    vl, onset = z["vocab"], z["onset"]
                    Et = emb.matrix(vl)
                    w0, _ = C.weights_for(vl, Et, idf, seen, "nearest")
                    model0 = {"spe": spe0, "q": q0, "w": w0, "info": info0, "n": cut,
                              "df": np.concatenate([df, np.zeros(len(vl) - len(df))])}
                    tail = (C.pad_cols(M_all[:cut], len(vl)), y_all[:cut])       # anchored memory
                ratio, ups, _ = C.stream("frozen" if idf_mode == "frozen" else "ungated", M, Et, vl, last_val,
                                         y_val, model0, tail, C.UPDATE_EVERY, C.FIT_WINDOW, C.MEMORY,
                                         "fixed" if idf_mode == "frozen" else idf_mode, tau)
                flag = ratio > 1.0
                after = last_val >= onset
                r = {"scenario": name, "config": k, "idf": idf_mode, "trigger": tau,
                     "alarm_share": float(flag.mean()), "alarm_share_after_onset": float(flag[after].mean()),
                     "refits": sum(u.get("status") == "refitted" for u in ups)}
                json.dump(r, open(p, "w"))
                if name == "none":
                    np.save(fp, flag)
            if name == "none":
                if k == "frozen":
                    frozen_clean = flag
                r["retention_of_frozen_alarms"] = float((flag & frozen_clean).sum() / max(frozen_clean.sum(), 1))
            rows.append(r)
            print(f"  {name:15s} {k:20s} alarm share {r['alarm_share']:.4f}  after onset "
                  f"{r['alarm_share_after_onset']:.4f}  refits {r['refits']:2d}"
                  + (f"  retention {r['retention_of_frozen_alarms']:.3f}" if name == "none" else ""), flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out_dir, "trigger_selection.csv"), index=False)
    g = d.set_index(["config", "scenario"])
    ref_clean = g.loc[("frozen", "none"), "alarm_share"]
    ref_clean_after = g.loc[("frozen", "none"), "alarm_share_after_onset"]
    table = []
    for idf_mode, tau in configs:
        k = key(idf_mode, tau)
        mild_excess = max(g.loc[(k, s), "alarm_share_after_onset"] - ref_clean_after for s in MILD)
        t = {"config": k, "idf": idf_mode, "trigger": tau, "candidate": tau is not None,
             "retention_clean": float(g.loc[(k, "none"), "retention_of_frozen_alarms"]),
             "alarm_share_clean": float(g.loc[(k, "none"), "alarm_share"]),
             "max_extra_alarm_share_mild_drift": float(mild_excess),
             "mean_alarm_share_after_severe_drift": float(np.mean([g.loc[(k, s), "alarm_share_after_onset"]
                                                                   for s in SEVERE])),
             "refits_total": int(sum(g.loc[(k, s), "refits"] for s in SCENARIOS))}
        t["eligible"] = bool(t["retention_clean"] >= RETENTION and t["alarm_share_clean"] <= ref_clean + DELTA
                             and t["max_extra_alarm_share_mild_drift"] <= DELTA)
        table.append(t)
    elig = [t for t in table if t["candidate"] and t["eligible"]]
    chosen, command = None, None
    if elig:
        best = min(t["mean_alarm_share_after_severe_drift"] for t in elig)
        chosen = min((t for t in elig if t["mean_alarm_share_after_severe_drift"] <= best + TIE),
                     key=lambda t: (t["refits_total"], -t["trigger"]))
        base = (f"python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv "
                f"--idf {chosen['idf']} --trigger {chosen['trigger']:g}")
        command = [base, base + " --scenarios prevalence"]
    out = {"rule": {"eligible": f"retention of the frozen model's alarms on clean data >= {RETENTION}; clean alarm "
                                f"share <= frozen + {DELTA}; under every low/medium drift scenario, alarm share after "
                                f"onset <= frozen clean alarm share after onset + {DELTA}",
                    "choose": f"lowest mean alarm share after onset over {', '.join(SEVERE)}; differences < {TIE} "
                              "are ties, broken by fewer refits, then larger trigger",
                    "labels_used": False, "test_data_used": False},
           "frozen_clean_alarm_share": float(ref_clean), "frozen_clean_alarm_share_after_onset": float(ref_clean_after),
           "configurations": table, "chosen": chosen, "commands": command}
    json.dump(out, open(os.path.join(a.out_dir, "trigger_selection.json"), "w"), indent=2)

    print(f"\nfrozen model on clean validation data: alarm share {ref_clean:.4f} (after onset {ref_clean_after:.4f})")
    print(f"{'configuration':22s} {'retention':>9s} {'clean':>7s} {'mild extra':>10s} {'severe':>7s} {'refits':>6s}")
    for t in table:
        print(f"{t['config']:22s} {t['retention_clean']:9.3f} {t['alarm_share_clean']:7.4f} "
              f"{t['max_extra_alarm_share_mild_drift']:10.4f} {t['mean_alarm_share_after_severe_drift']:7.4f} "
              f"{t['refits_total']:6d}  " + ("" if not t["candidate"] else "eligible" if t["eligible"] else "not eligible"))
    if chosen:
        print(f"\nchosen: {chosen['idf']} weights, trigger {chosen['trigger']:g}. Run:\n  " + "\n  ".join(command))
    else:
        print("\nno candidate meets the rule: the main design stands (report this)")
    print(f"({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
