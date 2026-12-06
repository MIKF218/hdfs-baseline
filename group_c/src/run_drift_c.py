#!/usr/bin/env python3
"""
Controlled format-drift experiments, group C (semantic representation, online unsupervised detector), HDFS.

Group C is group B's model that keeps learning from the stream, without labels. The representation
(masking, frozen Sentence-BERT embeddings, TF-IDF-weighted block vectors), the detector family (PCA keeping
95% of the variance + Q-statistic threshold at alpha = 0.001), the split, the drift injection and the
metrics are group B's and group A's code, imported rather than copied. Only one thing changes: the
detector is re-estimated while the test period streams in.

  * Blocks are scored when they complete (their last line), in completion order, by the model in force at
    that moment. The first model is exactly group B's model (fitted on all training blocks).
  * After every --update-every completed test blocks (default 5,000, the size of the evaluation windows),
    the model is refitted:
      - IDF weights are updated incrementally: document frequencies are counted over the training blocks
        plus every test block used for updating so far, so a new message (for example a reworded one)
        gets its own weight once it has appeared in completed blocks. A message not seen yet gets the
        weight of the most similar seen message, the same rule as group B.
      - PCA and the Q-statistic threshold are refitted on an anchored memory (--memory anchored, default):
        all training blocks plus the --fit-window most recent test blocks used for updating (default
        100,000). The training blocks keep the model's picture of normal behaviour as varied as group B's,
        and the recent blocks let new formats in. This memory was chosen on the validation period, without
        labels and before any group C test run (select_memory.py): a plain sliding window of recent blocks
        (--memory sliding) raised false alarms on clean data, because HDFS blocks complete in bursts of
        similar blocks.
  * An update uses only blocks that completed before it, so no block is scored by a model that has seen
    that block or anything after it. The sentence-embedding model itself stays frozen.
  * Labels are used only to compute metrics and to report the anomalous share of each update window.
    They never affect the scores, the updates or the threshold.

Update modes (--modes; all modes are computed from one parse of each scenario):
  ungated (main design): every completed block is used for updating, just as all training blocks (which
           also contain unlabelled anomalies) were used for group B's fit.
  gated   (robustness check): only blocks the current model scored as normal are used. Safer against
           learning anomalies as normal, but after a large format change nearly every block is flagged,
           so the model may never receive the data it needs to adapt.
  frozen  (sanity check): no updates. Must reproduce group B exactly (same tp, fp and fn).

Block score: SPE / Q of the model in force when the block completed (above 1 = anomaly). For a frozen model
this is group B's SPE divided by a constant, so every metric, PR-AUC included, is unchanged.

Message weights (--idf):
  cumulative (main design, pre-registered): IDF re-estimated at every update, as described above.
  fixed      (post-hoc comparison, added after the main runs): group B's weights are kept for the whole
             test period (IDF from the training blocks; unseen messages get the nearest training message's
             weight); only PCA and the Q threshold are refitted. It isolates what the weight updates do:
             in the main runs, a reworded message got its own "rare message" weight as soon as it entered
             the IDF history, which undid group B's nearest-message weighting and caused a burst of false
             alarms under low and medium drift. Results go to separate folders (drift_fixedidf/,
             drift_gated_fixedidf/); frozen is not repeated, because without updates the weights never change.

Triggered updating (--trigger tau, follow-up design, December 2026): refit only when the share of blocks the
current model flagged in the last chunk of 5,000 is above tau (no labels: the model's own alarms). Without
drift or under mild drift the model should then stay group B's; after a large format change the share jumps
and refitting starts. tau and the message weights are chosen on the validation period by select_trigger.py
(label-free rule fixed in advance), which prints the command to run. Results go to drift_<idf>_trig<tau>/.

Usage (from the project root, after group B has been run, because group B's caches are reused):
  python group_c/src/select_memory.py --log data/HDFS.log --counts results/counts.csv   # design check, once
  python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv
  python group_c/src/run_drift_c.py ... --scenarios prevalence
  python group_c/src/compare_groups.py       # recovery analysis and comparison with groups A and B

  python group_c/src/run_drift_c.py ... --idf fixed            # post-hoc comparison (core)
  python group_c/src/run_drift_c.py ... --idf fixed --scenarios prevalence

Outputs: group_c/results/drift/ (ungated, main), drift_gated/, drift_frozen/, and with --idf fixed
drift_fixedidf/ and drift_gated_fixedidf/, each with <scenario>.json (same format as groups A and B, plus
the list of model updates) and summary.csv.
"""
import argparse
import json
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd
from scipy import sparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))                  # group A: split, scenarios, evaluation
sys.path.insert(0, os.path.join(ROOT, "group_b", "src"))       # group B: representation and detector
from run_drift import (ONSET, RAMP, WINDOW_BLOCKS, evaluate, load_counts,  # noqa: E402
                       parse_scenario, scenario_list)
from run_drift_b import (MODEL, Embedder, check_against_a, clean_parse,  # noqa: E402
                         fit_pca_q_dense, idf_from_training, run_scenario, weights_for)

UPDATE_EVERY = 5000     # refit after this many completed test blocks (= evaluation window size)
MEMORY = "anchored"     # fit on all training blocks + the most recent test blocks (select_memory.py)
FIT_WINDOW = 100000     # number of most recent test blocks in the memory (select_memory.py)
MODES = ("ungated", "gated", "frozen")
OUT_SUB = {"ungated": "drift", "gated": "drift_gated", "frozen": "drift_frozen"}


# ----------------------------------------------------------------------------- helpers
def idf_from_df(df, n_blocks):
    """The IDF formula of groups A and B, from document frequencies counted so far."""
    return np.log((n_blocks + 1) / (df + 1)) + 1.0, df > 0


def pad_cols(M, n_cols):
    """Add empty columns for messages that first appear in the test period."""
    M = M.tocsr()
    if M.shape[1] == n_cols:
        return M
    return sparse.hstack([M, sparse.csr_matrix((M.shape[0], n_cols - M.shape[1]))]).tocsr()


def fit_safely(Mwin, w, Et):
    """Group B's PCA + Q fit; returns None instead of an invalid model.

    The Jackson-Mudholkar Q-statistic approximation is only valid for h0 > 0. When the residual eigenvalues
    are very uneven (one sizeable residual direction plus a long tail of small ones), h0 drops to 0 or below
    and the formula returns a meaningless threshold (close to 0, flagging almost everything). Such a refit
    is rejected and the previous model kept. Group B's fixed model has h0 = 0.165, so it is not affected.
    """
    with np.errstate(all="ignore"):
        try:
            spe, q, info = fit_pca_q_dense(Mwin @ sparse.diags(w), Et)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError) as e:
            return None, None, {"error": str(e)}
    if not np.isfinite(info["h0"]) or info["h0"] <= 0:
        return None, None, {"error": f"h0 = {info['h0']:.3f} <= 0, Q-statistic approximation not valid",
                            "h0": info["h0"]}
    if not np.isfinite(q) or q <= 0:
        return None, None, {"error": f"invalid Q threshold {q}", "h0": info["h0"]}
    return spe, q, info


# ----------------------------------------------------------------------------- online scoring
def stream(mode, M, Et, vlist, last_pos, y, model0, train_tail, update_every, fit_window, memory="sliding",
           idf="cumulative", trigger=None):
    """Score test blocks in completion order and refit after every `update_every` blocks (unless frozen).

    memory = sliding : fit on the `fit_window` most recent blocks (topped up with the last training blocks);
             anchored: fit on all training blocks plus the `fit_window` most recent test blocks.
    idf    = cumulative: re-estimate the message weights at every update;
             fixed     : keep group B's weights (model0["w"]); only PCA and Q are refitted.
    trigger= None : refit after every chunk (main design);
             tau  : refit only when the share of blocks the current model flagged in the last chunk is
                    above tau (no labels). The memory and IDF history keep accumulating either way, so a
                    triggered refit uses the most recent blocks.

    Returns per-block scores (SPE / Q of the model in force), the list of updates, and how many blocks
    each model scored. Labels (y) are only read to report the anomalous share of each fit window.
    """
    spe, q, w = model0["spe"], model0["q"], model0["w"]
    df, n_hist = model0["df"].copy(), model0["n"]
    M_tail, y_tail = train_tail
    present = (M > 0).astype(np.float64).tocsr()           # which messages each block contains (for IDF)
    done = np.flatnonzero(last_pos >= 0)
    order = done[np.argsort(last_pos[done], kind="stable")]  # completion order
    ratio = np.zeros(M.shape[0])
    window = deque(maxlen=fit_window)                         # test blocks in the fit window, oldest first
    updates = [{"model": 0, "status": "initial model = group B's model (all training blocks)",
                "fitted_after_test_blocks": 0, "fitted_at_test_line": None, "h0": model0["info"]["h0"],
                "pca_components": model0["info"]["n_components_kept"], "q_threshold": model0["q"]}]
    scored_by = [0]
    n_chunks = (len(order) + update_every - 1) // update_every
    for k in range(n_chunks):
        idx = order[k * update_every:(k + 1) * update_every]
        X = np.asarray((M[idx] @ sparse.diags(w)) @ Et)
        ratio[idx] = spe(X) / q
        scored_by[-1] += len(idx)
        if mode == "frozen" or k == n_chunks - 1:
            continue
        used = idx if mode == "ungated" else idx[ratio[idx] <= 1.0]
        rec = {"fitted_after_test_blocks": int(k * update_every + len(idx)),
               "fitted_at_test_line": int(last_pos[idx[-1]]),
               "blocks_used": int(len(used)), "blocks_not_used": int(len(idx) - len(used)),
               "chunk_alarm_share": round(float((ratio[idx] > 1.0).mean()), 5)}
        if len(used) == 0:
            rec["status"] = "no block scored as normal: model unchanged"
            updates.append(rec)
            continue
        df += np.asarray(present[used].sum(axis=0)).ravel()
        n_hist += len(used)
        window.extend(used.tolist())
        if trigger is not None and rec["chunk_alarm_share"] <= trigger:
            rec["status"] = f"not triggered (alarm share {rec['chunk_alarm_share']:.3f} <= {trigger:g}): model unchanged"
            updates.append(rec)
            continue
        n_pad = M_tail.shape[0] if memory == "anchored" else min(fit_window - len(window), M_tail.shape[0])
        win_idx = np.fromiter(window, dtype=np.int64, count=len(window))
        parts = ([M_tail[M_tail.shape[0] - n_pad:]] if n_pad > 0 else []) + [M[win_idx]]
        Mwin = sparse.vstack(parts).tocsr()
        idf_now, seen = idf_from_df(df, n_hist)
        if idf == "fixed":
            w_new = model0["w"]                                   # group B's weights, never re-estimated
        else:
            w_new, _ = weights_for(vlist, Et, idf_now, seen, "nearest")
        spe_new, q_new, info = fit_safely(Mwin, w_new, Et)
        y_win = np.concatenate([y_tail[len(y_tail) - n_pad:] if n_pad > 0 else np.zeros(0, dtype=int),
                                y[win_idx]])
        rec.update({"window_test_blocks": int(len(win_idx)), "window_training_blocks": int(max(n_pad, 0)),
                    "window_anomalous_share_report_only": round(float(y_win.mean()), 5),
                    "idf_history_blocks": int(n_hist), "messages_seen_so_far": int(seen.sum())})
        if "h0" in info:
            rec["h0"] = round(float(info["h0"]), 4)
        if spe_new is None:
            rec["status"] = "refit rejected, previous model kept: " + info["error"]
        else:
            spe, q, w = spe_new, q_new, w_new
            scored_by.append(0)
            rec.update({"model": len(scored_by) - 1, "status": "refitted",
                        "pca_components": info["n_components_kept"], "q_threshold": q})
        updates.append(rec)
    return ratio, updates, scored_by


# ----------------------------------------------------------------------------- consistency checks
def check_against_b(name, stats, b_dir):
    """Same reworded lines as group B (counts and SHA-1 fingerprint)? Returns (same_drift, group B result)."""
    p = os.path.join(b_dir, f"{name}.json")
    if not os.path.exists(p):
        return None, None
    rb = json.load(open(p))
    pb = rb["parser"]
    same = (pb["lines_reworded"] == stats["lines_reworded"] and pb["lines_parsed"] == stats["lines_parsed"]
            and pb.get("reworded_lines_sha1") == stats["reworded_lines_sha1"])
    return same, rb


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--counts", default="results/counts.csv")
    ap.add_argument("--labels", help="not needed; labels are read from --counts (kept for symmetry)")
    ap.add_argument("--scenarios", nargs="+", default=["core"])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=None,
                    help="default: ungated gated frozen (with --idf fixed: ungated gated)")
    ap.add_argument("--idf", choices=("cumulative", "fixed"), default="cumulative",
                    help="cumulative = re-estimate message weights (main design); fixed = keep group B's weights "
                         "(post-hoc comparison)")
    ap.add_argument("--trigger", type=float, default=None,
                    help="refit only when the share of blocks flagged in the last chunk is above this level "
                         "(triggered updating, chosen with select_trigger.py); default: refit after every chunk")
    ap.add_argument("--update-every", type=int, default=UPDATE_EVERY)
    ap.add_argument("--memory", choices=("anchored", "sliding"), default=MEMORY,
                    help="anchored = all training blocks + recent test blocks (main); sliding = recent blocks only")
    ap.add_argument("--fit-window", type=int, default=FIT_WINDOW, help="number of recent blocks in the memory")
    ap.add_argument("--out-root", default="group_c/results")
    ap.add_argument("--cache-dir", default="group_b/results/drift",
                    help="group B's clean-parse and embedding caches (reused, so nothing is recomputed)")
    ap.add_argument("--group-b-dir", default="group_b/results/drift", help="group B results, for the checks")
    ap.add_argument("--group-a-dir", default="results/drift", help="group A results, for the drift check")
    ap.add_argument("--embedder", choices=("sbert", "hash"), default="sbert",
                    help="'hash' is a stand-in for testing the pipeline only, never for results")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--onset", type=float, default=ONSET)
    ap.add_argument("--ramp", type=float, default=RAMP)
    ap.add_argument("--window-blocks", type=int, default=WINDOW_BLOCKS, help="evaluation windows")
    ap.add_argument("--gradual-seed", type=int, default=0)
    ap.add_argument("--max-test-lines", type=int, default=0, help="debug only: stop early")
    a = ap.parse_args()
    if a.modes is None:
        a.modes = ["ungated"] if a.trigger is not None else \
            ["ungated", "gated"] if a.idf == "fixed" else list(MODES)
    t_start = time.time()

    block_ids, _, y_all, _, cut, ts = load_counts(a.counts)          # same blocks, labels and split as A, B
    block_index = {b: i for i, b in enumerate(block_ids)}
    test_ids = block_ids[ts:]
    test_index = {b: i for i, b in enumerate(test_ids)}
    y = y_all[ts:]

    # Initial model: exactly group B's (same functions, same data).
    M_all, meta = clean_parse(a.log, block_index, test_ids[0], a.cache_dir)
    emb = Embedder(a.embedder, a.model, os.path.join(a.cache_dir, f"embeddings_{a.embedder}.npz"))
    clean_vocab = {t: j for j, t in enumerate(meta["vocab"])}
    E = emb.matrix(meta["vocab"])
    M_tr = M_all[:cut]
    idf_train, seen_train = idf_from_training(M_tr)
    w_clean, _ = weights_for(meta["vocab"], E, idf_train, seen_train, "nearest")
    spe0, q0, info0 = fit_pca_q_dense(M_tr @ sparse.diags(w_clean), E)
    df_train = np.asarray((M_tr > 0).sum(axis=0)).ravel().astype(np.float64)
    t0_tail = 0 if a.memory == "anchored" else max(0, cut - a.fit_window)
    tail, y_tail = M_all[t0_tail:cut], y_all[t0_tail:cut]
    print(f"initial model = group B's ({a.embedder}): PCA kept {info0['n_components_kept']} components, "
          f"Q = {q0:.4f}; updates every {a.update_every:,} completed blocks; memory: {a.memory}, "
          f"{a.fit_window:,} recent blocks{' + all training blocks' if a.memory == 'anchored' else ''}; "
          f"message weights: {a.idf}; refits: "
          f"{'after every chunk' if a.trigger is None else f'only when the alarm share is above {a.trigger:g}'}; "
          f"modes: {', '.join(a.modes)}")

    suffix = ("_fixedidf" if a.idf == "fixed" else "") + (f"_trig{a.trigger:g}" if a.trigger is not None else "")
    out_dirs = {m: os.path.join(a.out_root, OUT_SUB[m] + suffix) for m in a.modes}
    summaries = {}
    for m, d in out_dirs.items():
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "summary.csv")
        summaries[m] = {r["scenario"]: r for r in pd.read_csv(p).to_dict("records")} if os.path.exists(p) else {}

    for name in scenario_list(a.scenarios):
        sc = parse_scenario(name)
        print(f"\n== {name}: statements {sc['statements'] or '-'}")
        vocab = dict(clean_vocab)
        M, first_pos, last_pos, touched, stats, onset, ramp = run_scenario(sc, a, meta, test_index, vocab)
        vlist = list(vocab)
        Et = emb.matrix(vlist)
        w0, mapping = weights_for(vlist, Et, idf_train, seen_train, "nearest")
        stats["initial_unseen_message_weights"] = mapping
        model0 = {"spe": spe0, "q": q0, "w": w0, "info": info0, "n": cut,
                  "df": np.concatenate([df_train, np.zeros(len(vlist) - len(df_train))])}
        train_tail = (pad_cols(tail, len(vlist)), y_tail)
        same_as_a = check_against_a(name, stats, a.group_a_dir)
        same_as_b, res_b = check_against_b(name, stats, a.group_b_dir)
        print(f"   reworded {stats['lines_reworded']:,} lines; {len(stats['new_messages'])} new messages; "
              f"parse {stats['parse_seconds']}s; same drift as group A: {same_as_a}; as group B: {same_as_b}")

        for mode in a.modes:
            t0 = time.time()
            ratio, updates, scored_by = stream(mode, M, Et, vlist, last_pos, y, model0, train_tail,
                                               a.update_every, a.fit_window, a.memory, a.idf, a.trigger)
            res = evaluate(np.zeros((len(y), 1)), first_pos, last_pos, touched, y, lambda _: ratio, 1.0,
                           onset, ramp, sc["type"], a.window_blocks, has_unknown=False)
            o, ph, ex = res["overall"], res["by_phase"], res["by_exposure"]
            frozen_ok = None
            if mode == "frozen" and same_as_b:
                ob = res_b["overall"]
                frozen_ok = all(o[k] == ob[k] for k in ("tp", "fp", "fn"))
            fits = [u for u in updates[1:] if u.get("status") == "refitted"]
            used = sum(u["blocks_used"] for u in updates[1:])
            offered = used + sum(u["blocks_not_used"] for u in updates[1:])
            out = {"group": "C", "update_mode": mode, "scenario": sc,
                   "settings": {"embedder": a.embedder, "model": a.model if a.embedder == "sbert" else None,
                                "masking": meta.get("masking"),
                                "block_vector": "TF-IDF-weighted sum of L2-normalised message embeddings",
                                "update_mode": mode, "update_every_blocks": a.update_every,
                                "memory": a.memory, "fit_window_blocks": a.fit_window, "trigger": a.trigger,
                                "idf": "cumulative over training blocks + test blocks used for updates"
                                       if a.idf == "cumulative" else
                                       "fixed: group B's weights (training IDF) for the whole test period",
                                "unseen_weight": "nearest seen message (until the message has been seen)"
                                                 if a.idf == "cumulative" else "nearest training message (group B)",
                                "score": "SPE / Q of the model in force when the block completed; > 1 = anomaly",
                                "onset": a.onset, "ramp": a.ramp, "onset_test_line": onset, "ramp_lines": ramp,
                                "test_period_lines": meta["test_lines"], "gradual_seed": a.gradual_seed,
                                "window_blocks": a.window_blocks, "initial_q_threshold": q0,
                                "initial_pca_components": info0["n_components_kept"]},
                   "drift_matches_group_a": same_as_a, "drift_matches_group_b": same_as_b,
                   "frozen_matches_group_b": frozen_ok, "parser": stats,
                   "updates": updates, "blocks_scored_per_model": scored_by, **res}
            with open(os.path.join(out_dirs[mode], f"{name}.json"), "w") as f:
                json.dump(out, f, indent=2)

            post = ph.get("after_ramp" if sc["type"] == "gradual" else "after_onset", {})
            hit, clean = ex.get("with_reworded_lines", {}), ex.get("without_reworded_lines", {})
            summaries[mode][name] = {
                "scenario": name, "group": "C", "update_mode": mode, "idf": a.idf, "trigger": a.trigger,
                "memory": a.memory,
                "fit_window": a.fit_window, "embedder": a.embedder,
                "type": sc["type"], "level": sc["level"], "prevalence": sc["prevalence"],
                "subset_seed": sc["subset_seed"], "statements": " ".join(sc["statements"]),
                "lines_reworded": stats["lines_reworded"], "new_messages": len(stats["new_messages"]),
                "drift_matches_group_a": same_as_a, "drift_matches_group_b": same_as_b,
                "frozen_matches_group_b": frozen_ok,
                "models_fitted": len(fits), "updates_without_refit": len(updates) - 1 - len(fits),
                "share_of_blocks_used_for_updates": round(used / offered, 4) if offered else None,
                "final_q": fits[-1]["q_threshold"] if fits else q0,
                "final_pca_components": fits[-1]["pca_components"] if fits else info0["n_components_kept"],
                **{f"all_{k}": o.get(k) for k in ("precision", "recall", "f1", "fpr", "pr_auc", "tp", "fp", "fn")},
                "before_onset_fpr": ph.get("before_onset", {}).get("fpr"),
                **{f"after_{k}": post.get(k) for k in ("blocks", "precision", "recall", "f1", "fpr", "pr_auc")},
                "blocks_with_reworded_lines": hit.get("blocks", 0),
                "with_reworded_fpr": hit.get("fpr"), "with_reworded_recall": hit.get("recall"),
                "without_reworded_fpr": clean.get("fpr"), "without_reworded_recall": clean.get("recall")}
            pd.DataFrame(list(summaries[mode].values())).to_csv(os.path.join(out_dirs[mode], "summary.csv"),
                                                                index=False)
            extra = f"; same as group B: {frozen_ok}" if mode == "frozen" else \
                f"; {len(fits)} refits, {used:,}/{offered:,} blocks used"
            print(f"   [{mode:7s}] P={o['precision']:.4f} R={o['recall']:.4f} F1={o['f1']:.4f} "
                  f"FPR={o['fpr']:.5f} PR-AUC={o.get('pr_auc', float('nan')):.4f} tp={o['tp']} fp={o['fp']} "
                  f"fn={o['fn']} | after drift F1={post.get('f1', float('nan')):.4f} "
                  f"FPR={post.get('fpr', float('nan')):.5f}{extra} ({time.time() - t0:.0f}s)")
    print(f"\nwrote {', '.join(os.path.join(d, 'summary.csv') for d in out_dirs.values())} "
          f"({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
