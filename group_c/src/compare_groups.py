#!/usr/bin/env python3
"""
Recovery analysis and comparison of groups A, B and C, with one shared definition.

Reads the scenario results the three groups have already written (no rerun, no labels beyond the metrics
already stored) and adds the recovery measures the research question asks for.

Reference for every method = its OWN no-drift run (none.json), window by window. Every run scores the same
test blocks in the same evaluation windows (5,000 blocks, ordered by first line), so the clean run tells
what each window would look like without drift; this is checked. Using each method's own clean run matters
because clean false-alarm rates differ between methods and change over the test period (group B: 0 to 1.3%
per window), so a fixed threshold would count normal variation as drift damage.

  excess FPR of a window   = FPR in the drift run - FPR in the method's clean run, same window
  degraded window          = excess FPR > delta (default 0.01: one percentage point, about 50 extra false
                             alarms in a window of 5,000 blocks)
  recovered from window r  = the first window from which every later window is not degraded, after at least
                             one degraded window; if the last window is still degraded: not recovered
  lines to recover         = test-period lines from the drift onset to the start of window r (0 if r starts
                             before the onset)
  extra false alarms / extra missed anomalies = drift run minus the method's clean run, whole test period
Windows smaller than half the window size (the last 13 blocks) are ignored for recovery.

Usage (from the project root):
  python group_c/src/compare_groups.py
  python group_c/src/compare_groups.py --delta 0.005      # sensitivity of the recovery definition

Triggered-updating runs (run_drift_c.py --trigger, folders drift[_fixedidf]_trig<tau>/) are found automatically
and added as C-trig<tau> (C-fixedIDF-trig<tau> with fixed weights).

Outputs: group_c/results/comparison.csv (one row per method and scenario),
group_c/results/figures/fig4_recovery_fpr_over_time.png (false-alarm rate per window, high-magnitude drift) and,
once a triggered run exists, fig5_triggered_updates.png (groups B and C with and without triggered updating,
medium and high drift).
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

METHODS = [("A", "results/drift", "group A: templates, fixed"),
           ("B", "group_b/results/drift", "group B: semantic, fixed"),
           ("C", "group_c/results/drift", "group C: semantic, online"),
           ("C-gated", "group_c/results/drift_gated", "group C, gated updates (robustness)"),
           ("C-fixedIDF", "group_c/results/drift_fixedidf", "group C, fixed weights (post-hoc)"),
           ("C-fixedIDF-gated", "group_c/results/drift_gated_fixedidf", "group C, fixed weights, gated (post-hoc)")]


TRIG_DIR = re.compile(r"^drift(_gated)?(_fixedidf)?_trig([0-9.]+)$")


def discover_methods(root="group_c/results"):
    """The fixed list plus every triggered-updating result folder."""
    out = list(METHODS)
    if os.path.isdir(root):
        for f in sorted(os.listdir(root)):
            m = TRIG_DIR.match(f)
            if m and os.path.isdir(os.path.join(root, f)):
                gated, fixed, tau = m.groups()
                key = "C-" + ("fixedIDF-" if fixed else "") + ("gated-" if gated else "") + f"trig{tau}"
                label = (f"group C, triggered updates (trigger {tau}" + (", fixed weights" if fixed else "")
                         + (", gated" if gated else "") + ")")
                out.append((key, os.path.join(root, f), label))
    return out


def chosen_trigger_key(methods, path="group_c/results/selection/trigger_selection.json"):
    """Method key of the triggered design chosen by select_trigger.py (or the first triggered run found)."""
    keys = [k for k, _, _ in methods if "trig" in k and "gated" not in k]
    if os.path.exists(path):
        c = json.load(open(path)).get("chosen")
        if c:
            k = "C-" + ("fixedIDF-" if c["idf"] == "fixed" else "") + f"trig{c['trigger']:g}"
            if k in keys:
                return k
    return keys[0] if keys else None


def counts(w):
    """tp, fp, fn, tn of one evaluation window, from the rates stored in the results."""
    neg = w["blocks"] - w["anomalous"]
    tp = int(round(w["recall"] * w["anomalous"]))
    fp = int(round(w["fpr"] * neg))
    return tp, fp, w["anomalous"] - tp, neg - fp


def prf(tp, fp, fn, tn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def recovery(run, clean, delta):
    ws, wc = run["windows"], clean["windows"]
    if [w["first_test_line"] for w in ws] != [w["first_test_line"] for w in wc]:
        raise SystemExit("evaluation windows differ between the drift run and the clean run")
    size = run["settings"]["window_blocks"]
    onset = run["settings"]["onset_test_line"]
    valid = [i for i, w in enumerate(ws) if w["blocks"] >= size / 2]
    excess = {i: ws[i]["fpr"] - wc[i]["fpr"] for i in valid}
    degraded = [i for i in valid if excess[i] > delta]
    out = {"degraded_windows": len(degraded), "max_excess_fpr": max(excess.values())}
    if not degraded:
        out.update(status="no degradation", recovered_from_window=None, lines_to_recover=0)
        return out
    if degraded[-1] == valid[-1]:
        out.update(status="not recovered", recovered_from_window=None, lines_to_recover=None)
        return out
    r = next(i for i in valid if i > degraded[-1])
    agg = np.sum([counts(ws[i]) for i in range(r, len(ws))], axis=0)
    m = prf(*agg)
    out.update(status="recovered", recovered_from_window=r,
               lines_to_recover=max(0, ws[r]["first_test_line"] - onset),
               **{f"after_recovery_{k}": v for k, v in m.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.01, help="excess false-alarm rate that counts as degraded")
    ap.add_argument("--out", default="group_c/results/comparison.csv")
    ap.add_argument("--figure", default="group_c/results/figures/fig4_recovery_fpr_over_time.png")
    ap.add_argument("--figure5", default="group_c/results/figures/fig5_triggered_updates.png")
    a = ap.parse_args()

    methods = discover_methods()
    rows, runs = [], {}
    for key, d, _ in methods:
        if not os.path.exists(os.path.join(d, "none.json")):
            print(f"skipping {key}: no clean run in {d}")
            continue
        clean = json.load(open(os.path.join(d, "none.json")))
        for f in sorted(os.listdir(d)):
            if not f.endswith(".json") or f == "nearest_match_check.json":
                continue
            run = json.load(open(os.path.join(d, f)))
            if "overall" not in run:
                continue
            name = run["scenario"]["name"]
            runs[(key, name)] = run
            o, oc, ph = run["overall"], clean["overall"], run["by_phase"]
            post = ph.get("after_ramp" if run["scenario"]["type"] == "gradual" else "after_onset", {})
            row = {"method": key, "scenario": name, "type": run["scenario"]["type"],
                   "level": run["scenario"]["level"], "prevalence": run["scenario"]["prevalence"],
                   **{k: o.get(k) for k in ("precision", "recall", "f1", "fpr", "pr_auc")},
                   "after_drift_f1": post.get("f1"), "after_drift_fpr": post.get("fpr"),
                   "after_drift_recall": post.get("recall"),
                   "spanning_onset_fpr": ph.get("spanning_onset", {}).get("fpr"),
                   "extra_false_alarms": o["fp"] - oc["fp"], "extra_missed_anomalies": o["fn"] - oc["fn"]}
            if name != "none":
                row.update(recovery(run, clean, a.delta))
            rows.append(row)
    d = pd.DataFrame(rows)
    order = {k: i for i, (k, _, _) in enumerate(methods)}
    d = d.sort_values(["scenario", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out, index=False)

    core = ["none"] + [f"{t}_{l}" for t in ("sudden", "gradual") for l in ("low", "medium", "high")]
    print(f"recovery: degraded = false-alarm rate more than {a.delta:.3f} above the method's own clean run\n")
    print(f"{'scenario':16s} {'method':18s} {'F1':>6s} {'F1 after':>8s} {'FPR after':>9s} {'extra FA':>9s} "
          f"{'extra miss':>10s}  recovery")
    for name in core:
        for _, r in d[d.scenario == name].iterrows():
            rec = "" if name == "none" else (
                f"{r['status']}" + (f" (window {int(r['recovered_from_window'])}, {int(r['lines_to_recover']):,} "
                                    f"lines after onset)" if r["status"] == "recovered" else ""))
            print(f"{name:16s} {r['method']:18s} {r['f1']:6.3f} {r['after_drift_f1']:8.3f} {r['after_drift_fpr']:9.4f} "
                  f"{int(r['extra_false_alarms']):9,d} {int(r['extra_missed_anomalies']):10,d}  {rec}")
    print(f"\nwrote {a.out}")
    labels = {k: lab for k, _, lab in methods}
    # Categorical slots 1-6 of the reference palette (validated together: CVD and normal-vision separation
    # pass). Each method keeps its colour in every figure; line style and marker are secondary cues, and
    # every line is named in the legend, so colour is never the only cue.
    style = {"A": ("#257de0", "-", "o"), "B": ("#f47230", "-", "o"), "C": ("#00b894", "-", "o"),
             "C-gated": ("#f2a600", "--", "o"), "C-fixedIDF": ("#ee7fac", "-.", "o")}
    figure(runs, style, labels, [("sudden_high", "Sudden drift, high magnitude"),
                                 ("gradual_high", "Gradual drift, high magnitude")], a.figure, ncol=3)
    trig = chosen_trigger_key(methods)
    if trig:
        style5 = {"B": style["B"], "C": style["C"], trig: ("#008a17", "-", "s")}
        labels5 = dict(labels, C="group C: semantic, online (refit after every chunk)")
        figure(runs, style5, labels5, [("sudden_medium", "Sudden drift, medium magnitude"),
                                       ("sudden_high", "Sudden drift, high magnitude"),
                                       ("gradual_high", "Gradual drift, high magnitude")], a.figure5, ncol=3)


def figure(runs, style, labels, panels, path, ncol=3):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figure skipped")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.2), sharey=True)
    for ax, (name, title) in zip(axes, panels):
        for key in style:
            run = runs.get((key, name))
            if run is None:
                continue
            size = run["settings"]["window_blocks"]
            ws = [w for w in run["windows"] if w["blocks"] >= size / 2]
            x = [w["first_test_line"] / 1e6 for w in ws]
            colour, ls, mk = style[key]
            ax.plot(x, [w["fpr"] for w in ws], color=colour, ls=ls, lw=2, marker=mk, ms=4,
                    label=labels[key], zorder=3)
        any_run = next((runs[(k, name)] for k in style if (k, name) in runs), None)
        if any_run:
            s = any_run["settings"]
            ax.axvline(s["onset_test_line"] / 1e6, color="#666666", lw=1, ls=":", zorder=1)
            ax.text(s["onset_test_line"] / 1e6, 1.03, " drift starts", color="#666666", fontsize=9, va="bottom")
            if name.startswith("gradual"):
                end = (s["onset_test_line"] + s["ramp_lines"]) / 1e6
                ax.axvline(end, color="#666666", lw=1, ls=":", zorder=1)
                ax.text(end, 1.03, " all lines reworded", color="#666666", fontsize=9, va="bottom")
        ax.set_title(title, fontsize=11, color="#191919", loc="left", pad=18)
        ax.set_xlabel("start of evaluation window (test-period line, millions)", color="#666666")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#bbbbbb")
        ax.tick_params(colors="#666666")
    axes[0].set_ylabel("false-alarm rate per window", color="#666666")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
