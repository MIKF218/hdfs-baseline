# Group C: Semantic Representation, Online Unsupervised Detector (HDFS)

Group C is group B's model that keeps learning from the stream, without labels. Representation, detector
family, split, drift scenarios and metrics are group B's and group A's code, imported rather than copied.
Only one thing changes: the detector is re-estimated while the test period streams in.

| Kept identical to groups A and B | How |
|---|---|
| Blocks, labels, chronological 60/20/20 split | `load_counts` on `results/counts.csv` |
| Drift scenarios, onset, ramp, gradual seed, paraphrases | same `scenario_list`, `parse_scenario`, `paraphrases.py` and injection rule; checked against A and B (counts and SHA-1 fingerprint of reworded lines) |
| Representation | group B's masking, frozen Sentence-BERT embeddings (`all-MiniLM-L6-v2`), TF-IDF-weighted block vectors, nearest-message weight for unseen messages |
| Detector family | PCA keeping 95% of the variance, squared prediction error, Q-statistic threshold at alpha = 0.001 |
| Starting point | exactly group B's model (fitted on all training blocks) |
| Metrics | same `evaluate` function: overall, by phase, by exposure, per window of 5,000 blocks |

## Results (HDFS, December 2026)

Checks: in every group C result set, the reworded lines matched groups A and B in all 19 scenarios (counts and
SHA-1 fingerprint); with updating switched off, group C reproduced group B exactly (1,621 caught, 509 false
alarms, 58 missed) in all 19 scenarios; a trigger that can never fire (`--trigger 1.0`) reproduces group B too.

| Version | F1, no drift | F1, low and medium drift | Sudden high: F1 / false alarms after drift | Gradual high: F1 / false alarms after drift | F1, prevalence (mean of 12) |
|---|---|---|---|---|---|
| Group B (reference, never updates) | 0.851 | 0.857–0.860 | 0.034 / 100% | 0.039 / 100% | 0.816 |
| C main: refit after every 5,000 blocks (`drift/`) | 0.544 | 0.058–0.164 | 0.248 / 3.8% | 0.069 / 16.5% | 0.281 |
| C gated, robustness (`drift_gated/`) | 0.668 | 0.025–0.034 | 0.033 / 100% | 0.034 / 100% | 0.294 |
| C fixed weights, post-hoc (`drift_fixedidf/`) | 0.655 | 0.656–0.682 | 0.157 / 11.5% | 0.085 / 16.5% | 0.652 |
| C triggered at 0.15, follow-up (`drift_trig0.15/`) | 0.851 | 0.857–0.860 | 0.230 / 5.2% | 0.074 / 16.5% | 0.792 |

* **Recovery** (each method against its own no-drift run, tolerance 0.01): after sudden high drift the main
  design recovers from window 9 (479,730 lines after onset) and triggered updating from window 15 (878,054
  lines); groups A and B, gated and fixed-weight updating do not. No version recovers from gradual high drift.
  The verdicts hold for tolerances from 0.005 to 0.02.
* **Main design, costs:** on clean data it catches 48% of anomalies (group B: 97%), because the Q threshold
  rises from 19.2 to 28.9 as test blocks enter the memory; under mild drift re-estimated weights give reworded
  messages a "rare message" weight and cause a false-alarm burst (about 9,900 to 38,000 extra false alarms).
* **Fixed weights** remove that burst completely (no extra false alarms in the 12 mild-drift runs) but still
  lose detections, so the burst comes from the weights and the lost detections from refitting itself.
* **Triggered updating** never refits without drift or under mild drift (identical to group B), refits 4 times
  after sudden high drift and 10 times after gradual high drift. In 2 of 12 prevalence runs group B's own false
  alarms set it off; one stayed about the same (F1 0.643 vs 0.630), one got worse (0.325 vs 0.630).
* **Gated updating** deadlocks after drift: it flags nearly every block, so it almost never gets blocks to
  learn from.

Figures: `results/figures/fig4_recovery_fpr_over_time.png` (all methods, high drift) and
`results/figures/fig5_triggered_updates.png` (group B vs group C with and without the trigger). Full table:
`results/comparison.csv`. Order of development, to state in the thesis: the anchored memory and the h0 check
followed problems first noticed on test runs while the code was tested; the fixed-weight comparison and
triggered updating were added after the main results; every setting was chosen on the validation period
without labels.

## What is new: unsupervised updating

* **Scoring.** Each test block is scored when it completes (its last line), in completion order, by the
  model in force at that moment. Score = SPE / Q of that model (above 1 = anomaly).
* **Updates.** After every 5,000 completed test blocks the model is refitted. Only blocks that completed
  before the update are used, so no block is ever scored by a model that has seen it.
* **IDF weights** are updated incrementally: document frequencies over the training blocks plus every test
  block used so far, so a reworded message gets its own weight once it has appeared. Until then it gets the
  nearest seen message's weight (group B's rule).
* **Memory.** PCA and the Q threshold are refitted on all training blocks plus the 100,000 most recent
  completed test blocks (anchored memory). This was chosen on the validation period (below).
* **Validity check.** The Q-statistic approximation (Jackson & Mudholkar) is only valid for h0 > 0. A refit
  with h0 <= 0 (very uneven residual eigenvalues; Q then collapses towards 0 and flags almost everything) is
  rejected and the previous model kept. Group B's fixed model has h0 = 0.165.
* **Labels** are used only to compute metrics and to report the anomalous share of each update window.

| Update mode (`--modes`) | Role | Blocks used for updating |
|---|---|---|
| `ungated` | **main design** | every completed block, as all training blocks were used for group B's fit |
| `gated` | robustness check | only blocks the current model scored as normal (safer against learning anomalies, but can deadlock after a large format change, when nearly every block is flagged) |
| `frozen` | sanity check | none; must reproduce group B exactly (same tp, fp, fn) |

All three modes are computed from one parse of each scenario.

## Post-hoc comparison: fixed message weights (`--idf fixed`)

Added after the main runs (December 2026), clearly separate from the pre-registered main design. In the main
runs a reworded message gets its own "rare message" IDF weight as soon as it enters the IDF history,
replacing group B's nearest-message weight. Under low and medium drift this produced a burst of false
alarms right after the drift started, although frozen group B was unaffected. The fixed-weight version keeps
group B's weights for the whole test period and only refits PCA and the Q threshold, which isolates the
effect of the weight updates. Everything else (memory, update schedule, h0 check, split, drift, metrics) is
unchanged. Results go to `drift_fixedidf/` and `drift_gated_fixedidf/`; `compare_groups.py` includes them
as `C-fixedIDF` and `C-fixedIDF-gated`.

## Follow-up design: triggered updating (`--trigger`, `select_trigger.py`)

Added after the main runs (December 2026) to address the two costs they showed: refitting when nothing has
changed widened the Q threshold and cost detections, and re-estimated weights caused the false-alarm burst
under mild drift. The model refits only when the share of blocks it flagged in the last chunk of 5,000 is
above a trigger level tau. That share is the model's own output, so no labels are used. Without drift or
under mild drift the model should stay group B's; after a large format change the share jumps and refitting
starts. The memory and IDF history keep accumulating, so a triggered refit uses the most recent blocks.
Everything else is the main design.

tau and the message weights were chosen on the validation period only (no labels, no test data), by a rule
written into `select_trigger.py` before it was run. Validation drift now includes low and medium magnitude,
which the first selection did not test:

* candidates: tau in {0.10, 0.15, 0.20, 0.30, 0.50} x weights {fixed, cumulative};
* eligible: keeps at least 95% of the frozen model's alarms on clean data (retention, a label-free guard
  against losing detections), no more than 0.01 extra alarm share on clean data, and no more than 0.01 extra
  alarm share after the onset under any low or medium drift scenario;
* chosen: lowest mean alarm share after high-magnitude drift onset; differences below 0.001 are ties, broken
  by fewer refits, then the larger tau.

The script prints the chosen design and the exact commands to run. Its results go to
`drift[_fixedidf]_trig<tau>/`, and `compare_groups.py` adds them automatically (`C-trig<tau>`) and draws
figure 5 (groups B and C, with and without the trigger, under medium and high drift). Sanity check:
`--trigger 1.0` can never fire and reproduces group B exactly.

## Design selection on the validation period (`select_memory.py`)

A first version refitted on the 20,000 most recent blocks only. On clean data its Q threshold jumped
between about 0.4 and 23 from update to update, because HDFS blocks complete in bursts of similar blocks
(for example mass deletions), so a short window of recent blocks is much less varied than the training data.
The memory was therefore chosen on the validation period (the 20% of blocks between training and test, used
by no group), before any group C test result was produced, without labels:

* the same drift generator is injected into the validation period (no drift, sudden high, gradual high);
* candidates: sliding windows of 20k, 50k, 100k or 200k recent blocks, and anchored memories (all training
  blocks + 20k, 50k, 100k or 200k recent blocks);
* eligible: share of blocks flagged on clean data not above the frozen model's (0.0305);
* chosen: lowest mean share flagged after drift onset; differences below 0.001 are ties, ties go to the
  smaller memory.

| Memory | Recent blocks | Flagged, no drift | Eligible | Flagged after drift onset (mean of sudden and gradual high) |
|---|---|---|---|---|
| sliding | 20,000 | 0.0688 | no | 0.077 |
| sliding | 50,000 | 0.0369 | no | 0.085 |
| sliding | 100,000 | 0.0332 | no | 0.382 |
| sliding | 200,000 | 0.0287 | yes | 0.352 |
| anchored | 20,000 | 0.0279 | yes | 0.232 |
| anchored | 50,000 | 0.0270 | yes | 0.176 |
| **anchored** | **100,000** | **0.0267** | **yes** | **0.167** (chosen) |
| anchored | 200,000 | 0.0266 | yes | 0.167 (tie, larger) |

For reference the frozen model flags 0.887 of validation blocks after high-magnitude drift.

## Recovery measures (`compare_groups.py`)

Computed the same way for groups A, B and C from the stored results:

* reference = each method's **own** no-drift run, window by window (clean false-alarm rates differ between
  methods and over time; group B's ranges from 0 to 1.3% per window);
* a window is **degraded** when its false-alarm rate is more than 0.01 above the clean run's (about 50
  extra false alarms in 5,000 blocks); `--delta` changes this for a sensitivity check;
* **recovered from window r** = first window after which no window is degraded; **lines to recover** = test
  lines from the drift onset to the start of that window; **not recovered** if the last window is degraded;
* plus extra false alarms and extra missed anomalies over the whole test period, and F1 / FPR after recovery.

## Commands

Run from the project root (`hdfs-baseline/`), in the same container as groups A and B. Group B must have
been run first: group C reuses its clean-parse and embedding caches (`group_b/results/drift/`), so nothing
is re-embedded and the model is not downloaded again.

```bash
# 1. design check on the validation period (once, about 15-20 minutes; must print "chosen: anchored memory, 100,000 blocks")
python group_c/src/select_memory.py --log data/HDFS.log --counts results/counts.csv

# 2. go/no-go check: no drift; [frozen] must print "same as group B: True"
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --scenarios none

# 3. core scenarios (7 runs) and prevalence scenarios (12 runs)
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --scenarios prevalence

# 4. post-hoc comparison with fixed message weights: core and prevalence (19 runs)
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf fixed
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf fixed --scenarios prevalence

# 5. follow-up: choose the trigger on the validation period (about 30-40 minutes, resumes if interrupted),
#    then run the two commands it prints (core and prevalence scenarios)
python group_c/src/select_trigger.py --log data/HDFS.log --counts results/counts.csv

# 6. recovery analysis and comparison of groups A, B and C, figures 4 and 5 (seconds; needs matplotlib)
python group_c/src/compare_groups.py
```

Each scenario prints one line per mode and checks that the drift is the same as in groups A and B.

## Folder structure

```
group_c/
├── README.md
├── src/
│   ├── run_drift_c.py        drift scenarios with online updating (ungated, gated, frozen)
│   ├── select_memory.py      design selection on the validation period (label-free)
│   ├── select_trigger.py     trigger selection for the follow-up design (validation, label-free)
│   └── compare_groups.py     recovery measures and comparison of groups A, B and C, figure 4
└── results/
    ├── drift/                main design (ungated): one <scenario>.json per run + summary.csv
    ├── drift_gated/          robustness check (gated updates)
    ├── drift_frozen/         sanity check (no updates, must equal group B)
    ├── drift_fixedidf/       post-hoc comparison: group B's message weights kept fixed
    ├── drift_gated_fixedidf/ post-hoc comparison, gated updates
    ├── drift_trig<tau>/      follow-up design: triggered updating (tau chosen by select_trigger.py)
    ├── selection/            memory_selection and trigger_selection .csv / .json (cache/ is ignored by git)
    ├── comparison.csv        one row per method and scenario, with recovery measures
    └── figures/              fig4_recovery_fpr_over_time.png, fig5_triggered_updates.png
```

Each scenario JSON also lists every model update (when, blocks used, components kept, Q threshold, h0,
anomalous share of the window for reporting) and how many blocks each model scored.
