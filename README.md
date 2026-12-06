# Streaming Log Anomaly Detection under Format Drift (HDFS)

Code and results for the master's thesis **Streaming Log Anomaly Detection under Format Drift**
(M.Sc. Big Data Analytics and Management, Bahçeşehir University).

The thesis compares how anomaly detectors react when normal log messages are reworded (format drift)
while the events they describe stay the same. Three method groups are compared under identical
conditions: the same data split, drift scenarios, detector and metrics.

| Group | Representation | Detector | Where | Status |
|---|---|---|---|---|
| A | Drain3 template counts | PCA + Q-statistic, fixed | this folder (`src/`, `results/`) | done |
| B | Sentence-BERT message embeddings | PCA + Q-statistic, fixed | [`group_b/`](group_b/README.md) | done |
| C | Sentence-BERT message embeddings | PCA + Q-statistic, updated online without labels (3 versions) | [`group_c/`](group_c/README.md) | done |

Groups B and C import group A's code for the split, drift injection and evaluation (group C also imports
group B's representation and detector), so all groups are tested on exactly the same reworded log lines
(checked by a fingerprint of the reworded lines).

**Current stage (December 2026):** groups A, B and C are complete on HDFS, including no-drift baselines,
sudden and gradual drift at three magnitudes, prevalence runs and robustness checks. Group C was run in three
versions: the main design, a post-hoc comparison with fixed message weights, and a follow-up design with
triggered updating; every group C setting was chosen on the validation period without labels.

---

## Main results so far

| Scenario | F1, group A | F1, group B | F1, group C main | F1, group C triggered |
|---|---|---|---|---|
| No drift | 0.979 | 0.851 | 0.544 | 0.851 |
| Low or medium rewording (sudden or gradual) | 0.034–0.039 | 0.857–0.860 | 0.058–0.164 | 0.857–0.860 |
| High rewording, sudden | 0.034 | 0.034 | 0.248 | 0.230 |
| High rewording, gradual | 0.036 | 0.039 | 0.069 | 0.074 |

| False-alarm rate after high-magnitude drift | Group A | Group B | Group C main | Group C triggered |
|---|---|---|---|---|
| Sudden | 100% | 100% | 3.8% (recovered from window 9) | 5.2% (recovered from window 15) |
| Gradual | 100% | 100% | 16.5% (not recovered) | 16.5% (not recovered) |

Group A flags every normal block once any common message is reworded in a way the parser does not absorb.
Group B tolerates low and medium rewording but collapses at high magnitude, when reworded messages become
closer in meaning to a different event. Neither fixed group recovers. Group C, which keeps updating without
labels, is the only group that recovers from sudden high-magnitude drift. Its main design (refit after every
5,000 blocks) pays for that with half of the detections on clean data and a false-alarm burst under mild drift;
triggered updating (refit only when more than 15% of recent blocks are flagged) keeps group B's results without
drift and under mild drift. No group recovers from gradual high-magnitude drift. Details: group A below,
group B in [`group_b/README.md`](group_b/README.md), group C in [`group_c/README.md`](group_c/README.md).

---

# Group A: Template-Based Fixed Detector

Group A is a template-based pipeline with a fixed (non-updating) anomaly detector. Raw logs are parsed
into event templates with Drain3, each HDFS block becomes an event-count vector, and PCA flags blocks
that deviate from normal behaviour.

---

## Headline result (no drift)

Primary detector: **PCA + Q-statistic threshold (α = 0.001), no labels used for training or thresholding.**

| Precision | Recall | F1 | False-positive rate | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| 0.997 | 0.962 | 0.979 (95% CI 0.974–0.985) | 0.00004 | 0.957 | 0.978 |

Test set: final 20% of blocks (115,013 blocks, 1,679 anomalous). 1,616 anomalies caught, 63 missed,
5 false alarms. The result is deterministic and identical for every α from 0.01 to 0.0001.

Comparison detectors (reference only, not thesis methods):

| Detector | Labels used | F1 | PR-AUC |
|---|---|---|---|
| PCA, 99th percentile of training scores | None | 0.707 | 0.957 |
| Isolation Forest, 99th percentile (5 seeds) | None | 0.734 ± 0.093 | 0.754 |
| Logistic regression | Training and threshold | 0.973 | 0.996 |
| Random forest | Training and threshold | 0.998 | 1.000 |

---

## Project structure

```
hdfs-baseline/
├── .devcontainer/
│   └── devcontainer.json             VS Code Dev Container config
├── .dockerignore
├── .gitignore                        ignores data/ and Python cache only
├── Dockerfile                        Python 3.12 image; default command runs the primary pipeline
├── README.md
├── requirements.txt                  drain3, scikit-learn, pandas, numpy, sentence-transformers (pinned)
├── group_b/                          group B: semantic representation
│   ├── README.md                     group B design, results and commands
│   ├── src/run_drift_b.py            group B drift scenarios (imports group A's code)
│   └── results/
│       ├── drift/                    main design: summary.csv + one JSON per scenario
│       ├── drift_maxweight/          robustness check (unseen messages at maximum weight)
│       ├── figures/                  fig3_group_a_vs_b_fpr_over_time.png
│       └── v1_invalid/               first run, failed the baseline check; kept for the record
├── group_c/                          group C: semantic representation, online unsupervised detector
│   ├── README.md                     group C design, design selection, recovery measures and commands
│   ├── src/run_drift_c.py            group C drift scenarios (ungated, gated, frozen updates)
│   ├── src/select_memory.py          design selection on the validation period (label-free)
│   ├── src/select_trigger.py         trigger selection for the follow-up design (label-free)
│   ├── src/compare_groups.py         recovery measures and comparison of groups A, B and C
│   └── results/                      drift*/ (main, gated, frozen, fixed weights, triggered), selection/, comparison.csv, figures/
├── data/                             HDFS dataset (ignored by git, download from LogHub)
│   ├── .gitkeep
│   ├── HDFS.log
│   ├── anomaly_label.csv
│   └── .hf_cache/                    downloaded Sentence-BERT model (group B), created on first run
├── results/                          all outputs (tracked in git)
│   ├── counts.csv                    block x template count matrix, 575,061 rows (~71 MB)
│   ├── results_pca_q.json            PRIMARY result: PCA + Q-statistic
│   ├── results_v2.json               comparison detectors (Isolation Forest, PCA, supervised)
│   ├── results_v2_pca.json           PCA variants (normal-only, unsupervised percentiles)
│   ├── results.json                  first run: Isolation Forest, 80/20 split
│   ├── templates.csv                 the 46 Drain3 templates and their counts
│   ├── test_scores.csv               first run: anomaly score per test block
│   ├── v2_run.log                    run log of hdfs_baseline_v2.py
│   ├── drift/                        format-drift runs, main design (summary.csv + one JSON per scenario)
│   ├── drift_drop/                   format-drift runs, robustness check (unseen templates dropped)
│   └── figures/
│       ├── fig1_group_a_fpr_over_time.png   false-positive rate over time, no drift vs sudden vs gradual
│       └── fig2_unknown_vs_drop.png         unknown feature vs dropping unseen templates (gradual, medium)
└── src/
    ├── export_counts.py              step 1: HDFS.log -> results/counts.csv
    ├── hdfs_baseline_pca_q.py        step 2: PRIMARY detector, PCA + Q-statistic
    ├── hdfs_baseline_v2.py           comparison detectors and shared helpers
    ├── hdfs_baseline.py              first run (Drain3 + Isolation Forest); parser used by step 1
    ├── check_parser_leakage.py       leakage check across the train/test split
    ├── paraphrases.py                format-drift paraphrases of the 13 normal-event statements
    ├── check_paraphrases.py          magnitude, Drain3 reaction and coverage of the paraphrases
    └── run_drift.py                  group A: sudden / gradual / prevalence drift scenarios
```

---

## Setup (once)

1. Install **Docker Desktop**, **VS Code** and the VS Code extension **Dev Containers**.
2. In Docker Desktop, give Docker at least **8 GB of memory** (Settings → Resources).
3. Download HDFS_v1 from LogHub:
   https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1
4. Unzip it and copy into `data/`:
   - `HDFS.log` (main folder, about 1.5 GB)
   - `anomaly_label.csv` (inside the `preprocessed` folder)

---

## Running

### In VS Code (recommended)

Open the folder in VS Code, choose **Reopen in Container**, then run in the VS Code terminal:

```bash
# Step 1: parse the log into block count vectors (about 4-5 minutes)
python src/export_counts.py --log data/HDFS.log --labels data/anomaly_label.csv --out results/counts.csv

# Step 2: primary detector, PCA + Q-statistic (under a minute)
python src/hdfs_baseline_pca_q.py --counts results/counts.csv --labels data/anomaly_label.csv --out results/results_pca_q.json
```

Optional comparison runs:

```bash
# Isolation Forest, PCA variants and supervised reference models
python src/hdfs_baseline_v2.py --counts results/counts.csv --labels data/anomaly_label.csv --out results/results_v2.json

# First run: Drain3 + Isolation Forest directly from the raw log
python src/hdfs_baseline.py --log data/HDFS.log --labels data/anomaly_label.csv --out results
```

### With plain Docker

The image's default command runs the primary pipeline: it parses the log into `results/counts.csv`
(skipped if that file already exists), then runs PCA + Q-statistic.

```bash
docker build -t hdfs-baseline .
docker run --rm -v "$PWD/data:/workspace/data" -v "$PWD/results:/workspace/results" hdfs-baseline
```

To run any other script, add its command after the image name, for example:

```bash
docker run --rm -v "$PWD/data:/workspace/data" -v "$PWD/results:/workspace/results" hdfs-baseline \
  python src/hdfs_baseline_v2.py --counts results/counts.csv --labels data/anomaly_label.csv --out results/results_v2.json
```

To force a fresh parse, delete `results/counts.csv` first.

On Windows PowerShell, use `${PWD}` instead of `$PWD` and put each command on one line.

---

## Protocol and fixed settings

Keep these unchanged in the drift experiments so results stay comparable with this baseline.

| Step | Setting |
|---|---|
| Parsing | Drain3, similarity threshold 0.5, depth 4, max children 100; block IDs, IPs and numbers masked |
| Representation | one count vector per block over the 46 Drain3 templates |
| Order | blocks sorted by first appearance in the log |
| Split | chronological: train = first 60%, validation = next 20% (unused by the primary detector), test = final 20% |
| Detector | PCA on TF-IDF-weighted counts of all training blocks, components explaining 95% of variance (5 of 46 kept) |
| Score | squared prediction error (SPE) in the residual subspace |
| Threshold | Q-statistic (Jackson & Mudholkar, 1979), α = 0.001, from training data only (Q = 7.565) |
| Labels | used only to compute test metrics |
| Metrics | block-level precision, recall, F1, FPR = FP / (FP + TN), PR-AUC, ROC-AUC, bootstrap 95% CI |

---

## Outputs (`results/`)

| File | Contents |
|---|---|
| `counts.csv` | block × template count matrix (`BlockId`, `Label`, `E1`–`E46`), 575,061 rows |
| `results_pca_q.json` | primary result: settings, PCA details, Q threshold, test metrics, confidence intervals |
| `results_v2.json`, `results_v2_pca.json` | comparison detectors under the 60/20/20 split |
| `results.json`, `templates.csv`, `test_scores.csv` | first run (Isolation Forest, 80/20 split) |

---

## Known limitations

- HDFS is an easy dataset for count-based detectors; a high no-drift F1 confirms the setup, it is not a finding.
- The test set contains only 56 distinct count vectors, so confidence intervals are narrow partly because patterns repeat.
- One chronological split; the test period has a lower anomaly rate (1.46%) than training (3.23%).
- The 63 missed anomalies have count vectors close to normal blocks and cannot be separated by counts alone.
- The Q-statistic rule was adopted after percentile thresholds proved unstable, and fixed before its result was computed.

---

## Format-drift experiments (group A)

Paraphrases of the 13 normal-event logging statements are in `src/paraphrases.py`
(low / medium / high magnitude, parameters kept verbatim). Check them with:

```bash
python src/check_paraphrases.py --log data/HDFS.log --counts results/counts.csv --out results/drift/paraphrases_review.csv
```

Run the drift scenarios (the first run also builds the parser state at the start of the test period,
about 4 minutes; each scenario then takes about 1 minute):

```bash
# core: no drift + sudden and gradual drift at low, medium and high magnitude (7 runs)
python src/run_drift.py --log data/HDFS.log --labels data/anomaly_label.csv --counts results/counts.csv

# prevalence: 25% and 50% of statements reworded, medium magnitude, 3 random subsets each (12 runs)
python src/run_drift.py --log data/HDFS.log --labels data/anomaly_label.csv --counts results/counts.csv --scenarios prevalence
```

| Setting | Value |
|---|---|
| Model | PCA + Q-statistic fitted once on training blocks, frozen; unseen and new templates -> one UNKNOWN feature (main design) or dropped (`--unseen drop`, robustness check) |
| Parser | warmed up on the log before the test period, then online through the test period |
| Onset | 25% into the test period (share of test-period lines) |
| Sudden | every eligible line reworded from the onset |
| Gradual | probability of rewording rises linearly from 0 to 1 over the next 50% of the test period |
| Scope | only the 13 normal-event statements; anomaly-only messages and all parameters unchanged |

Robustness check (not the main design): lines with an unseen template are dropped instead of going
to the UNKNOWN feature. Results go to `results/drift_drop/`; the parser state is reused.

```bash
python src/run_drift.py --log data/HDFS.log --labels data/anomaly_label.csv --counts results/counts.csv --unseen drop
```

Outputs in `results/drift/`: one `<scenario>.json` per run (parser statistics, metrics overall, by phase,
by exposure and per window of 5,000 blocks) and `summary.csv` with one row per scenario. The `none`
scenario must reproduce the baseline (1,616 caught, 5 false alarms, 63 missed).

Phases: `before_onset` = blocks whose lines all precede the drift; `spanning_onset` = blocks that start
before and continue after it; `after_onset` (sudden) or `during_ramp` / `after_ramp` (gradual) = blocks
that start after it. Exposure: blocks with and without at least one reworded line.

### Group A drift results

| Scenario | F1 | False-positive rate after drift | PR-AUC |
|---|---|---|---|
| No drift | 0.979 | 0.00004 | 0.957 |
| Sudden, low / medium / high | 0.034 | 1.000 | 0.061–0.068 |
| Gradual, low / medium / high | 0.036–0.039 | 1.000 | 0.057–0.060 |

Magnitude makes no difference: one reworded line that Drain3 does not absorb pushes a block past the
threshold, and every normal block contains such lines. Drain3 absorbs part of the low-magnitude drift
(64% of reworded lines) and in one case merges two different events. Prevalence measured as a share of
statements is unreliable: the same 25% gives F1 0.87 or 0.03 depending on whether a frequent message
(allocateBlock) is included. The robustness check (`--unseen drop`) also ends with every normal block
flagged, but degrades more slowly and keeps a usable ranking (PR-AUC 0.58–0.78). Figures:
`results/figures/fig1_group_a_fpr_over_time.png`, `results/figures/fig2_unknown_vs_drop.png`.

---

## Group B: semantic representation, fixed detector

Group B lives in [`group_b/`](group_b/README.md) with its own code, results and README. It shares this
project's dataset, Docker image and group A's code, so the split, drift scenarios and metrics are identical.
Run it from this folder (the project root):

```bash
python group_b/src/run_drift_b.py --log data/HDFS.log --counts results/counts.csv
```

With plain Docker (PowerShell, one line), also mount group B's results folder:

```bash
docker run --rm -v "${PWD}/data:/workspace/data" -v "${PWD}/results:/workspace/results" -v "${PWD}/group_b/results:/workspace/group_b/results" hdfs-baseline python group_b/src/run_drift_b.py --log data/HDFS.log --counts results/counts.csv
```

## Group C: semantic representation, online unsupervised detector

Group C lives in [`group_c/`](group_c/README.md). It starts from group B's model and refits it, without
labels, on all training blocks plus the 100,000 most recent blocks (memory chosen on the validation period).
Three versions: the main design refits after every 5,000 completed blocks; a post-hoc comparison keeps group
B's message weights fixed; the follow-up design refits only when more than 15% of the last 5,000 blocks were
flagged (trigger chosen on the validation period). Run it from this folder after group B:

```bash
python group_c/src/select_memory.py --log data/HDFS.log --counts results/counts.csv
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --scenarios prevalence
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf fixed
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf fixed --scenarios prevalence
python group_c/src/select_trigger.py --log data/HDFS.log --counts results/counts.csv
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf cumulative --trigger 0.15
python group_c/src/run_drift_c.py --log data/HDFS.log --counts results/counts.csv --idf cumulative --trigger 0.15 --scenarios prevalence
python group_c/src/compare_groups.py
```

`compare_groups.py` needs matplotlib (`pip install matplotlib`) for figures 4 and 5.

With plain Docker, also mount `group_b/results` and `group_c/results` as for group B.

---

## References

- He, P., Zhu, J., Zheng, Z., & Lyu, M. R. (2017). Drain: An online log parsing approach with fixed depth tree. *IEEE ICWS 2017*. https://doi.org/10.1109/ICWS.2017.13
- Jackson, J. E., & Mudholkar, G. S. (1979). Control procedures for residuals associated with principal component analysis. *Technometrics*, 21(3), 341–349.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *IEEE ICDM 2008*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*. https://doi.org/10.18653/v1/D19-1410
- Xu, W., Huang, L., Fox, A., Patterson, D., & Jordan, M. I. (2009). Detecting large-scale system problems by mining console logs. *ACM SOSP 2009*.
- Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2023). Loghub: A large collection of system log datasets for AI-driven log analytics. *IEEE ISSRE 2023*. https://arxiv.org/abs/2008.06448
