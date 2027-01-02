# Continuous authentication using mouse dynamics

**Research project:** Uncertainty-Aware Deep Learning for Continuous Authentication in Web Applications Using Mouse Dynamics.

**Team:** Ramazan Ersainov and Mansur Rashid.

We study whether mouse activity can detect a change of user after login, and whether model uncertainty can reduce unnecessary reauthentication. This repository contains the Midterm baseline experiment and its continuing CNN/MC Dropout research stage.

## Midterm files

The current submission edition is in **output/midterm_submission/**. Upload these four files separately:

1. [Midterm_Report.pdf](output/midterm_submission/Midterm_Report.pdf) - five-page report.
2. [Midterm_baseline.zip](output/midterm_submission/Midterm_baseline.zip) - executed notebook, source and frozen split files.
3. [Midterm_notebook.html](output/midterm_submission/Midterm_notebook.html) - the same notebook with visible outputs.
4. [Midterm_slides.pdf](output/midterm_submission/Midterm_slides.pdf) - five slides for the five-minute English presentation.

See the [submission guide and requirements](docs/MIDTERM_SUBMISSION.md), [presentation notes](docs/MIDTERM_DEFENSE.md) and [reproduction instructions](docs/REPRODUCIBILITY.md). The report discloses actual AI assistance. Individual human task allocation has not been verified, and the brief's limits on AI assistance require instructor clarification. These assessment items remain separate from technical checks.

## Baseline results

All values come from actual Balabit recordings. Class 1 means an impostor claim. PR-AUC is average precision. Each model selects its pooled threshold on validation F1 only.

| Model | PR-AUC | F1 | Precision | Recall | FPR | Train seconds | Inference seconds / 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9505 | 0.8653 | 0.8589 | 0.8717 | 0.1432 | 0.160 | 0.004076 |
| MLP | 0.9604 | 0.8689 | 0.8299 | 0.9118 | 0.1870 | 7.621 | 0.004368 |

MLP improves recall and raises genuine-window false alarms. Nine account fits reach the fixed 100-iteration cap. Timings describe warmed CPU batch throughput, including routing/scaling and excluding feature extraction. They do not measure takeover delay.

The M1 Logistic Regression comparator has AP 0.9530 under random rows, versus 0.9505 under the primary session split. Random train/test share all 65 source sessions and 4,191 relative source windows. The primary split has zero overlap under the implemented checks. The small AP gap also involves changed test composition and account routing.

## Data and frozen split

The official Balabit known-owner training cohort contains 65 sessions, ten accounts and 2,253,816 raw events. Cleaning leaves 17,438 non-overlapping 128-event windows. Each physical window produces a genuine claim and one simulated other-account claim, giving 34,876 claim rows. Both claims stay with their source session.

| Partition | Source sessions | Source windows | Claim rows |
| --- | ---: | ---: | ---: |
| Train | 45 | 11,965 | 23,930 |
| Validation | 10 | 2,729 | 5,458 |
| Test | 10 | 2,744 | 5,488 |

Official challenge test recordings and public labels remain unused. Preserve split_rows.csv, split_sessions.csv and split_manifest.json for Endterm. Source hashes and session/window leakage checks protect membership. This is verification of known accounts with simulated claims, not an unseen-person or actual-handover result.

## Continuing research

The continuation adds an externally validation-stopped MLP, a temporal CNN, 20-pass MC Dropout, account metrics, paired session bootstrap diagnostics and continuous decision policies. It reuses the primary split. Because the baseline test was already inspected, the continuation is exploratory.

| Model | Test AP | F1 | Genuine-window FPR |
| --- | ---: | ---: | ---: |
| MLP with external validation stopping | 0.9593 | 0.8697 | 0.1742 |
| CNN deterministic | 0.9639 | 0.8640 | 0.2132 |
| CNN with MC Dropout | 0.9645 | 0.8679 | 0.1975 |

These rows use each model's validation-F1 threshold. Separate per-account thresholds targeting empirical validation FPR <= 5% do not guarantee that FPR on test. Paired AP-difference intervals include zero. Corrected MC policy v2 interrupts 3/10 genuine test replays versus 1/10 for deterministic CNN, while both detect 9/10 constructed takeovers. The current policy does not support the convenience hypothesis. MC batch scoring costs about 23.2 times deterministic CNN scoring.

See [measured continuation findings](docs/RESEARCH_EXTENSION_RESULTS.md), the [executed continuation notebook](notebooks/Research_extension.ipynb), its [HTML export](output/research_extension/Research_extension.html) and [extension reproduction instructions](docs/EXTENSION_REPRODUCIBILITY.md).

## Local application

```powershell
.venv/Scripts/python -m uvicorn research.api:app --host 127.0.0.1 --port 8789
```

Open [Mouse Authentication Lab](http://127.0.0.1:8789/). It supports Balabit replay, consent-based browser collection, optional local model inference, decision reasons and separate JSON exports. Header links open the executed continuation notebook and its download. The service keeps session state in memory. Start the server before using these local URLs.

Balabit accounts are reference identities, not enrolled browser participants. Live browser-to-RDP predictions remain unvalidated domain transfer. The page does not enforce production authentication or prove that submitted events came from a human. Actual handover/device-change evaluation needs the [proposed consented browser study](docs/BROWSER_STUDY_PROTOCOL.md).

## Verify or rebuild documents

Use the project-specific environment. Baseline pins are in requirements.lock.txt; extension pins are in requirements-extension.lock.txt.

```powershell
.venv/Scripts/python tools/verify_midterm_submission.py
.venv/Scripts/python tools/verify_midterm.py
.venv/Scripts/python tools/verify_extension.py
```

To refresh the current four-file submission from recorded evidence:

```powershell
.venv/Scripts/python tools/build_midterm_materials.py
.venv/Scripts/python tools/package_midterm.py
.venv/Scripts/python tools/verify_midterm_submission.py
```

Document rendering and packaging do not train models. `output/midterm/` preserves the original snapshot. The current edition lives in `output/midterm_submission/`. Historical numerical results, executed notebooks and frozen memberships remain unchanged.

## Project layout

| Path | Purpose |
| --- | --- |
| research/baselines.py | Single preserved Midterm loader, features, baselines and M1 implementation |
| research/dataset.py, research/neural.py, research/extension.py | Exact sequence reconstruction and continuation training |
| research/uncertainty.py, research/decision.py | Calibration, uncertainty and bounded decision policies |
| research/inference.py, research/analysis.py, research/api.py | Replay, result analysis and local API |
| notebooks/ | Executed baseline and continuation notebooks |
| results/midterm/ | Frozen split, baseline models, predictions and cleaning/leakage audits |
| results/extension_v1/ | Continuation models and predictions, with corrected replay evidence in policy_v2/ |
| output/midterm_submission/ | Current four-file submission |
| docs/ | Protocols, findings, submission/defense and reproduction instructions |
| docs/continuation/ | Historical audit and machine verification records |
| web-demo/ | Consent-based research interface |

[Documentation index](docs/README.md). [Balabit source](https://github.com/balabit/Mouse-Dynamics-Challenge). [Literature and baseline protocol](docs/MIDTERM_PROTOCOL.md). [Actual AI use](docs/EXTENSION_AI_USE.md).

Work stays in the main project root. The unrelated Assignment 1 and Assignment 2 directories and Git are outside this workflow.
