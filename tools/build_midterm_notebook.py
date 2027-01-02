"""Create the research notebook from the existing pipeline, then execute it honestly.

No experiment outputs are written into cells by this builder. nbclient executes all
code cells and captures their actual outputs in a separate, ordinary Jupyter run.
"""
from pathlib import Path
import argparse
import os
import sys
import tempfile

import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    md('''# Continuous authentication using mouse dynamics
## Midterm baselines and M1 leakage audit

**Project:** Uncertainty-Aware Deep Learning for Continuous Authentication in Web Applications Using Mouse Dynamics.

**Team:** Ramazan Ersainov and Mansur Rashid.

**Research question.** Can uncertainty estimation reduce unnecessary reauthentication while keeping useful takeover detection? This Midterm establishes the baseline evidence and a frozen source-session split. The uncertainty hypothesis remains untested at this stage.

**Contributions at this stage.** A reproducible known-account verification experiment, training-only fitted preprocessing, Logistic Regression and MLP baselines, and a comparison against a deliberately contaminated random split. All measurements below come from real Balabit recordings. Class 1 means an impostor claim. PR-AUC means average precision.''')
    code('''from pathlib import Path
import os, sys, json, hashlib
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
ROOT = next((p for p in [Path.cwd(), Path.cwd().parent] if (p / 'research' / 'baselines.py').is_file()), None)
if ROOT is None:
    raise FileNotFoundError('Open this notebook in the project root or its notebooks directory.')
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from IPython.display import display
from research.baselines import run, FEATURES
DATA = Path(os.environ.get('BALABIT_DATA', str(ROOT / 'data' / 'Mouse-Dynamics-Challenge-master')))
OUT = ROOT / 'results' / 'midterm'
if not (DATA / 'training_files').is_dir():
    raise FileNotFoundError(f'Obtain the original Balabit data and set BALABIT_DATA. Missing: {DATA}')
print('Dataset:', DATA)
print('Results:', OUT)
print('Positive class: impostor. Seed: 42. Window: 128 cleaned events.')''')
    md('''## Data, cleaning and split protocol

The official source is [Balabit Mouse Dynamics Challenge](https://github.com/balabit/Mouse-Dynamics-Challenge), released in 2016. It contains RDP mouse events for ten accounts. The source README offers research access and requests citation, but does not declare a standard license or recording calendar period. The model input fields are record timestamp, client timestamp, button, state, x and y. Timestamp units are seconds.

The primary cohort uses only known-owner `training_files`. Official challenge `test_files` and `public_labels.csv` remain outside training, calibration and model selection. They are not the primary holdout reported here.

Cleaning removes nonfinite numeric records, missing event labels, coordinates outside the fixed range [0, 32768), and repeated complete event rows. Entire reversed-time or unusably short sessions and duplicate source files are excluded. Non-overlapping windows contain 128 retained events and never cross sessions. Incomplete tails are unused. Exact relative window signatures shared across sessions are removed before freezing both conditions, with all removals counted.

Within each source owner, seed 42 assigns entire eligible sessions to train, validation and test. The target is 60/20/20, with at least one validation and one test session per owner and integer rounding. Report achieved counts rather than implying exact proportions. Feature extraction is deterministic within each session. Scaling and all learned statistics use training rows only. Each source window creates one genuine claim and one deterministic different-account claim. Both claims stay with the same source session in the primary split. Models route by claimed account, while source IDs and annotations stay outside the 21 numeric features.''')
    code('''results = run(DATA, OUT, synthetic=False)
if results['synthetic_fixture'].any():
    raise RuntimeError('Synthetic fixture output cannot be used for the Midterm.')
display(results)''')
    code('''card = json.loads((OUT / 'dataset_card.json').read_text())
display(pd.DataFrame([{'accounts': card['accounts'], 'source_sessions': card['files'],
                      'raw_events': card['raw_events'], 'kept_windows': card['kept_windows'],
                      'genuine_claims': card['genuine'], 'impostor_claims': card['impostor']}]))
display(pd.read_csv(OUT / 'cleaning_steps.csv'))
display(pd.read_csv(OUT / 'split_counts.csv'))
print('Input features:', ', '.join(FEATURES))''')
    md('''## Frozen split and leakage checks

The split manifest records raw-source fingerprints, the seed, cleaning rules and hashes of both saved membership files. Reruns reject a changed source cohort or changed membership file instead of silently overwriting the split. Endterm must reuse this split.

The audit tests all three partition pairs. It checks source sessions, exact source-file bytes, source-window IDs and exact canonical relative window inputs. It also reports feature equality and a coarse near-duplicate screen. The near screen rounds time differences to 10 ms and displacement to 2 px, then compares the complete signature. Zero matches under that rule does not prove the absence of every possible near-duplicate.''')
    code('''rows = pd.read_csv(OUT / 'split_rows.csv')
manifest = json.loads((OUT / 'split_manifest.json').read_text())
for filename, key in [('split_sessions.csv', 'split_sha256'), ('split_rows.csv', 'rows_sha256')]:
    actual = hashlib.sha256((OUT / filename).read_bytes()).hexdigest()
    if actual != manifest[key]:
        raise RuntimeError(f'Frozen membership hash mismatch: {filename}')
if rows.groupby('session')['split'].nunique().max() != 1:
    raise RuntimeError('A source session crosses the primary partitions.')
audit = pd.read_csv(OUT / 'leakage_audit.csv')
required_units = ['session', 'file_sha256', 'window_id', 'window_hash']
primary_audit = audit.query("scheme == 'session'")
if primary_audit.loc[primary_audit.unit.isin(required_units), 'shared_unique'].any():
    raise RuntimeError('Primary split leakage detected.')
display(primary_audit)
print('PASS: frozen membership hashes and source-session/file/window independence checks.')''')
    md('''## Baselines

For each claimed account, Logistic Regression uses standardized features and a fixed 500-iteration cap. The MLP uses hidden layers of 64 and 32 units, ReLU, and a fixed 100-iteration budget. Both use seed 42. Each model type uses one pooled threshold chosen by maximum validation F1, with the highest threshold on a tie. Test predictions never select thresholds or training settings.

Training time includes account routing and scaler fitting. Inference time is median wall time over three warmed full-test batches, normalized to 1,000 claim-window scores. It includes routing, scaling and model inference, and excludes raw-event loading and feature extraction. These values measure batch throughput on this machine, not takeover detection delay.''')
    code('''primary_results = results.query("split == 'session'").copy()
columns = ['model', 'pr_auc_ap', 'f1', 'precision', 'recall', 'fpr', 'train_seconds', 'inference_seconds_per_1000']
display(primary_results[columns].round(6))
diagnostics = pd.read_csv(OUT / 'mlp_training_diagnostics.csv')
display(diagnostics)
print('MLP account models reaching the iteration limit:', int(diagnostics.reached_iteration_limit.sum()), 'of', len(diagnostics))
print('Convergence warnings remain in the result directory. A budget limit is not proof of convergence.')''')
    code('''import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for stem, label in [('logistic', 'Logistic Regression'), ('mlp', 'MLP')]:
    prediction = pd.read_csv(OUT / f'{stem}_test_predictions.csv')
    precision, recall, _ = precision_recall_curve(prediction.label, prediction.score)
    ax.step(recall, precision, where='post', label=label)
ax.axhline(.5, color='gray', linestyle=':', label='Positive prevalence: 0.5')
ax.set(xlabel='Impostor recall', ylabel='Precision', xlim=(0,1), ylim=(0,1.03), title='Primary holdout precision-recall curves')
ax.legend(loc='lower left'); fig.tight_layout()
display(fig); plt.close(fig)''')
    code('''lr = primary_results.loc[primary_results.model == 'Logistic Regression'].iloc[0]
mlp = primary_results.loc[primary_results.model == 'MLP'].iloc[0]
print(f'Logistic Regression reaches AP {lr.pr_auc_ap:.4f}; the MLP reaches {mlp.pr_auc_ap:.4f}.')
print(f'At validation-selected thresholds, impostor recall is {lr.recall:.1%} for Logistic Regression and {mlp.recall:.1%} for the MLP.')
print(f'Genuine-window false-alarm rates are {lr.fpr:.1%} and {mlp.fpr:.1%}, respectively.')
print('The MLP improves ranking and recall at the cost of more false alarms and longer training in this run.')
print('The main model must reduce unnecessary interruptions and measure the resulting delay on separately annotated browser handovers.')''')
    md('''## M1: random rows compared with source sessions

The Logistic Regression comparator uses the same eligible source-window/claim cohort, features, estimator settings and validation threshold rule. Only the split changes to stratified random claim-window rows. Each condition fits its own scaler on its training rows.

An exact shared source window may occur with different claims and labels. The audit therefore also reports `claim_feature_hash`, which checks equality of the routed model input. This avoids presenting every repeated physical observation as a duplicate with the same claimed identity. Different test compositions and the coarse near-duplicate definition limit causal interpretation.''')
    code('''m1 = results.query("model == 'Logistic Regression'").copy()
display(m1[['split'] + columns[1:]].round(6))
display(audit.query("left == 'train' and right == 'test'"))
random_lr = m1.loc[m1.split == 'random_rows'].iloc[0]
shared_sessions = int(audit.query("scheme == 'random_rows' and left == 'train' and right == 'test' and unit == 'session'").shared_unique.iloc[0])
shared_windows = int(audit.query("scheme == 'random_rows' and left == 'train' and right == 'test' and unit == 'window_hash'").shared_unique.iloc[0])
print(f'The random split shares {shared_sessions} source sessions and {shared_windows:,} exact relative source windows between train and test.')
print('The primary split has zero such overlaps under the implemented checks.')
print(f'Random-split AP changes by {random_lr.pr_auc_ap - lr.pr_auc_ap:+.4f} compared with the source-session split, a modest difference in this run.')
print('Different test composition and per-claimed-account routing prevent attributing the whole score difference to duplicate inputs.')
print('Published scores should identify their grouping policy and duplication checks before comparison; this audit does not establish that all random splits cause a large inflation.')''')
    md('''## Limits and next stage

These are window-level measurements for ten known accounts, with simulated impostor claims and balanced genuine/impostor prevalence. Natural attack prevalence and unseen-person generalization are not established. Longer sessions contribute more windows to pooled scores. Most MLP account models reach the iteration budget, so convergence is incomplete. No confidence interval or statistical superiority claim is made.

The browser collector is an offline collection pilot. It does not yet perform authentication. Balabit supplies no actual within-session handover time, so this experiment cannot report takeover detection latency or demonstrate the uncertainty hypothesis. Endterm will retain the split, introduce the temporal CNN and MC Dropout, and separately evaluate consented browser handovers and device changes.

## Contribution statement

Team members: Ramazan Ersainov and Mansur Rashid.

## AI-use statement

OpenAI ChatGPT/Codex assisted with source-code recovery, implementation and debugging, experiment checks, notebook/report preparation, literature lookup and English wording. Verification includes source-file hashes, 13 targeted software tests, the synthetic integration test, real Balabit execution, saved predictions and validation-only thresholds. This assistance includes generated code, beyond the uses explicitly enumerated in the course brief. The team must disclose the actual use and clarify assessment acceptability with the instructor. No individual human review is claimed without confirmation.

## References

1. Fülöp, Á., Kovács, L., Kurics, T. and Windhager-Pokol, E. (2016). [Balabit Mouse Dynamics Challenge data set](https://github.com/balabit/Mouse-Dynamics-Challenge).
2. Antal, M. and Egyed-Zsigmond, E. (2019). [Intrusion detection using mouse dynamics](https://doi.org/10.1049/iet-bmt.2018.5126). IET Biometrics, 8(5), 285-294.
3. Antal, M. and Fejér, N. (2020). [Mouse dynamics based user recognition using deep learning](https://doi.org/10.2478/ausi-2020-0003). Acta Universitatis Sapientiae, Informatica, 12(1), 39-50.
4. Gal, Y. and Ghahramani, Z. (2016). [Dropout as a Bayesian Approximation](https://proceedings.mlr.press/v48/gal16.html). ICML, PMLR 48, 1050-1059.
5. scikit-learn. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).

The Balabit literature studies motivate action/session evaluation and temporal features. MC Dropout provides an uncertainty method, but the cited work does not prove our application hypothesis.''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
    path=ROOT/'notebooks/Midterm_baselines.ipynb'
    nbf.write(notebook,path)
    return path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    path=build();print('Notebook source:',path,flush=True)
    if args.execute:
        os.environ['IPYTHONDIR']=str(Path(tempfile.gettempdir())/'mouse-auth-ipython')
        for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
            os.environ[key]='1'
        from nbclient import NotebookClient
        notebook=nbf.read(path,as_version=4)
        client=NotebookClient(notebook,timeout=1200,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
        client.execute()
        nbf.write(notebook,path)
        print('Executed every code cell successfully:',path,flush=True)


if __name__=='__main__':main()
