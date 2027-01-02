"""Build and optionally execute the continuation notebook using real saved artifacts."""
from pathlib import Path
import argparse
import os
import tempfile

import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]


def build():
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    md('''# Continuous authentication: CNN, uncertainty and decisions

**Team:** Ramazan Ersainov and Mansur Rashid.

We continue the original Midterm experiment on the same frozen Balabit cohort. We compare the original Logistic Regression and MLP, an MLP with external-validation stopping, and a temporal CNN with deterministic or 20-pass MC Dropout inference. The positive class is an impostor claim. PR-AUC means average precision (AP).

This is an exploratory continuation: we had already observed the primary test before this stage. We selected checkpoints, probability thresholds and uncertainty limits using train/validation only. No independent confirmatory holdout or real participant handover result is claimed.

This notebook executes checks, loads actual outputs and renders figures. It deliberately does not retrain or overwrite an inspected run. Training is implemented once in `research.extension`; use a complete copy of this project in a fresh results directory to repeat training.''')
    code('''from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = next((p for p in [Path.cwd(), Path.cwd().parent] if (p / 'research' / 'extension.py').is_file()), None)
if ROOT is None:
    raise FileNotFoundError('Run from the repository root or notebooks directory.')
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'results' / 'extension_v1'
if not (OUT / 'COMPLETE.json').is_file():
    raise FileNotFoundError('Train real Balabit models with python -m research.extension first.')
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False})
print('Source: actual Balabit recordings. Browser automation is excluded from all training and reported metrics.')
display(pd.Series(json.loads((OUT / 'environment.json').read_text()), name='Measured training environment'))''')
    md('''## Frozen data and leakage controls

The 65 known-owner training recordings produce 17,438 non-overlapping 128-event windows. Each window has a genuine claim and one simulated different-account claim. Both stay in the same source-session partition. Official challenge test recordings and public labels are unused.

The checks below compare the protected Midterm files byte for byte, verify all 65 raw-source hashes and the frozen memberships, reconstruct train-only CNN normalization, recalculate thresholds from validation predictions, recalculate all pooled and per-account test metrics, check checkpoint histories, and reconstruct every saved policy decision. An error stops execution.''')
    code('''from tools.verify_extension import verify
verification = verify(ROOT)
assert verification['passed']
display(pd.Series(verification, name='Verification'))
rows = pd.read_csv(ROOT / 'results' / 'midterm' / 'split_rows.csv')
display(rows.groupby('split').agg(source_sessions=('session', 'nunique'), source_windows=('window_id', 'nunique'), claim_rows=('row_id', 'size')))
assert rows.groupby('session').split.nunique().eq(1).all()''')
    md('''## Inputs and validation-only checkpoint selection

The CNN uses signed log x/y displacement, log(1 + inter-event milliseconds), and press/release indicators. Channel normalization fits unique train source windows, without double-counting the two claims. The model has convolution widths 16/32, kernels 7/5, dropout 0.2, average pooling and a 16-unit head. Ten account-specific CNNs use Adam, a 40-epoch cap and patience 7 on external validation BCE.

The additional 64/32 MLP uses training-only standardization, a 300-epoch cap and patience 20 on external validation log-loss. Checkpoint improvement is at least 0.0001. Original Midterm artifacts are reused unchanged. A cap is a training budget, not proof of convergence.''')
    code('''display(pd.Series(json.loads((OUT / 'normalization.json').read_text()), name='Train-only sequence normalization'))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for kind, ax in zip(['mlp', 'cnn'], axes):
    diagnostics = pd.read_csv(OUT / f'{kind}_training_diagnostics.csv')
    curves = pd.read_csv(OUT / f'{kind}_learning_curves.csv')
    display(diagnostics)
    account = sorted(curves.claim.unique())[0]
    example = curves.loc[curves.claim == account]
    ax.plot(example.epoch, example.train_loss, label='Train')
    ax.plot(example.epoch, example.validation_loss, label='Validation')
    epoch = int(diagnostics.loc[diagnostics.claim == account, 'best_epoch'].iloc[0])
    ax.axvline(epoch, color='black', linestyle=':', label='Saved epoch')
    ax.set(title=f'{kind.upper()} / {account} (first sorted account)', xlabel='Epoch', ylabel='Loss')
    ax.legend()
fig.tight_layout()
plt.show()''')
    md('''## Window classification and operating points

We report two separately named operating points: a pooled threshold maximizing validation F1, and per-account thresholds with empirical validation genuine-window FPR at most 5%. The second does not guarantee 5% test FPR. Test accounts can shift from validation.

Training time is CPU wall time for all ten account models. The same CNN training time appears twice because both inference methods share the same weights; do not add it twice. Reused baseline training is blank here and remains available in the original Midterm. Extension inference is one full-batch scoring measurement per 1,000 claim windows, excluding raw feature extraction; it differs from the original warmed median-of-three benchmark. These times are throughput, not online detection delay.''')
    code('''comparison = pd.read_csv(OUT / 'model_comparison.csv')
columns = ['model', 'operating_point', 'pr_auc_ap', 'f1', 'precision', 'recall', 'fpr', 'train_seconds', 'inference_seconds_per_1000']
display(comparison[columns].round(6))
timing = comparison.query("operating_point == 'validation_f1'").set_index('model').inference_seconds_per_1000
print('MC / deterministic CNN inference cost:', round(timing['cnn_mc'] / timing['cnn_deterministic'], 2))''')
    code('''accounts = pd.read_csv(OUT / 'per_account_metrics.csv')
display(pd.read_csv(OUT / 'macro_metrics.csv').round(5))
table = accounts.query("operating_point == 'validation_f1'").pivot(index='claim', columns='model', values='pr_auc_ap')
ax = table.plot.bar(figsize=(11, 4), ylim=(0, 1), width=.8)
ax.set(xlabel='Claimed account', ylabel='AP', title='Per-account test AP (all ten accounts)')
ax.legend(loc='lower right', fontsize=8)
plt.tight_layout()
plt.show()''')
    md('''## Session-cluster uncertainty in the estimates

We bootstrap whole test source sessions, keeping paired claims and all windows together: 300 replicates, seed 42. The same sampled sessions are used for each model, so the AP differences are paired. These intervals describe this small fixed cohort, with ten test source sessions. They do not establish unseen-user performance or remove the exploratory test-reuse limitation.''')
    code('''intervals = pd.read_csv(OUT / 'session_bootstrap_intervals.csv')
differences = pd.read_csv(OUT / 'paired_session_bootstrap_differences.csv')
display(intervals.round(6))
display(differences.round(6))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].errorbar(intervals.estimate, np.arange(len(intervals)),
                xerr=np.vstack([intervals.estimate-intervals.lower_95, intervals.upper_95-intervals.estimate]), fmt='o', capsize=3)
axes[0].set(yticks=np.arange(len(intervals)), yticklabels=intervals.model, xlabel='Test AP', title='Whole-session bootstrap intervals')
labels = differences.model_a + ' - ' + differences.model_b
axes[1].errorbar(differences.ap_difference_a_minus_b, np.arange(len(differences)),
                xerr=np.vstack([differences.ap_difference_a_minus_b-differences.lower_95, differences.upper_95-differences.ap_difference_a_minus_b]), fmt='o', capsize=3)
axes[1].axvline(0, color='gray', linestyle=':')
axes[1].set(yticks=np.arange(len(differences)), yticklabels=labels, xlabel='Paired AP difference', title='Exploratory model differences')
fig.tight_layout()
plt.show()''')
    md('''## Predictive uncertainty and selective risk

MC Dropout keeps weights fixed and enables only dropout for 20 stochastic passes. Predictive entropy is H(mean probability); mutual information is H(mean probability) minus mean H(pass probability). High entropy and dropout disagreement are different signals.

The risk curves below use the per-account FPR operating point and reject the most uncertain windows offline. This is diagnostic selective classification, not a complete online policy. Tied uncertainty values stay together; constant uncertainty has only full coverage and cannot create a rejection ranking. Error-detection ROC-AUC below 0.5 means that the chosen uncertainty signal ranks errors poorly in this cohort.''')
    code('''risk = pd.read_csv(OUT / 'risk_coverage.csv')
display(pd.read_csv(OUT / 'uncertainty_error_association.csv').round(5))
mc = pd.read_csv(OUT / 'cnn_mc_test_predictions.csv')
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for name, group in risk.query("model == 'cnn_mc'").groupby('uncertainty'):
    group = group.sort_values('coverage')
    axes[0].plot(group.coverage, group.accepted_error_rate, marker='o', label=name)
axes[0].set(xlabel='Accepted fraction', ylabel='Accepted-window error rate', title='MC selective risk (ties kept together)')
axes[0].legend(fontsize=8)
for wrong, label in [(False, 'Correct'), (True, 'Error')]:
    subset = mc.loc[(mc.prediction_fpr05 != mc.label) == wrong]
    axes[1].hist(subset.mutual_information, bins=25, alpha=.5, density=True, label=label)
axes[1].set(xlabel='Mutual information (nats)', ylabel='Density', title='MC disagreement and errors')
axes[1].legend()
fig.tight_layout()
plt.show()''')
    md('''## Continuous decisions and the timer correction

Three confident mismatch observations trigger a latched Reauthenticate. Confident genuine evidence clears the mismatch streak; uncertain evidence pauses it. MI above the account's genuine-validation 90th percentile requests more data, bounded by three uncertain windows or 30 observed seconds after the first uncertain decision. With no fresh evidence, the engine returns Collect more data rather than a new Allow.

An implementation bug was found after initial replay inspection: the first version started the uncertainty timer at the beginning of an already collected window. A long window could therefore trigger immediate reauthentication at its first uncertain decision. Version `v2_decision_time` starts the timer when uncertainty first becomes known. We keep original v1 replay CSVs and corrected v2 CSVs separately. The correction changes policy semantics, not model weights, score thresholds or splits. Both analyses remain exploratory.

For each model and partition, we construct ten genuine episodes, ten other-user claims and ten splices (ten owner windows plus twenty other-user windows). Only one source session per owner is used in each partition, with a fixed cyclic next-owner pairing. A request before the synthetic splice boundary is premature, not a successful detection. Time sums recorded within-window durations and removes gaps. These are constructed replay episodes, not measured browser handovers. Median delay is conditional on detected episodes.''')
    code('''policy = pd.read_csv(OUT / 'policy_v2' / 'policy_comparison.csv')
display(policy.round(4))
display(pd.Series(json.loads((OUT / 'policy_v2' / 'deployment.json').read_text()), name='Local default selection'))
test = policy.query("partition == 'test'").set_index('model')
ax = test[['false_request_episode_rate', 'takeover_detection_rate']].plot.bar(figsize=(10, 3.8), ylim=(0, 1.05))
ax.set(ylabel='Episode fraction', xlabel='', title='Constructed test replays: ten genuine and ten spliced episodes per model')
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()''')
    code('''traces = pd.read_csv(OUT / 'policy_v2' / 'policy_traces.csv')
claim = sorted(traces.claim.unique())[0]
fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
calibration = json.loads((OUT / 'calibration.json').read_text())
for model, ax in zip(['cnn_deterministic', 'cnn_mc'], axes):
    example = traces.loc[(traces.partition == 'test') & (traces.claim == claim) & (traces.model == model) & (traces.scenario == 'takeover')]
    colors = example.decision.map({'Allow': 'green', 'Collect more data': 'orange', 'Reauthenticate': 'red'})
    ax.plot(example.window + 1, example.score, color='steelblue', alpha=.6)
    ax.scatter(example.window + 1, example.score, c=colors, s=18)
    ax.axhline(calibration[model]['per_account_fpr05'][claim], color='black', linestyle=':')
    ax.axvline(10.5, color='red', linestyle='--')
    ax.set(title=f'{model} / {claim} (first sorted account)', ylabel='Impostor score', ylim=(-.03, 1.03))
axes[-1].set_xlabel('Replay window (constructed change after window 10)')
fig.tight_layout()
plt.show()
print('Green = Allow, orange = Collect more data, red = Reauthenticate. No real handover timestamp is measured.')''')
    md('''## Findings and limits

The MC CNN has slightly higher pooled AP than the original MLP and deterministic CNN, but this small gain does not establish a practical authentication benefit. With corrected policy v2, MC triggers false requests in 3/10 genuine test replays, compared with 1/10 for deterministic CNN. Both detect 9/10 constructed takeovers; 1/10 splice episodes is interrupted prematurely. The uncertainty hypothesis is not supported by this policy experiment.

The application default is deterministic CNN, selected from validation replay metrics with a deterministic tie preference. This is an operational exploratory choice, not an independent model-selection study. We do not retune a policy using the test failures. The next stage needs consented browser enrollment, participant/session grouping, separately held-out handovers, real wall-clock latency and device-change analysis. The current reference accounts belong to Balabit, not the person using the browser.

The original Midterm report, slides, ZIP, notebook and numerical outputs are preserved. Actual AI use includes code, tests, analysis, documentation and notebook construction, not only proofreading. Individual human task allocation has not been verified and is not invented. See `docs/EXTENSION_AI_USE.md` and `docs/EXTENSION_REPRODUCIBILITY.md`.''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Mouse Authentication (.venv)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.13'}})
    nbf.validate(notebook)
    return notebook


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    destination=ROOT/'notebooks/Research_extension.ipynb';notebook=build()
    if args.execute:
        from nbclient import NotebookClient
        # Restrict Jupyter's writable runtime/config directories to a temporary
        # location instead of relying on a user-profile installation.
        temporary=Path(tempfile.mkdtemp(prefix='mouse-auth-extension-'))
        os.environ['JUPYTER_CONFIG_DIR']=str(temporary/'config')
        os.environ['JUPYTER_RUNTIME_DIR']=str(temporary/'runtime')
        os.environ['IPYTHONDIR']=str(temporary/'ipython')
        notebook=NotebookClient(notebook,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbf.write(notebook,destination)
    if args.execute:
        from nbconvert import HTMLExporter
        output=ROOT/'output/research_extension';output.mkdir(exist_ok=True)
        html,_=HTMLExporter().from_notebook_node(notebook)
        (output/'Research_extension.html').write_text(html,encoding='utf-8')
    print(f'{destination}: executed={args.execute}, code cells={sum(c.cell_type=="code" for c in notebook.cells)}')


if __name__=='__main__':main()
