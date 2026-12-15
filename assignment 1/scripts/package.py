"""Build the Colab training notebook and a project ZIP using the standard library."""

import argparse
import ast
import json
from pathlib import Path
import textwrap
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "Assignment1_Colab.ipynb"
ARCHIVE_PATH = ROOT / "dist" / "assignment1_project.zip"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--notebook-only", action="store_true", help="Refresh the training notebook without creating a ZIP.")
args = parser.parse_args()
cells = []


def markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": textwrap.dedent(text).strip() + "\n"})


def code(text):
    source = textwrap.dedent(text).strip() + "\n"
    ast.parse(source)
    cells.append({"cell_type": "code", "execution_count": None,
                  "metadata": {}, "outputs": [], "source": source})


markdown("""
# Detecting network attacks with linear, tree and deep models

DLC Assignment 1 · CIC-IDS2017 · Binary BENIGN/ATTACK classification

We compare Logistic Regression, histogram gradient boosting and a residual MLP.
We use one connection-aware chronological split and one shared preprocessing pipeline.
The original attack subtype remains available for the audit and error analysis.

Run the cells in order. Upload `assignment1_project.zip` or `assignment1_submission.zip` when the first cell asks for it.
You can also upload the ZIP through Colab's Files panel before running the cells.
Select a free GPU runtime for the MLP when available. CPU execution also works.
All tables and conclusions below are created from the current run.
The report in `reports/Assignment1_Report.md` discusses the completed experiment.
Setup and run commands are in `README.md`. All assignment materials are written in English.
""")
code("""
from pathlib import Path
import os
import zipfile
from google.colab import files

archive_path = next((Path('/content') / name for name in ('assignment1_project.zip', 'assignment1_submission.zip')
                     if (Path('/content') / name).exists()), Path('/content/assignment1_project.zip'))
if not archive_path.exists():
    uploaded = files.upload()
    project_archives = [name for name in uploaded if name.endswith('.zip')]
    if len(project_archives) != 1:
        raise ValueError('Upload exactly one project ZIP.')
    archive_path.write_bytes(uploaded[project_archives[0]])
    del uploaded
with zipfile.ZipFile(archive_path) as archive:
    for member in archive.infolist():
        destination = (Path('/content') / member.filename).resolve()
        if not destination.is_relative_to(Path('/content').resolve()):
            raise ValueError('Archive contains a path outside /content.')
    archive.extractall('/content')
os.chdir('/content/assignment1')
print('Working directory', Path.cwd())
""")
markdown("""
## Runtime and implementation checks

The tests use artificial examples to check connection grouping, train-only scaling,
threshold edge cases, CSV auditing and restoration of the best MLP checkpoint.
Their scores have no role in the dataset benchmark.
""")
code("""
import subprocess
import sys

def run_command(command):
    # Forward child output explicitly so Colab saves progress and tracebacks.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)

run_command([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'])
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
run_command([sys.executable, '-u', 'scripts/check_pipeline.py'])
""")
code("""
import json
import pandas as pd
from IPython.display import display, Markdown, Image

def stage(name):
    run_command([sys.executable, '-u', 'run.py', name])

def current_run():
    pointer = json.loads(Path('results/current.json').read_text())
    return Path('results') / pointer['run_id']

display(pd.DataFrame([json.loads(Path('config/config.json').read_text())]).T.rename(columns={0: 'value'}))
""")
markdown("""
## A. Data provenance, audit and independent partitions

We download the original GeneratedLabelledFlows archive through a pinned mirror.
The expected SHA-256 is taken from its published Git LFS record. The source URL,
archive digest and individual CSV digests are saved with the run.

Every CSV is audited. The training benchmark uses a reproducible 15% sample of whole
connection groups for the Colab compute budget. A group joins both directions of the
same endpoint pair and protocol within a capture date.

The CSV clocks mix formats. The filename establishes the capture date, and unmarked
hours 1–7 are interpreted as 13–19 under the documented daytime-capture assumption.
We retain the original timestamp and count repairs. This assumption limits precise
chronological claims and must be discussed in the defence.
""")
code("""
stage('download')
stage('prepare')
run = current_run()
audit = json.loads((run / 'data_audit.json').read_text())
split = json.loads((run / 'split_audit.json').read_text())
print('Full input shape', audit['raw_shape'])
print('Full labeled rows', audit['raw_labeled_rows'])
print('Sample rows', audit['sample_rows'])
print('Duplicate original records', audit['raw_duplicate_records'])
print('Timestamp repairs in sample', audit['timestamp_repairs_in_sample'])
display(pd.DataFrame({'full_archive': pd.Series(audit['raw_class_counts']),
                      'sample': pd.Series(audit['sample_class_counts'])}).fillna(0))
display(pd.read_csv(run / 'raw_column_audit.csv'))
display(pd.DataFrame(split['parts']).T)
display(pd.DataFrame(split['overlap_checks']).T)
display(pd.read_csv(run / 'class_distributions.csv'))
display(pd.read_csv(run / 'feature_decisions.csv'))
""")
markdown("""
The target split is 70/15/15 by flow count. Groups crossing a boundary are purged
and a 120-second embargo separates partitions. The displayed fractions are the
actual result after purging. A file may contribute disjoint time intervals to more
than one partition; connection groups and original records must have zero overlap.

Feature decisions, median imputation and StandardScaler are fitted on Train.
Identifiers, ports and timestamps remain in metadata. The three models receive
the same prepared numerical matrices. Near-constant features and strong univariate
associations are recorded for review.
""")
markdown("""
## B. Logistic Regression

This is the linear baseline. Balanced class weights change the training objective.
We tune L2 regularization through C on Validation AP. A smaller C applies stronger
regularization. We check convergence before accepting the fitted model.
""")
code("""
stage('logistic')
display(pd.DataFrame(json.loads((run / 'logistic/tuning.json').read_text())))
display(pd.read_csv(run / 'logistic/seed_42/coefficients.csv').sort_values('coefficient', key=abs, ascending=False).head(15))
""")
markdown("""
## B. Histogram gradient boosting

The ensemble can learn nonlinear feature interactions. We tune leaf complexity and
minimum leaf support on the same Validation set. Automatic internal validation is
disabled so it cannot silently replace our explicit split.
""")
code("""
stage('tree')
display(pd.DataFrame(json.loads((run / 'tree/tuning.json').read_text())))
""")
markdown("""
## C. Residual MLP

The custom PyTorch module has hidden widths 128, 128 and 64, GELU, LayerNorm,
Dropout and a residual connection. We train with AdamW and weighted binary
cross-entropy on logits. Validation AP controls early stopping, and the best
checkpoint is restored. Learning rate and weight decay are selected on Validation.

For each final seed, the decision threshold maximizes Validation recall subject
to FPR ≤ 1%. The score and the operational decision are distinct outputs. A score
after class-weighted training is not assumed to be a calibrated probability.
""")
code("""
stage('mlp')
display(pd.DataFrame(json.loads((run / 'mlp/tuning.json').read_text())))
display(pd.DataFrame([json.loads((run / f'mlp/seed_{seed}/complete.json').read_text())
                      for seed in [42, 1024, 2026]])[['seed', 'threshold', 'best_epoch', 'epochs_run', 'train_seconds', 'training_device', 'trainable_parameters']])
""")
markdown("""
## A. Additional diagnostic for timing shortcuts

We refit the selected logistic configuration without duration, IAT, active and
idle features, and compare it on Validation. This measures sensitivity to a
feature family. Its outcome alone does not establish a labeling shortcut.
The predeclared main feature set remains the basis of the model comparison.
""")
code("""
stage('ablation')
ablation = json.loads((run / 'timing_ablation.json').read_text())
display(pd.DataFrame({'all_features': ablation['reference_metrics'],
                      'without_timing_family': ablation['metrics']}))
""")
markdown("""
## D. Three-seed comparison, stress slice and observed errors

All configurations and thresholds have now been selected. We evaluate Test once
for the final comparison. AP is the primary PR summary, with trapezoidal PR-AUC
reported separately. We report mean ± sample standard deviation over seeds
42, 1024 and 2026. All inference timing uses CPU with the same thread budget.

The shifted slice contains finite packet rates above Train's 95th percentile.
Model weights and thresholds are fixed. Slice class support and attack prevalence
are reported alongside the metrics.
""")
code("""
stage('evaluate')
display(pd.read_csv(run / 'benchmark_summary.csv'))
display(pd.read_csv(run / 'metrics_by_seed.csv'))
display(pd.read_csv(run / 'subtype_detection.csv'))
display(Markdown((run / 'report.md').read_text()))
for image_path in sorted((run / 'figures').glob('*.png')):
    display(Image(filename=str(image_path)))
""")
code("""
display(pd.read_csv(run / 'error_cases.csv'))
display(pd.read_csv(run / 'error_case_features.csv'))
display(Markdown((run / 'error_analysis.md').read_text()))
""")
markdown("""
## Interpretation to prepare for the defence

Use the actual summary to identify the strongest ranking model and the best
operating-point trade-off. Discuss any drop in recall or increase in FPR on
the high-rate slice, with its prevalence and subtype support. Explain three
observed errors using their original feature values and model thresholds.

The coefficient contributions explain the logistic baseline. Median distances
describe geometry and do not reconstruct the MLP's decision rule. Rare subtypes,
clock repair, shared laboratory conditions and one fixed split limit conclusions.

AI assisted implementation and explanatory drafts. Check the experiment yourself
and record your verified contributions before submission. Sources and the full
disclosure are included in the project files.
""")
markdown("""
## Export the new experiment

The final cell exports the new run, its fitted models and review inputs.
Review the new results and update the report and submission notebook before using
`scripts/prepare_submission.py` to produce a new formal hand-in. The original
submitted experiment remains available under `artifacts/`.
""")
code("""
run_command([sys.executable, '-u', 'run.py', 'review-data', '--run', str(run)])
result_archive = Path('/content') / f'assignment1_results_{run.name}.zip'
with zipfile.ZipFile(result_archive, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(run.rglob('*')):
        if not path.is_file() or 'tuning' in path.parts:
            continue
        if path.name == 'train.npz' or path.name.endswith('_flows.pkl'):
            continue
        archive.write(path, Path('assignment1/results') / run.name / path.relative_to(run))
    archive.write('results/current.json', 'assignment1/results/current.json')
    for path in Path('examples').glob('*.csv'):
        archive.write(path, Path('assignment1') / path)
print('Saved', result_archive, 'bytes', result_archive.stat().st_size)
files.download(str(result_archive))
""")

for index, cell in enumerate(cells):
    cell["id"] = f"assignment1-{index:02d}"
notebook = {"cells": cells, "metadata": {"accelerator": "GPU",
    "colab": {"name": "Assignment1_Colab.ipynb", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.13"}}, "nbformat": 4, "nbformat_minor": 5}
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
if args.notebook_only:
    print("Created", NOTEBOOK_PATH)
    raise SystemExit(0)
ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ARCHIVE_PATH, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or path.suffix == ".zip":
            continue
        if any(part in {"data", "results", "review", "dist", "__pycache__", ".venv", ".ipynb_checkpoints"} for part in relative.parts):
            continue
        archive.write(path, Path("assignment1") / relative)
print("Created", NOTEBOOK_PATH)
print("Created", ARCHIVE_PATH, ARCHIVE_PATH.stat().st_size, "bytes")
