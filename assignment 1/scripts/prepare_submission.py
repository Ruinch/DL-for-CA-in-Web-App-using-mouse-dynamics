"""Publish a complete local review bundle and ZIP. This never uses Git or deploys."""

import argparse
import base64
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dlc.artifacts import FIGURES, REVIEW_FILES, digest, inspect_run, proof_matches, read_json, resolve_run, write_manifest


def cell(kind, source, outputs=None):
    result = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        result.update(execution_count=None, outputs=outputs or [])
    return result


def table_output(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    rendered = "<table><thead><tr>" + "".join("<th>" + html.escape(value) + "</th>" for value in rows[0])
    rendered += "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + html.escape(value) + "</td>" for value in row) + "</tr>" for row in rows[1:]) + "</tbody></table>"
    return {"output_type": "display_data", "metadata": {},
            "data": {"text/html": rendered, "text/plain": path.read_text(encoding="utf-8")}}


def build_review_notebook(run):
    relative = run.relative_to(ROOT).as_posix()
    cells = [cell("markdown", "# Assignment 1: saved experiment review\n\n"
        f"Run `{run.name}`. This review notebook was generated from the original saved artifacts. "
        "Its embedded tables and figures are recorded experimental results, not a new training execution log. "
        "Code execution counts are unset so each review cell can be rerun. "
        "Use `Assignment1_Colab.ipynb` for training from scratch.\n\n"
        "The full CSV files, all nine fitted models, preprocessing, thresholds, split manifest, "
        "recorded environment and verified historical source code are included in `artifacts/`.\n"),
        cell("code", "from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\n"
             "project = Path.cwd()\nif not (project / 'artifacts').exists():\n    project = project.parent\n"
             f"run = project / '{relative}'\nassert run.is_dir(), 'Open this notebook from the assignment1 project.'\n"),
        cell("markdown", (run / "report.md").read_text(encoding="utf-8"))]
    for name in ("benchmark_summary.csv", "metrics_by_seed.csv", "error_cases.csv", "error_case_features.csv"):
        cells.append(cell("code", f"display(pd.read_csv(run / '{name}'))\n", [table_output(run / name)]))
    for name in FIGURES:
        path = run / "figures" / f"{name}.png"
        cells.append(cell("code", f"display(Image(filename=str(run / 'figures/{name}.png')))\n", [
            {"output_type": "display_data", "metadata": {}, "data": {
                "image/png": base64.b64encode(path.read_bytes()).decode("ascii"), "text/plain": f"{name}.png"}}]))
    cells.extend([cell("markdown", (run / "error_analysis.md").read_text(encoding="utf-8")),
        cell("markdown", "## Verify the fitted checkpoints\n\nThe following command loads every submitted model, "
             "recomputes Validation and Test predictions on CPU, checks selected thresholds, "
             "and compares Test metrics and all stress slices with the recorded CSV. It does not train.\n"),
        cell("code", "import subprocess, sys\nsubprocess.run([sys.executable, str(project / 'run.py'), 'verify'], cwd=project, check=True)\n"),
        cell("markdown", "## Example predictions\n\n`examples/flows.csv` contains actual held-out flow statistics. "
             "`examples/flows_expected.csv` records their original source rows and labels.\n"),
        cell("code", "subprocess.run([sys.executable, str(project / 'run.py'), 'predict', '--input', 'examples/flows.csv', '--output', 'review/example_predictions.csv'], cwd=project, check=True)\ndisplay(pd.read_csv(project / 'review/example_predictions.csv'))\n")])
    for index, item in enumerate(cells):
        item["id"] = f"review-{index:02d}"
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = ROOT / "notebooks" / "Assignment1_Review.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed run; defaults to artifacts/current.json.")
    args = parser.parse_args()
    source = resolve_run(args.run)
    target = ROOT / "artifacts" / "runs" / source.name
    if source.resolve() != target.resolve():
        # Checkpoints and recorded source are retained; large training intermediates are reproducible.
        excluded = {"train.npz", "train_flows.pkl", "validation_flows.pkl", "test_flows.pkl", "artifact_manifest.json"}
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            if not path.is_file() or path.name in excluded or any(part in {"tuning", "__pycache__"} for part in relative.parts):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and digest(destination) != digest(path):
                raise ValueError(f"Refusing to overwrite a different submitted artifact: {destination}")
            if not destination.exists():
                shutil.copy2(path, destination)
    status = inspect_run(target, require_manifest=False)
    missing_inputs = [name for name in REVIEW_FILES if not (target / name).is_file()]
    if missing_inputs:
        raise ValueError("Missing review inputs. Run: python run.py review-data --download --run " + str(target))
    if not status["ready"]:
        raise ValueError("\n".join(status["problems"]))
    (ROOT / "artifacts/current.json").write_text(json.dumps({"run_id": target.name}, indent=2) + "\n", encoding="utf-8")
    write_manifest(target)
    proof_path = ROOT / "review" / target.name / "verification.json"
    stored_proof = target / "reproduction" / "verification.json"
    if proof_path.exists() and proof_matches(target, read_json(proof_path)):
        proof_source = proof_path.parent
    elif stored_proof.exists() and proof_matches(target, read_json(stored_proof)):
        proof_source = stored_proof.parent
    else:
        subprocess.run([sys.executable, "-u", str(ROOT / "run.py"), "verify"], cwd=ROOT, check=True)
        proof_source = proof_path.parent
    destination = target / "reproduction"
    destination.mkdir(exist_ok=True)
    for name in ("verification.json", "checkpoint_checks.csv", "recomputed_metrics.csv"):
        if (proof_source / name).resolve() != (destination / name).resolve():
            shutil.copy2(proof_source / name, destination / name)
    write_manifest(target)
    build_review_notebook(target)
    status = inspect_run(target)
    status.update(reproduction_verified=proof_matches(target, read_json(destination / "verification.json")),
                  checked_utc=datetime.now(timezone.utc).isoformat())
    if not status["ready"] or not status["reproduction_verified"]:
        raise ValueError("Submission integrity or model reproduction checks failed.")
    (ROOT / "reports/SUBMISSION_STATUS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_submission.py")], cwd=ROOT, check=True)
    archive_path = ROOT / "dist/assignment1_submission.zip"
    archive_path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if not path.is_file() or any(part in {"data", "results", "review", "dist", ".venv", "__pycache__", ".ipynb_checkpoints"} for part in relative.parts):
                continue
            archive.write(path, Path("assignment1") / relative)
    print("Submission ready:", archive_path, archive_path.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
