"""Publish a complete local review bundle and ZIP. This never uses Git or deploys."""

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dlc.artifacts import REVIEW_FILES, digest, inspect_run, proof_matches, read_json, resolve_run, write_manifest
from scripts.build_report import build_report, pdf_is_current
from scripts.check_submission import delivery_problems, project_hashes

SETUP_SOURCE = '''from pathlib import Path
import json

project = None
for base in (Path.cwd(), *Path.cwd().parents):
    for candidate in (base, base / "assignment 1", base / "assignment1"):
        if (candidate / "run.py").is_file() and (candidate / "artifacts/current.json").is_file():
            project = candidate.resolve()
            break
    if project is not None:
        break
if project is None:
    raise FileNotFoundError("Open the project folder or extract the submission ZIP first.")
run_id = json.loads((project / "artifacts/current.json").read_text(encoding="utf-8"))["run_id"]
run = (project / "artifacts/runs" / run_id).resolve()
if run.parent != (project / "artifacts/runs").resolve() or not run.is_dir():
    raise ValueError("The submitted run pointer is invalid or the artifacts are missing.")
'''


def cell(kind, source):
    result = {"cell_type": kind, "metadata": {"submission_generated": True}, "source": source}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build_submission_notebook(run):
    path = ROOT / "notebooks/Assignment1_Submission.ipynb"
    notebook = read_json(path)
    cells = [item for item in notebook["cells"] if not item.get("metadata", {}).get("submission_generated")]
    report = (ROOT / "reports/Assignment1_Report.md").read_text(encoding="utf-8")
    if run.name not in report:
        raise ValueError("The report describes another run. Review and update both the report and submission notebook before packaging.")
    cover = cells[0]
    cover_source = "".join(cover["source"]) if isinstance(cover["source"], list) else cover["source"]
    if run.name not in cover_source:
        raise ValueError("The submission notebook describes another run. Update its analysis before packaging.")
    cover_source = re.sub(r"<p[^>]*>\s*<img[^>]*>\s*</p>",
                          "![Astana IT University](attachment:aitu_logo_mono.png)", cover_source, count=1)
    date = re.search(r"\*\*(\d{1,2} [A-Za-z]+ \d{4})\*\*", report)
    if date:
        cover_source = re.sub(r"\b\d{1,2} [A-Za-z]+ \d{4}\b", date[1], cover_source)
    cover["source"] = cover_source
    cover.setdefault("attachments", {})["aitu_logo_mono.png"] = {
        "image/png": base64.b64encode((ROOT / "reports/aitu_logo_mono.png").read_bytes()).decode("ascii")}
    setup = next(index for index, item in enumerate(cells) if item["cell_type"] == "code")
    cells[setup]["source"] = SETUP_SOURCE
    cells.insert(setup + 1, cell("code", "import pandas as pd\nfrom IPython.display import display\n"))
    cells.extend([
        cell("markdown", "## Reproduce the submitted predictions\n\nThis cell loads all nine fitted models on CPU and checks their Validation/Test predictions, thresholds and slice metrics. Install `config/requirements-review.txt` in this kernel before running the notebook.\n"),
        cell("code", "import subprocess, sys\nsubprocess.run([sys.executable, str(project / 'run.py'), 'verify', '--run', str(run)], cwd=project, check=True)\ndisplay(pd.read_csv(project / 'review' / run.name / 'checkpoint_checks.csv'))\n"),
        cell("markdown", "## Predict the example flows\n\nThe example contains real held-out flow statistics, including the discussed errors. The output uses the saved Logistic Regression model and threshold.\n"),
        cell("code", "subprocess.run([sys.executable, str(project / 'run.py'), 'predict', '--run', str(run), '--input', 'examples/flows.csv', '--output', 'review/example_predictions.csv'], cwd=project, check=True)\ndisplay(pd.read_csv(project / 'review/example_predictions.csv'))\n")])
    for index, item in enumerate(cells):
        item["id"] = f"submission-{index:02d}"
        if item["cell_type"] == "code":
            item.update(execution_count=None, outputs=[])
    notebook["cells"] = cells
    notebook["metadata"]["submission_run_id"] = run.name
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8", newline="\n")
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
    if not (target / "artifact_manifest.json").exists():
        write_manifest(target)
    status = inspect_run(target)
    missing_inputs = [name for name in REVIEW_FILES if not (target / name).is_file()]
    if missing_inputs:
        raise ValueError("Missing review inputs. Run: python run.py review-data --download --run " + str(target))
    if not status["ready"]:
        raise ValueError("\n".join(status["problems"]))
    (ROOT / "artifacts/current.json").write_text(json.dumps({"run_id": target.name}, indent=2) + "\n", encoding="utf-8", newline="\n")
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
    changed = False
    for name in ("verification.json", "checkpoint_checks.csv", "recomputed_metrics.csv"):
        if (proof_source / name).resolve() != (destination / name).resolve():
            shutil.copy2(proof_source / name, destination / name)
            changed = True
    if changed:
        write_manifest(target)
    if not pdf_is_current(ROOT):
        build_report(ROOT)
    build_submission_notebook(target)
    subprocess.run([sys.executable, str(ROOT / "scripts/package.py"), "--notebook-only"], cwd=ROOT, check=True)
    status = inspect_run(target)
    status["problems"].extend(delivery_problems(ROOT, target, check_status=False))
    status["ready"] = not status["problems"]
    status.update(reproduction_verified=proof_matches(target, read_json(destination / "verification.json")),
                  checked_utc=datetime.now(timezone.utc).isoformat(),
                  delivery_hashes=project_hashes(ROOT))
    if not status["ready"] or not status["reproduction_verified"]:
        raise ValueError("Submission integrity or model reproduction checks failed.")
    (ROOT / "reports/SUBMISSION_STATUS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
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
