"""Check submission completeness and hashes without installing ML packages."""

import argparse
import ast
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dlc.artifacts import FIGURES, digest, inspect_run, proof_matches, read_json, resolve_run
from scripts.build_report import pdf_is_current

PROJECT_FILES = (
    ".gitattributes", "README.md", "requirements.txt", "run.py",
    "config/config.json", "config/requirements-review.txt", "config/requirements-build.txt",
    "notebooks/Assignment1_Submission.ipynb", "notebooks/Assignment1_Colab.ipynb",
    "reports/Assignment1_Report.md", "reports/Assignment1_Report.pdf",
    "reports/aitu_logo_mono.png", "reports/SUBMISSION_STATUS.json",
    "examples/flows.csv", "examples/flows_expected.csv",
    "scripts/build_report.py", "scripts/check_submission.py", "scripts/package.py",
    "scripts/prepare_submission.py", "scripts/check_pipeline.py",
)


def project_hashes(project):
    return {name: digest(Path(project) / name) for name in PROJECT_FILES
            if name != "reports/SUBMISSION_STATUS.json" and (Path(project) / name).is_file()}


def source_text(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def notebook_problems(path, project, run=None):
    problems = []
    try:
        notebook = read_json(path)
        cells = notebook["cells"]
        if notebook.get("nbformat") != 4 or not isinstance(cells, list) or not cells:
            raise ValueError("Notebook must be a nonempty nbformat-4 document.")
        ids = [cell.get("id") for cell in cells]
        if None in ids or len(ids) != len(set(ids)):
            problems.append(f"Invalid or repeated notebook cell IDs: {path.name}")
        figures = set()
        for index, cell in enumerate(cells):
            source = source_text(cell)
            if cell["cell_type"] == "code":
                ast.parse(source, filename=f"{path.name}:cell {index}")
                if any(output.get("output_type") == "error" for output in cell.get("outputs", [])):
                    problems.append(f"Saved error output: {path.name}, cell {index}")
            elif cell["cell_type"] != "markdown":
                raise ValueError(f"Unsupported cell type in {path.name}, cell {index}")
            for name in re.findall(r"attachment:([^\s)\"<>]+)", source):
                attachment = cell.get("attachments", {}).get(name, {})
                encoded = attachment.get("image/png")
                if encoded is None:
                    problems.append(f"Missing PNG attachment: {path.name}, cell {index}, {name}")
                    continue
                data = base64.b64decode("".join(encoded) if isinstance(encoded, list) else encoded, validate=True)
                if name == "aitu_logo_mono.png":
                    expected = Path(project) / "reports" / name
                elif run is not None and name in {value + ".png" for value in FIGURES}:
                    expected = Path(run) / "figures" / name
                    figures.add(name)
                else:
                    expected = None
                if expected is not None and (not expected.is_file() or data != expected.read_bytes()):
                    problems.append(f"Notebook image differs from its source: {path.name}/{name}")
        if path.name == "Assignment1_Submission.ipynb" and run is not None:
            if notebook.get("metadata", {}).get("submission_run_id") != Path(run).name:
                problems.append("Submission notebook describes a different run.")
            missing = {value + ".png" for value in FIGURES} - figures
            if missing:
                problems.append("Submission notebook lacks figures: " + ", ".join(sorted(missing)))
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        problems.append(f"Invalid notebook {path.name}: {error}")
    return problems


def delivery_problems(project, run=None, check_status=True):
    project = Path(project)
    problems = [f"Missing project file: {name}" for name in PROJECT_FILES
                if not (project / name).is_file()
                and (check_status or name != "reports/SUBMISSION_STATUS.json")]
    for name in ("Assignment1_Submission.ipynb", "Assignment1_Colab.ipynb"):
        path = project / "notebooks" / name
        if path.is_file():
            problems.extend(notebook_problems(path, project, run))
    try:
        if not pdf_is_current(project):
            problems.append("PDF is missing, invalid or stale. Run python scripts/build_report.py.")
    except (OSError, ValueError) as error:
        problems.append(f"Could not verify report source: {error}")
    for path in project.rglob("*.md"):
        relative = path.relative_to(project)
        if any(part in {"artifacts", "data", "results", "review", "dist", ".venv"} for part in relative.parts):
            continue
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"!?\[[^]]*\]\(([^)\n]+)\)", text):
            target = match[1].strip().strip("<>").split("#")[0]
            if not target or re.match(r"[a-zA-Z]+:", target):
                continue
            if not (path.parent / unquote(target)).exists():
                line = text[:match.start()].count("\n") + 1
                problems.append(f"Broken local link: {relative.as_posix()}:{line}: {target}")
    if check_status:
        try:
            status = read_json(project / "reports/SUBMISSION_STATUS.json")
            if status.get("delivery_hashes") != project_hashes(project):
                problems.append("Delivery files changed since packaging. Run python scripts/prepare_submission.py.")
            if status.get("ready") is not True or (run is not None and status.get("run_id") != Path(run).name):
                problems.append("Submission status is missing or describes a different run.")
        except (OSError, ValueError) as error:
            problems.append(f"Invalid submission status: {error}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = None
    try:
        run = resolve_run(args.run)
        result = inspect_run(run)
        proof = run / "reproduction/verification.json"
        if not proof.is_file() or not proof_matches(run, read_json(proof)):
            result["problems"].append("Missing or outdated saved-model reproduction verification.")
    except (OSError, ValueError, KeyError) as error:
        result = {"ready": False, "problems": [str(error)]}
    result["problems"].extend(delivery_problems(ROOT, run))
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if any(part in {".venv", "data", "results", "review", "__pycache__"} for part in relative.parts):
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(relative))
        except (OSError, SyntaxError) as error:
            result["problems"].append(str(error))
    candidates = [p for p in (ROOT / "artifacts").rglob("*") if p.is_file()
                  and "__pycache__" not in p.parts]
    for path in candidates:
        if path.stat().st_size > 50 * 1024 * 1024:
            result["problems"].append(f"File exceeds the project's 50 MiB limit: {path.relative_to(ROOT)}")
    try:
        ignored = subprocess.run(["git", "check-ignore", "--stdin"], cwd=ROOT,
            input="\n".join(p.relative_to(ROOT).as_posix() for p in candidates) + "\n",
            text=True, capture_output=True)
        if ignored.returncode == 0:
            result["problems"].append("Required artifacts are ignored by Git: " + ignored.stdout.strip())
        elif ignored.returncode not in (1, 128):
            result["problems"].append("Could not check Git ignore rules: " + ignored.stderr.strip())
    except FileNotFoundError:
        pass  # ZIP recipients do not need Git installed to verify the bundle.
    result["ready"] = not result["problems"]
    result["project_files"] = len(PROJECT_FILES)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ready"] else 1)


if __name__ == "__main__":
    main()
