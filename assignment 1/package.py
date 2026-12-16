"""Check the assignment files and create a submission ZIP."""

import argparse
import ast
import base64
import json
from pathlib import Path
import re
from urllib.parse import unquote
import zipfile

from dlc.artifacts import FIGURES, inspect_run, proof_matches, read_json

ROOT = Path(__file__).resolve().parent
EXCLUDED = {"data", "results", "review", "dist", ".venv", "__pycache__", ".ipynb_checkpoints"}
REQUIRED = (
    ".gitattributes", "README.md", "requirements.txt", "run.py", "package.py", "config/config.json",
    "notebooks/Assignment1_Submission.ipynb", "notebooks/Assignment1_Colab.ipynb",
    "reports/DLC_Assignment_1_Report.pdf", "examples/flows.csv", "examples/flows_expected.csv",
)
MODULES = (
    "__init__.py", "artifacts.py", "common.py", "data.py", "download.py", "evaluation.py",
    "metrics.py", "plots.py", "preprocessing.py", "replay.py", "review.py", "split.py",
    "training.py", "models/__init__.py", "models/logistic.py", "models/tree.py", "models/mlp.py",
)


def check(project=ROOT):
    project = Path(project).resolve()
    problems = []
    run = None
    try:
        pointer = read_json(project / "artifacts/current.json")["run_id"]
        run = (project / "artifacts/runs" / pointer).resolve()
        if run.parent != (project / "artifacts/runs").resolve():
            raise ValueError("Invalid submitted run pointer.")
        problems.extend(inspect_run(run)["problems"])
        if not proof_matches(run, read_json(run / "reproduction/verification.json")):
            problems.append("Saved-model verification does not match the submitted inputs.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        problems.append(str(error))
    required = REQUIRED + tuple("dlc/" + name for name in MODULES)
    problems.extend("Missing file: " + name for name in required if not (project / name).is_file())
    pdf = project / "reports/DLC_Assignment_1_Report.pdf"
    if pdf.is_file():
        data = pdf.read_bytes()
        if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
            problems.append("The report PDF is invalid or incomplete.")
    for name in ("Assignment1_Submission.ipynb", "Assignment1_Colab.ipynb"):
        path = project / "notebooks" / name
        if not path.is_file():
            continue
        try:
            notebook = read_json(path)
            cells = notebook["cells"]
            ids = [cell.get("id") for cell in cells]
            if notebook.get("nbformat") != 4 or not cells or None in ids or len(ids) != len(set(ids)):
                raise ValueError("Invalid notebook format or cell IDs.")
            figures = set()
            for index, cell in enumerate(cells):
                source = cell["source"]
                source = "".join(source) if isinstance(source, list) else source
                if cell["cell_type"] == "code":
                    ast.parse(source, filename=f"{name}:cell {index}")
                    if any(item.get("output_type") == "error" for item in cell.get("outputs", [])):
                        raise ValueError(f"Saved error output in cell {index}.")
                for image_name in re.findall(r"attachment:([^\s)\"<>]+)", source):
                    encoded = cell.get("attachments", {}).get(image_name, {}).get("image/png")
                    if encoded is None:
                        raise ValueError(f"Missing image attachment: {image_name}")
                    image = base64.b64decode("".join(encoded) if isinstance(encoded, list) else encoded, validate=True)
                    if not image.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError(f"Invalid PNG attachment: {image_name}")
                    if run is not None and image_name in {value + ".png" for value in FIGURES}:
                        if image != (run / "figures" / image_name).read_bytes():
                            raise ValueError(f"Figure differs from saved results: {image_name}")
                        figures.add(image_name)
            if name == "Assignment1_Submission.ipynb" and run is not None:
                if notebook.get("metadata", {}).get("submission_run_id") != run.name:
                    raise ValueError("Notebook describes another run.")
                if figures != {value + ".png" for value in FIGURES}:
                    raise ValueError("The submission notebook lacks required figures.")
        except (OSError, ValueError, TypeError, KeyError, SyntaxError) as error:
            problems.append(f"{name}: {error}")
    for path in project.rglob("*"):
        relative = path.relative_to(project)
        if not path.is_file() or set(relative.parts) & EXCLUDED:
            continue
        try:
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(relative))
            if path.suffix == ".md" and "artifacts" not in relative.parts:
                for target in re.findall(r"!?\[[^]]*\]\(([^)\n]+)\)", path.read_text(encoding="utf-8")):
                    target = target.strip().strip("<>").split("#")[0]
                    if target and not re.match(r"[A-Za-z]+:", target) and not (path.parent / unquote(target)).exists():
                        problems.append(f"Broken link in {relative}: {target}")
        except (OSError, UnicodeError, SyntaxError) as error:
            problems.append(str(error))
    return {"ready": not problems, "run_id": run.name if run is not None else None, "problems": problems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check files without creating a ZIP.")
    args = parser.parse_args()
    status = check()
    print(json.dumps(status, indent=2), flush=True)
    if not status["ready"]:
        raise SystemExit(1)
    if args.check:
        return
    output = ROOT / "dist/assignment1_submission.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if path.is_file() and not set(relative.parts) & EXCLUDED:
                archive.write(path, Path("assignment1") / relative)
    print("Saved", output, output.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
