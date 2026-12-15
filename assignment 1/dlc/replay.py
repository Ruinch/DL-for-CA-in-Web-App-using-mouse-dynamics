"""Rebuild review inputs from recorded source rows using the fitted preprocessor."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .artifacts import ROOT, digest, read_json
from .data import IDENTIFIERS
from .preprocessing import feature_frame


def rebuild_inputs(run, raw_directory=None):
    run = Path(run)
    raw_directory = Path(raw_directory) if raw_directory else ROOT / "data" / "raw"
    audit = read_json(run / "data_audit.json")
    schema = audit["raw_schema"]
    manifest = pd.read_csv(run / "split_manifest.csv.gz", dtype={"_record_hash": str})
    wanted = manifest.loc[manifest["split"].isin(["validation", "test"])].copy()
    if wanted.duplicated(["_source", "_row"]).any():
        raise ValueError("The saved review manifest contains repeated source rows.")
    reports = {item["file"]: item for item in audit["files"]}
    recovered = []
    for filename, rows in wanted.groupby("_source", sort=True):
        path = raw_directory / filename
        if not path.is_file() or digest(path) != reports[filename]["sha256"]:
            raise ValueError(f"Missing or changed original CSV: {path}")
        selected_rows = set(rows["_row"].astype(int))
        offset = 0
        print("Reconstructing recorded rows from", filename, flush=True)
        for chunk in pd.read_csv(path, dtype=str, encoding="cp1252", chunksize=25000,
                                 skip_blank_lines=False):
            chunk.columns = chunk.columns.str.strip()
            if list(chunk.columns) != schema:
                raise ValueError(f"Changed source schema in {filename}.")
            positions = np.arange(offset, offset + len(chunk))
            offset += len(chunk)
            mask = pd.Series(positions).isin(selected_rows).to_numpy()
            if not mask.any():
                continue
            part = chunk.loc[mask].copy()
            part["Label"] = part["Label"].str.strip().str.replace("-", "-", regex=False)
            part["Label"] = part["Label"].str.replace(r"\s+", " ", regex=True)
            part["_record_hash"] = pd.util.hash_pandas_object(
                part[schema].fillna("<NA>"), index=False).map(lambda value: f"{value:016x}")
            part["_source"] = filename
            part["_row"] = positions[mask]
            recovered.append(part)
    raw = pd.concat(recovered, ignore_index=True).set_index(["_source", "_row"])
    if not raw.index.is_unique:
        raise ValueError("Recovered source rows are not unique.")
    saved = joblib.load(run / "preprocessor.joblib")
    metadata_parts = []
    reconstructed_hashes = {}
    test_raw = None
    for split in ("validation", "test"):
        metadata = manifest.loc[manifest["split"].eq(split)].reset_index(drop=True)
        keys = pd.MultiIndex.from_frame(metadata[["_source", "_row"]])
        selected = raw.reindex(keys).reset_index()
        if not selected["_record_hash"].eq(metadata["_record_hash"]).all():
            raise ValueError(f"Original-record fingerprints differ in {split}.")
        if not selected["Label"].eq(metadata["_label"]).all():
            raise ValueError(f"Original labels differ in {split}.")
        numeric = selected[[name for name in schema if name not in IDENTIFIERS | {"Label", "Protocol"}]].apply(
            pd.to_numeric, errors="coerce")
        numeric["_protocol"] = pd.to_numeric(selected["Protocol"], errors="coerce")
        features = feature_frame(numeric)[saved["features"]]
        matrix = saved["pipeline"].transform(features).astype("float32")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite reconstructed features in {split}.")
        target = metadata["_label"].ne("BENIGN").astype("int64").to_numpy()
        np.savez_compressed(run / f"{split}.npz", x=matrix, y=target)
        reconstructed_hashes[split] = digest(run / f"{split}.npz")
        metadata["Flow Packets/s"] = pd.to_numeric(selected["Flow Packets/s"], errors="coerce")
        metadata_parts.append(metadata)
        if split == "test":
            test_raw = selected
    pd.concat(metadata_parts, ignore_index=True).to_csv(
        run / "review_metadata.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    original_hashes = read_json(run / "prepared.json")["array_sha256"]
    report = {"method": "Original CSV hashes and row fingerprints; saved fitted preprocessing; no fitting or training",
              "reconstructed_array_sha256": reconstructed_hashes,
              "matches_original_npz_sha256": {name: value == original_hashes[name]
                                               for name, value in reconstructed_hashes.items()}}
    import json
    (run / "review_input_provenance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    cases = pd.read_csv(run / "error_cases.csv")["test_index"].astype(int).tolist()
    indices = list(dict.fromkeys(cases + np.linspace(0, len(test_raw) - 1, 9, dtype=int).tolist()))
    sample = test_raw.iloc[indices].reset_index(drop=True)
    fields = [name for name in schema if name not in IDENTIFIERS | {"Label"}]
    sample[fields].to_csv(examples / "flows.csv", index=False)
    sample[["_source", "_row", "Label"]].to_csv(examples / "flows_expected.csv", index=False)
    print("Rebuilt review inputs. Exact original NPZ hashes:", report["matches_original_npz_sha256"], flush=True)
    return report
