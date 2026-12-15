"""Audit every CSV, then keep a deterministic sample of complete connection groups."""

from collections import Counter
import re

import numpy as np
import pandas as pd

from .common import save_json, sha256


IDENTIFIERS = {"Flow ID", "Source IP", "Source Port", "Destination IP",
               "Destination Port", "Timestamp"}
REQUIRED = IDENTIFIERS | {"Protocol", "Label", "Flow Duration"}
DATES = {"monday": "2017-07-03", "tuesday": "2017-07-04",
         "wednesday": "2017-07-05", "thursday": "2017-07-06",
         "friday": "2017-07-07"}


def canonical_group(frame, date):
    left = frame["Source IP"].str.strip() + ":" + frame["Source Port"].str.strip()
    right = frame["Destination IP"].str.strip() + ":" + frame["Destination Port"].str.strip()
    first = left.where(left <= right, right)
    second = right.where(left <= right, left)
    return date + "|" + frame["Protocol"].str.strip() + "|" + first + "|" + second


def parse_capture_time(values, date):
    """Use the capture filename for the date and document the 12-hour clock repair.

    Original CSVs mix date order and can omit AM/PM. Hours 1..7 without an
    AM/PM marker are treated as 13..19 under the daytime capture assumption.
    The report records every repair; the original timestamp is also retained.
    """
    time_text = values.str.extract(r"(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s*[APap][Mm])?)", expand=False)
    parsed = pd.to_datetime(date + " " + time_text, format="mixed", errors="coerce")
    explicit_period = time_text.str.contains(r"[APap][Mm]", na=False)
    repair = parsed.dt.hour.between(1, 7) & ~explicit_period
    parsed.loc[repair] += pd.Timedelta(hours=12)
    return parsed, int(repair.sum())


def read_and_audit(raw_directory, output, config):
    files = sorted(raw_directory.rglob("*.csv"))
    if not files:
        raise FileNotFoundError("No CSV files. Run the download stage or place GeneratedLabelledFlows CSVs in data/raw.")
    sampled = []
    labels = Counter()
    invalid_counts = Counter()
    counts = {}
    raw_hashes, feature_hashes, binary_labels = [], [], []
    file_reports = []
    schema = None
    repaired_times = 0
    for path in files:
        weekday = next((day for day in DATES if day in path.name.lower()), None)
        if weekday is None:
            raise ValueError(f"Cannot establish capture date for {path.name}.")
        date = DATES[weekday]
        rows = 0
        file_labels = Counter()
        print("Auditing", path.name, flush=True)
        reader = pd.read_csv(path, encoding="cp1252", dtype=str,
                             chunksize=config["chunk_size"], skip_blank_lines=False)
        for chunk in reader:
            chunk.columns = chunk.columns.str.strip()
            if not REQUIRED.issubset(chunk.columns):
                raise ValueError(f"{path.name} lacks group metadata: {sorted(REQUIRED - set(chunk.columns))}")
            if schema is None:
                schema = list(chunk.columns)
            if list(chunk.columns) != schema:
                raise ValueError(f"Schema differs in {path.name}; audit it before merging.")
            chunk["_row"] = np.arange(rows, rows + len(chunk))
            rows += len(chunk)
            valid_label = chunk["Label"].notna() & chunk["Label"].str.strip().ne("")
            invalid_counts["missing_label_rows"] += int((~valid_label).sum())
            chunk = chunk.loc[valid_label].copy()
            if chunk.empty:
                continue
            chunk["Label"] = chunk["Label"].str.strip().str.replace("–", "-", regex=False)
            chunk["Label"] = chunk["Label"].str.replace(r"\s+", " ", regex=True)
            labels.update(chunk["Label"])
            file_labels.update(chunk["Label"])
            # Fingerprints include the original identity and timestamp, excluding file/row.
            record_hash = pd.util.hash_pandas_object(chunk[schema].fillna("<NA>"), index=False)
            numeric_names = [name for name in schema if name not in IDENTIFIERS | {"Label"}]
            numeric = chunk[numeric_names].apply(pd.to_numeric, errors="coerce")
            for name in numeric_names:
                series = numeric[name]
                entry = counts.setdefault(name, {"nan": 0, "positive_inf": 0,
                                                "negative_inf": 0, "conversion_failures": 0,
                                                "finite_count": 0, "minimum": None, "maximum": None})
                entry["nan"] += int(series.isna().sum())
                entry["positive_inf"] += int(np.isposinf(series).sum())
                entry["negative_inf"] += int(np.isneginf(series).sum())
                entry["conversion_failures"] += int((series.isna() & chunk[name].notna()).sum())
                finite = series[np.isfinite(series)]
                entry["finite_count"] += len(finite)
                if len(finite):
                    low, high = float(finite.min()), float(finite.max())
                    entry["minimum"] = low if entry["minimum"] is None else min(entry["minimum"], low)
                    entry["maximum"] = high if entry["maximum"] is None else max(entry["maximum"], high)
            feature_names = [name for name in numeric_names if name != "Protocol"]
            predictor_hash = pd.util.hash_pandas_object(numeric[feature_names], index=False)
            raw_hashes.append(record_hash.to_numpy())
            feature_hashes.append(predictor_hash.to_numpy())
            binary_labels.append(chunk["Label"].ne("BENIGN").astype("uint8").to_numpy())
            key = canonical_group(chunk, date)
            sample_hash = pd.util.hash_pandas_object(key + f"|{config['sample_seed']}", index=False)
            selected = sample_hash.astype("float64") / float(2**64) < config["sample_fraction"]
            part = numeric.loc[selected, feature_names].copy()
            part["_group"] = key.loc[selected]
            part["_record_hash"] = record_hash.loc[selected].map(lambda value: f"{value:016x}")
            part["_source"] = path.name
            part["_row"] = chunk.loc[selected, "_row"]
            part["_label"] = chunk.loc[selected, "Label"]
            part["_protocol"] = numeric.loc[selected, "Protocol"]
            part["_original_timestamp"] = chunk.loc[selected, "Timestamp"]
            part["_start"], repairs = parse_capture_time(chunk.loc[selected, "Timestamp"], date)
            repaired_times += repairs
            duration = part["Flow Duration"]
            invalid_duration = ~np.isfinite(duration) | duration.lt(0) | duration.gt(86400 * 1e6)
            missing_metadata = chunk.loc[selected, list(REQUIRED - {"Label", "Flow Duration"})].isna().any(axis=1)
            invalid = part["_start"].isna() | invalid_duration | missing_metadata
            invalid_counts["sample_invalid_time_duration_or_identity"] += int(invalid.sum())
            part = part.loc[~invalid].copy()
            part["_end"] = part["_start"] + pd.to_timedelta(part["Flow Duration"], unit="us")
            sampled.append(part)
        file_reports.append({"file": path.name, "rows_including_empty": rows,
                             "class_counts": dict(file_labels), "sha256": sha256(path),
                             "bytes": path.stat().st_size})
    if not sampled:
        raise ValueError("The input produced no usable sampled flows.")
    frame = pd.concat(sampled, ignore_index=True)
    before = len(frame)
    frame = frame.drop_duplicates("_record_hash").reset_index(drop=True)
    all_hashes = np.concatenate(raw_hashes)
    hashes = pd.DataFrame({"hash": np.concatenate(feature_hashes),
                           "label": np.concatenate(binary_labels)})
    conflict_groups = hashes.groupby("hash")["label"].agg(["min", "max"])
    audit = {
        "raw_shape": [sum(item["rows_including_empty"] for item in file_reports), len(schema)],
        "raw_labeled_rows": int(sum(labels.values())), "raw_class_counts": dict(labels),
        "raw_schema": schema, "files": file_reports, "numeric_columns": counts,
        "constant_finite_columns": [name for name, item in counts.items()
                                    if item["finite_count"] and item["minimum"] == item["maximum"]],
        "raw_duplicate_records": int(len(all_hashes) - len(np.unique(all_hashes))),
        "duplicate_predictor_vectors": int(len(hashes) - hashes["hash"].nunique()),
        "predictor_patterns_with_benign_attack_conflict": int((conflict_groups["min"] != conflict_groups["max"]).sum()),
        "fingerprint_method": "pandas 64-bit row fingerprints; extremely unlikely hash collisions remain possible",
        "invalid_rows": dict(invalid_counts), "sample_rows_before_deduplication": before,
        "sample_duplicate_records_removed": before - len(frame), "sample_rows": len(frame),
        "sample_fraction": config["sample_fraction"], "sample_seed": config["sample_seed"],
        "sampling_rule": "Keep all rows of date + protocol + canonical endpoint pair when seeded group hash is below fraction.",
        "timestamp_assumption": "Capture date comes from filename; unmarked hours 1..7 are shifted by 12 hours for daytime capture.",
        "timestamp_repairs_in_sample": repaired_times,
        "sample_class_counts": frame["_label"].value_counts().to_dict(),
    }
    save_json(output / "data_audit.json", audit)
    pd.DataFrame(counts).T.to_csv(output / "raw_column_audit.csv", index_label="feature")
    pd.DataFrame(file_reports).drop(columns="class_counts").to_csv(output / "raw_files.csv", index=False)
    return frame, audit
