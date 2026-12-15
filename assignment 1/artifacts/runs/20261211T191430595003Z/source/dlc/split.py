"""Chronological boundaries with connection-group purging and an embargo."""

from itertools import combinations

import numpy as np
import pandas as pd

from .common import save_json


def split_flows(frame, output, config):
    groups = frame.groupby("_group", sort=False).agg(
        start=("_start", "min"), end=("_end", "max"), rows=("_group", "size"))
    ordered = frame["_start"].sort_values().reset_index(drop=True)
    target = np.array([config["train_fraction"], config["validation_fraction"],
                       1 - config["train_fraction"] - config["validation_fraction"]])
    gap = pd.Timedelta(seconds=config["embargo_seconds"])
    # The search uses timestamps and group sizes only. It never sees class labels.
    candidates = []
    for first_share in np.linspace(target[0] - 0.03, target[0] + 0.03, 13):
        for second_share in np.linspace(target[:2].sum() - 0.03, target[:2].sum() + 0.03, 13):
            first = ordered.iloc[min(int(first_share * len(ordered)), len(ordered) - 1)]
            second = ordered.iloc[min(int(second_share * len(ordered)), len(ordered) - 1)]
            masks = [groups["end"].lt(first),
                     groups["start"].ge(first + gap) & groups["end"].lt(second),
                     groups["start"].ge(second + gap)]
            sizes = np.array([int(groups.loc[mask, "rows"].sum()) for mask in masks])
            if sizes.min() == 0:
                continue
            deviation = np.abs(sizes / sizes.sum() - target).max()
            removed_share = 1 - sizes.sum() / len(frame)
            candidates.append((float(deviation + 0.02 * removed_share), first, second, masks, sizes))
    if not candidates:
        raise ValueError("No nonempty chronological split is possible with these groups.")
    _, first, second, masks, sizes = min(candidates, key=lambda item: item[0])
    result = {}
    for name, mask in zip(["train", "validation", "test"], masks):
        keys = groups.index[mask]
        result[name] = frame.loc[frame["_group"].isin(keys)].sort_values(["_start", "_source", "_row"]).reset_index(drop=True)
    intersections = {}
    for left, right in combinations(result, 2):
        group_overlap = len(set(result[left]["_group"]) & set(result[right]["_group"]))
        record_overlap = len(set(result[left]["_record_hash"]) & set(result[right]["_record_hash"]))
        intersections[f"{left}_vs_{right}"] = {"group_overlap": group_overlap,
            "record_overlap": record_overlap,
            "shared_capture_files": sorted(set(result[left]["_source"]) & set(result[right]["_source"]))}
        assert group_overlap == record_overlap == 0
        assert result[left]["_end"].max() + gap <= result[right]["_start"].min()
    actual = sizes / sizes.sum()
    deviation = float(np.abs(actual - target).max())
    if deviation > config["maximum_ratio_deviation"]:
        raise ValueError(f"Split deviates by {deviation:.1%}; inspect group spans before changing the protocol.")
    all_labels = sorted(frame["_label"].unique())
    distribution = pd.DataFrame({name: part["_label"].value_counts().reindex(all_labels, fill_value=0)
                                 for name, part in result.items()})
    distribution.to_csv(output / "class_distributions.csv", index_label="attack_type")
    for name, part in result.items():
        if part["_label"].ne("BENIGN").nunique() != 2:
            raise ValueError(f"{name} does not contain both binary classes; this split cannot support the benchmark.")
    audit = {"boundaries": [first.isoformat(), second.isoformat()],
             "embargo_seconds": config["embargo_seconds"], "target_fractions": target.tolist(),
             "actual_fractions": dict(zip(result, actual.tolist())),
             "largest_fraction_deviation": deviation, "purged_rows": len(frame) - int(sizes.sum()),
             "group_key": "date + protocol + canonical endpoint pair, including both directions",
             "overlap_checks": intersections,
             "parts": {name: {"rows": len(part), "groups": part["_group"].nunique(),
                 "start": part["_start"].min().isoformat(), "end": part["_end"].max().isoformat(),
                 "attack_prevalence": float(part["_label"].ne("BENIGN").mean())}
                 for name, part in result.items()}}
    save_json(output / "split_audit.json", audit)
    metadata = [column for column in frame if column.startswith("_")]
    pd.concat([part[metadata].assign(split=name) for name, part in result.items()]).to_csv(
        output / "split_manifest.csv.gz", index=False)
    return result
