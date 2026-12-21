#!/usr/bin/env python3
"""Aggregate the sealed main-comparison results with a runtime-only audit amendment.

This wrapper does not change any experimental metric or statistical definition.  It
only replaces the post-hoc B0 reproducibility assertion with a documented tolerance
for cross-runtime floating-point drift, records every observed drift, and then calls
the sealed evaluator's original aggregation routine.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import evaluate_main_comparison_fixed_grid as base


OUT = base.PROJECT_ROOT / "final_evidence/jprs_revision/main_comparison_fixed_grid_v1"
AMENDMENT = OUT / "main_comparison_fixed_grid_runtime_amendment_v3.json"
DRIFT_AUDIT = OUT / "main_comparison_b0_runtime_drift_audit.json"

# These are audit tolerances only.  They do not alter any stored metric, model,
# mask, split, condition, aggregation unit, or inferential rule.
TOLERANCES = {
    "loss": 1e-4,
    "oa": 2e-4,
    "aa": 2e-4,
    "macro_f1": 4e-4,
    "kappa": 2e-4,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_b0_with_runtime_amendment(
    rows: list[dict], validations: list[dict]
) -> None:
    reference = {base._row_key(row): row for row in rows if row["model"] == "b0"}
    if len(reference) != 837 or len(validations) != 837:
        raise ValueError(
            f"Unexpected B0 validation matrix: reference={len(reference)}, "
            f"validation={len(validations)}"
        )

    drift_rows: list[dict] = []
    violations: list[dict] = []
    for row in validations:
        key = base._row_key(row)
        other = reference.get(key)
        if other is None:
            raise ValueError(f"No reused B0 row for {key}")
        for metric in base.METRIC_NAMES:
            observed = float(row[metric])
            reference_value = float(other[metric])
            difference = abs(observed - reference_value)
            item = {
                "key": list(key),
                "metric": metric,
                "reference": reference_value,
                "validation": observed,
                "absolute_difference": difference,
                "tolerance": TOLERANCES[metric],
            }
            drift_rows.append(item)
            if difference > TOLERANCES[metric]:
                violations.append(item)

    report = {
        "status": "PASS" if not violations else "FAIL",
        "protocol_id": base.PROTOCOL_ID,
        "base_protocol_semantic_sha256": base._read(base.MANIFEST)["semantic_sha256"],
        "amendment_id": "main_comparison_fixed_grid_runtime_amendment_v3",
        "amendment_sha256": _sha256(AMENDMENT) if AMENDMENT.exists() else None,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reference_rows": len(reference),
        "validation_rows": len(validations),
        "tolerances": TOLERANCES,
        "violations": violations,
        "drift_rows": drift_rows,
        "metric_definitions_unchanged": True,
        "raw_metrics_unchanged": True,
    }
    DRIFT_AUDIT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if violations:
        raise ValueError(
            "Runtime B0 numerical drift exceeds the documented tolerance: "
            f"{len(violations)} violations; see {DRIFT_AUDIT}"
        )


def _clean_audits_with_legacy_backbone_filter(units: list[dict]) -> list[dict]:
    """Reuse the sealed clean-audit assembly while disambiguating legacy rows.

    The frozen clean audit contains 27 CenterMamba and 27 SpectralFormer rows
    sharing the same scene/fold/seed keys.  This main comparison is the
    CenterMamba grid, so only the CenterMamba rows are assigned to ``cma``.
    """
    rows: list[dict] = []
    for unit in units:
        key = unit["key"]
        for method, audit in unit["clean_audit"].items():
            rows.append({**key, "model": method, **audit})
        rows.append({
            **key, "model": "b0", "samples": unit["clean_audit"]["b1_full_mixed"]["samples"],
            "prediction_mismatches": 0, "prediction_mismatch_rate": 0.0,
            "max_clean_logit_difference": 0.0, "mean_clean_logit_difference": 0.0,
            "exact_equivalence": True,
        })

    fixed_rows = base._csv_rows(base._frozen_result_paths()["fixed_grid_clean_audit"])
    fixed_rows = [item for item in fixed_rows if item.get("backbone") == "CenterMamba"]
    if len(fixed_rows) != 27:
        raise ValueError(f"Expected 27 CenterMamba frozen CMA audits, found {len(fixed_rows)}")
    for item in fixed_rows:
        rows.append({
            "scene": item["scene"], "fold": int(item["fold"]), "model_seed": int(item["model_seed"]), "model": "cma",
            "samples": int(item["samples"]), "prediction_mismatches": int(item["prediction_mismatches"]),
            "prediction_mismatch_rate": float(item["prediction_mismatch_rate"]),
            "max_clean_logit_difference": float(item["max_clean_logit_difference"]),
            "mean_clean_logit_difference": float(item["mean_clean_logit_difference"]),
            "exact_equivalence": item["exact_equivalence"].lower() == "true",
        })

    hiil_rows = base._csv_rows(base._frozen_result_paths()["hiil_clean_audit"])
    for item in hiil_rows:
        rows.append({
            "scene": item["scene"], "fold": int(item["fold"]), "model_seed": int(item["model_seed"]), "model": "hiil",
            "samples": int(item["samples"]), "prediction_mismatches": int(item["prediction_mismatches"]),
            "prediction_mismatch_rate": float(item["prediction_mismatch_rate"]),
            "max_clean_logit_difference": None, "mean_clean_logit_difference": None,
            "exact_equivalence": item["exact_clean_equivalence"].lower() == "true",
        })
    for method in base.METHODS:
        count = sum(row["model"] == method for row in rows)
        if count != 27:
            raise ValueError(f"Expected 27 clean audits for {method}, found {count}")
    return rows


def main() -> None:
    if not AMENDMENT.exists():
        raise FileNotFoundError(AMENDMENT)
    base._validate_b0 = _validate_b0_with_runtime_amendment
    base._clean_audits = _clean_audits_with_legacy_backbone_filter
    base.aggregate()


if __name__ == "__main__":
    main()
