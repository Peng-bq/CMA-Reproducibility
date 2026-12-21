"""Seal the JPRS HIIL baseline protocol before any reserved-test inference."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from run_phase10_sensor_response import PROJECT_ROOT


ROOT = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1")
MANIFEST = resolve_asset_path(ROOT / "hiil_protocol_manifest.json")
AMENDMENT = resolve_asset_path(ROOT / "hiil_protocol_pretest_amendment_v1.json")
PROTOCOL = "jprs_hiil_centermamba_v1"
AMENDMENT_PROTOCOL = "jprs_hiil_centermamba_v1_pretest_implementation_amendment_1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def payload() -> dict[str, Any]:
    source_manifest = resolve_asset_path(PROJECT_ROOT / "final_model_confirmation/final_model_confirmation_training_manifest.json")
    fixed_mask_manifest = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/fixed_mask_seed_evaluation_v1/fixed_mask_seed_protocol_manifest.json")
    fixed = json.loads(fixed_mask_manifest.read_text(encoding="utf-8"))
    sources = json.loads(source_manifest.read_text(encoding="utf-8"))["reused_completed_arm"]["sources"]
    if len(sources) != 27:
        raise ValueError("The frozen CenterMamba source matrix is not 3 scenes x 3 folds x 3 seeds")
    code = {
        "hiil_module": resolve_asset_path(PROJECT_ROOT / "src/lambda_mamba/models/hiil.py"),
        "training_runner": resolve_asset_path(PROJECT_ROOT / "scripts/run_hiil_spatial_baseline.py"),
        "factor_tests": resolve_asset_path(PROJECT_ROOT / "tests/test_hiil.py"),
    }
    return {
        "protocol_version": PROTOCOL,
        "status": "SEALED_BEFORE_RESERVED_TEST_INFERENCE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "name": "HIIL + Legacy CenterMamba",
            "role": "established missing-band-specific prior baseline",
            "paper": "Fasnacht, Renard, and Brunner (2020), doi:10.1016/j.acags.2020.100034",
            "public_reference_implementation": "https://github.com/UniNE-CHYN/HIIL-keras",
            "reference_commit": "606a75b5e7e32e701441cac2ccefffd5c625c064",
            "port_definition": "exact fixed wavelength-cell overlap factors and missing-support test; applied independently to every spatial patch pixel before Legacy CenterMamba",
            "tree_depth": 8,
            "output_features": 256,
            "acceptable_missing": 0.1,
            "wavelength_range_rule": "per scene, first through last canonical wavelength; no test-dependent selection",
            "raw_reflectance_rule": "invert training-band standardization before the fixed HIIL transform",
            "invalid_coefficient_rule": "zero a coefficient when fewer than 90% of input bands intersecting its support are observed",
            "trainable_hiil_parameters": 0,
        },
        "training": {
            "matrix": "3 scenes x 3 spatial folds x 3 initialization seeds = 27 units",
            "updates": 4800,
            "optimizer": "AdamW",
            "learning_rate_and_weight_decay": "inherit the matched frozen scene config (1e-3 and 1e-4)",
            "batch_size": 16,
            "mixture": {"clean": 0.85, "random_drop_30": 0.075, "contiguous_drop_20": 0.075},
            "backbone": "Legacy CenterMamba, hidden_dim=64, legacy_explicit softmax mode, trained from scratch",
            "validation_only_model_selection": "no test metric may be read during training; fixed 4800-update endpoint only",
        },
        "evaluation": {
            "conditions": fixed["controlled_conditions"],
            "mask_seeds": fixed["mask_seeds"],
            "mask_seed_source_protocol": fixed["protocol_id"],
            "pairing": "same sealed split and five fixed masks used for B0, CMA, and HIIL",
            "metrics": ["OA", "AA", "Macro-F1", "Kappa", "per-class accuracy", "confusion matrix", "cross-entropy loss"],
            "clean_audit": ["delta clean OA versus matched B0", "clean prediction mismatch rate"],
            "statistical_unit": "scene; spatial folds are descriptive because their test centers overlap",
            "aggregation": "average five mask seeds within initialization, three initializations within fold, then folds within scene; equal-scene overall mean",
            "bootstrap": "paired scene-cluster bootstrap with 10000 resamples and seed 20260917",
        },
        "frozen_sources": {
            "center_source_manifest": {"path": str(source_manifest.relative_to(PROJECT_ROOT)), "sha256": sha256(source_manifest)},
            "fixed_mask_manifest": {"path": str(fixed_mask_manifest.relative_to(PROJECT_ROOT)), "sha256": sha256(fixed_mask_manifest)},
            "units": [
                {
                    "scene": item["scene"], "fold": item["fold"], "initialization": int(item["initialization"]),
                    "split_sha256": item["split_sha256"],
                    "b0_checkpoint_sha256": item["files"]["clean_checkpoint"]["sha256"],
                }
                for item in sources
            ],
        },
        "code_sha256": {name: {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256(path)} for name, path in code.items()},
        "forbidden_after_seal": [
            "changing HIIL depth, acceptable_missing, wavelength range, factor construction, backbone, optimizer, update budget, split, corruption mixture, fixed mask seeds, or aggregation based on test outcomes",
            "dropping an unfavorable condition or scene",
            "altering frozen CMA-v1, B0 checkpoints, realistic masks, or prior reports",
        ],
    }


def _load_base_manifest() -> dict[str, Any]:
    document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    semantic = document.pop("manifest_sha256")
    if canonical(document) != semantic:
        raise ValueError("HIIL manifest semantic hash mismatch")
    document["manifest_sha256"] = semantic
    for item in document["frozen_sources"].values():
        if isinstance(item, dict) and "path" in item and sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]:
            raise ValueError(f"Sealed HIIL source changed: {item['path']}")
    return document


def _validate_amendment(base: dict[str, Any], changed: dict[str, dict[str, str]]) -> dict[str, Any]:
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    semantic = amendment.pop("amendment_sha256")
    if canonical(amendment) != semantic:
        raise ValueError("HIIL pre-test amendment semantic hash mismatch")
    amendment["amendment_sha256"] = semantic
    if amendment["base_training_protocol"]["semantic_sha256"] != base["manifest_sha256"]:
        raise ValueError("HIIL amendment does not reference the sealed training protocol")
    if amendment["base_training_protocol"]["file_sha256"] != sha256(MANIFEST):
        raise ValueError("HIIL amendment base manifest file hash mismatch")
    if amendment["reserved_test_metrics_opened"] is not False:
        raise ValueError("HIIL amendment was not recorded as pre-test")
    declared = {item["component"]: item for item in amendment["code_changes"]}
    if set(declared) != set(changed):
        raise ValueError("HIIL amendment code-change inventory mismatch")
    for name, hashes in changed.items():
        item = declared[name]
        if item["old_sha256"] != hashes["old_sha256"] or item["new_sha256"] != hashes["new_sha256"]:
            raise ValueError(f"HIIL amendment hash mismatch for {name}")
    return amendment


def validate() -> dict[str, Any]:
    document = _load_base_manifest()
    changed: dict[str, dict[str, str]] = {}
    for name, item in document["code_sha256"].items():
        current = sha256(resolve_asset_path(PROJECT_ROOT / item["path"]))
        if current != item["sha256"]:
            changed[name] = {"old_sha256": item["sha256"], "new_sha256": current}
    if changed:
        if not AMENDMENT.is_file():
            paths = ", ".join(document["code_sha256"][name]["path"] for name in changed)
            raise ValueError(f"Sealed HIIL code changed without a pre-test amendment: {paths}")
        amendment = _validate_amendment(document, changed)
        document["pretest_amendment"] = {
            "path": str(AMENDMENT.relative_to(PROJECT_ROOT)),
            "sha256": sha256(AMENDMENT),
            "semantic_sha256": amendment["amendment_sha256"],
            "protocol_version": amendment["protocol_version"],
        }
    return document


def record_pretest_amendment() -> dict[str, Any]:
    if AMENDMENT.exists():
        base = _load_base_manifest()
        changed = {
            name: {
                "old_sha256": item["sha256"],
                "new_sha256": sha256(resolve_asset_path(PROJECT_ROOT / item["path"])),
            }
            for name, item in base["code_sha256"].items()
            if sha256(resolve_asset_path(PROJECT_ROOT / item["path"])) != item["sha256"]
        }
        return _validate_amendment(base, changed)

    base = _load_base_manifest()
    changed = []
    for name, item in base["code_sha256"].items():
        current = sha256(resolve_asset_path(PROJECT_ROOT / item["path"]))
        if current != item["sha256"]:
            changed.append({
                "component": name,
                "path": item["path"],
                "old_sha256": item["sha256"],
                "new_sha256": current,
            })
    if {item["component"] for item in changed} != {"hiil_module", "factor_tests"}:
        raise ValueError("Expected only the HIIL module and its factor tests to change")

    document = {
        "protocol_version": AMENDMENT_PROTOCOL,
        "status": "SEALED_IMPLEMENTATION_CORRECTION_BEFORE_RESERVED_TEST_INFERENCE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reserved_test_metrics_opened": False,
        "base_training_protocol": {
            "path": str(MANIFEST.relative_to(PROJECT_ROOT)),
            "file_sha256": sha256(MANIFEST),
            "semantic_sha256": base["manifest_sha256"],
        },
        "trigger": {
            "phase": "validation-only training",
            "completed_units_before_detection": 18,
            "affected_scene": "salinas",
            "failure": "depth-8 Haar supports wholly inside corrected-grid absorption gaps were rejected as having no input-band support",
        },
        "correction": {
            "classification": "reference-semantic implementation correction; no protocol or hyperparameter change",
            "rule": "retain an all-zero factor and support-fraction column for an empty Haar support, so its coefficient is fixed to zero and marked invalid",
            "reference_evidence": "UniNE-CHYN/HIIL-keras HIIL/customlayers.py at commit 606a75b5e7e32e701441cac2ccefffd5c625c064 does not reject zero-support columns; the all-zero factor yields an all-zero output",
            "salinas_empty_coefficients": 11,
        },
        "unchanged": [
            "tree depth 8 and 256 output coefficients",
            "acceptable_missing 0.1",
            "per-scene wavelength range rule",
            "all non-empty HIIL factors and missing-support decisions",
            "Legacy CenterMamba architecture and optimizer",
            "4800-update budget and training corruption mixture",
            "spatial splits, seeds, fixed test masks, metrics, and aggregation",
            "the 18 completed Headwall checkpoints and reports",
        ],
        "code_changes": changed,
        "validation": {
            "pytest": "3 passed",
            "real_salinas_grid_bands": 204,
            "real_salinas_empty_coefficients": 11,
            "test_dataset_constructed": False,
        },
    }
    document["amendment_sha256"] = canonical(document)
    AMENDMENT.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (resolve_asset_path(ROOT / "hiil_protocol_pretest_amendment_v1.md")).write_text(
        "# HIIL pre-test implementation amendment\n\n"
        f"- Amendment: `{AMENDMENT_PROTOCOL}`\n"
        f"- Base protocol semantic SHA-256: `{base['manifest_sha256']}`\n"
        f"- Amendment semantic SHA-256: `{document['amendment_sha256']}`\n"
        f"- Amendment file SHA-256: `{sha256(AMENDMENT)}`\n"
        "- Recorded before any HIIL reserved-test metric was opened.\n"
        "- Scope: allow official all-zero HIIL coefficients for empty supports in the Salinas corrected wavelength gaps.\n"
        "- No method parameter, training setting, split, mask, metric, or aggregation changed.\n",
        encoding="utf-8",
    )
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-pretest-empty-support-amendment", action="store_true")
    args = parser.parse_args()
    if args.record_pretest_empty_support_amendment:
        document = record_pretest_amendment()
        print(json.dumps({
            "status": "PRETEST_AMENDMENT_SEALED",
            "protocol_version": document["protocol_version"],
            "amendment_sha256": document["amendment_sha256"],
            "file_sha256": sha256(AMENDMENT),
        }, indent=2))
        return
    if MANIFEST.exists():
        document = validate()
        print(json.dumps({"status": "ALREADY_SEALED", "manifest_sha256": document["manifest_sha256"]}, indent=2))
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    document = payload()
    document["manifest_sha256"] = canonical(document)
    MANIFEST.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = [
        "# Sealed HIIL baseline protocol", "",
        f"- Protocol: `{PROTOCOL}`",
        f"- Semantic SHA-256: `{document['manifest_sha256']}`",
        f"- File SHA-256: `{sha256(MANIFEST)}`",
        "- Reference: Fasnacht et al. (2020) and public UniNE-CHYN/HIIL-keras commit `606a75b`.",
        "- Fixed method: depth 8, 256 coefficients, acceptable missing fraction 0.1.",
        "- Matrix: 3 scenes x 3 spatial folds x 3 initialization seeds.",
        "- Reserved tests were not opened before this seal.",
        "- No method, mask, condition, or aggregation may be changed after viewing test metrics.", "",
    ]
    (resolve_asset_path(ROOT / "hiil_protocol_manifest.md")).write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"status": "SEALED", "manifest_sha256": document["manifest_sha256"], "file_sha256": sha256(MANIFEST)}, indent=2))


if __name__ == "__main__":
    main()
