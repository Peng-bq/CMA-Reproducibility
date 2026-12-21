"""Build the frozen D3 cross-backbone result bundle from completed evaluations.

This is an aggregation-only utility.  It reads completed evaluation files and
does not load a model, construct a mask, or write any checkpoint.
"""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


PROJECT = workspace_root()
ROOT = resolve_asset_path(PROJECT / "final_evidence") / "cross_backbone_final_d3"
OUT = resolve_asset_path(ROOT / "results")
SCENES = ("hanchuan", "honghu", "salinas")
GROUPS = (
    ("seen", lambda r: r["domain"] == "controlled" and r["family"] == "seen"),
    ("unseen_severity", lambda r: r["domain"] == "controlled" and r["family"] == "unseen_severity"),
    ("held_out_families", lambda r: r["domain"] == "realistic"),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def cross_arch_rows(arch: str) -> list[dict]:
    rows = []
    for r in read_csv(resolve_asset_path(ROOT / arch) / "results" / "raw_results.csv"):
        rows.append({
            "backbone": "SpectralFormer" if arch == "spectralformer" else "SSRN-8",
            "scene": r["scene"],
            "fold": int(r["fold"]),
            "initialization": int(r["initialization_seed"]),
            "domain": r["domain"],
            "family": r["family"],
            "condition": r["condition"],
            "delta_oa": float(r["delta_oa"]),
        })
    return rows


def center_rows() -> list[dict]:
    """Flatten the final D3 matrix, averaging no records at this stage."""
    root = resolve_asset_path(PROJECT / "final_evidence") / "jprs_revision" / "descriptor_binary_v1" / "evaluation" / "units" / "d3"
    paths = sorted(root.glob("*/fold_*/model_seed_*.json"))
    if len(paths) != 27:
        raise RuntimeError(f"Expected 27 D3 CenterMamba evaluation files, found {len(paths)}")
    out = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        unit = payload["unit"]
        paired: dict[tuple, dict] = {}
        for record in payload["records"]:
            key = tuple(record[k] for k in ("scene", "fold", "model_seed", "mask_seed", "domain", "family", "condition"))
            paired.setdefault(key, {})[record["model"]] = record["metrics"]
        for key, pair in paired.items():
            if set(pair) != {"b0", "d3"}:
                raise RuntimeError(f"Unpaired D3 record in {path}: {key}")
            scene, fold, seed, mask_seed, domain, family, condition = key
            if domain == "clean":
                continue
            out.append({
                "backbone": "CenterMamba",
                "scene": scene,
                "fold": int(fold),
                "initialization": int(seed),
                "mask_seed": mask_seed,
                "domain": domain,
                "family": family,
                "condition": condition,
                "delta_oa": float(pair["d3"]["oa"] - pair["b0"]["oa"]),
            })
    return out


def summarize(backbone: str, rows: list[dict]) -> list[dict]:
    """Average mask seeds, then init seeds, then fixed conditions per fold."""
    summaries = []
    for label, predicate in GROUPS:
        selected = [r for r in rows if predicate(r)]
        if not selected:
            raise RuntimeError(f"No {label} rows for {backbone}")
        # Repeated mask realizations in CenterMamba are not independent.
        # First reduce them within the same model-init/condition cell.
        init_condition: dict[tuple, list[float]] = defaultdict(list)
        for r in selected:
            init_condition[(r["scene"], r["fold"], r["initialization"], r["condition"])].append(r["delta_oa"])
        init_condition_mean = {k: statistics.mean(v) for k, v in init_condition.items()}
        # Then reduce the 3 initialization seeds and conditions within fold.
        fold_values: dict[tuple, list[float]] = defaultdict(list)
        for (scene, fold, init, condition), value in init_condition_mean.items():
            fold_values[(scene, fold)].append(value)
        fold_means = {k: statistics.mean(v) for k, v in fold_values.items()}
        if len(fold_means) != 9:
            raise RuntimeError(f"Expected 9 folds for {backbone}/{label}, found {len(fold_means)}")
        scene_means = {scene: statistics.mean(v for (s, _), v in fold_means.items() if s == scene) for scene in SCENES}
        values = list(fold_means.values())
        mean = statistics.mean(scene_means.values())
        summaries.append({
            "backbone": backbone,
            "condition_group": label,
            "delta_oa": mean,
            "delta_oa_pp": 100 * mean,
            "scene_hanchuan": scene_means["hanchuan"],
            "scene_honghu": scene_means["honghu"],
            "scene_salinas": scene_means["salinas"],
            "scene_range_pp": f"[{100 * min(scene_means.values()):+.3f}, {100 * max(scene_means.values()):+.3f}]",
            "positive_scenes": f"{sum(v > 0 for v in scene_means.values())}/3",
            "positive_folds_descriptive": f"{sum(v > 0 for v in values)}/9",
            "spatial_folds": 9,
        })
    return summaries


def audit_rows() -> list[dict]:
    result = []
    naming = {"spectralformer": "SpectralFormer", "ssrn8": "SSRN-8"}
    for arch, title in naming.items():
        for r in read_csv(resolve_asset_path(ROOT / arch) / "results" / "clean_audit.csv"):
            result.append({
                "backbone": title,
                "scene": r["scene"],
                "fold": r["fold"],
                "initialization": r["initialization"],
                "clean_prediction_mismatch": r["clean_prediction_mismatch"],
                "max_clean_logit_diff": r["max_clean_logit_diff"],
                "max_clean_gate": r["max_clean_gate"],
                "max_gated_compensation_norm": r["max_gated_compensation_norm"],
                "exact_pass": r["exact_pass"],
            })
    center_audit = resolve_asset_path(PROJECT / "final_evidence") / "jprs_revision" / "descriptor_binary_v1" / "results" / "descriptor_ablation_clean_audit.csv"
    for r in read_csv(center_audit):
        if r["variant"] != "d3":
            continue
        result.append({
            "backbone": "CenterMamba",
            "scene": r["scene"],
            "fold": r["fold"],
            "initialization": r["model_seed"],
            "clean_prediction_mismatch": r["prediction_mismatches"],
            "max_clean_logit_diff": r["max_clean_logit_difference"],
            "max_clean_gate": r["clean_gate_max"],
            "max_gated_compensation_norm": r["gated_adapter_output_norm_max"],
            "exact_pass": r["exact_equivalence"],
        })
    if len(result) != 81:
        raise RuntimeError(f"Expected 81 audit records, found {len(result)}")
    for r in result:
        if str(r["exact_pass"]).lower() != "true":
            raise RuntimeError(f"Non-exact clean audit: {r}")
        if any(float(r[key]) != 0.0 for key in ("clean_prediction_mismatch", "max_clean_logit_diff", "max_clean_gate", "max_gated_compensation_norm")):
            raise RuntimeError(f"Nonzero clean audit statistic: {r}")
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    center = summarize("CenterMamba", center_rows())
    spectral = summarize("SpectralFormer", cross_arch_rows("spectralformer"))
    ssrn = summarize("SSRN-8", cross_arch_rows("ssrn8"))
    write_csv(OUT / "final_centermamba_summary.csv", center)
    write_csv(OUT / "final_spectralformer_summary.csv", spectral)
    write_csv(OUT / "final_ssrn8_summary.csv", ssrn)
    write_csv(OUT / "final_clean_audit.csv", audit_rows())

    by_backbone = {rows[0]["backbone"]: {r["condition_group"]: r for r in rows} for rows in (center, spectral, ssrn)}
    cross = []
    for backbone in ("CenterMamba", "SpectralFormer", "SSRN-8"):
        b = by_backbone[backbone]
        cross.append({
            "backbone": backbone,
            "seen_delta_oa_pp": b["seen"]["delta_oa_pp"],
            "unseen_severity_delta_oa_pp": b["unseen_severity"]["delta_oa_pp"],
            "held_out_families_delta_oa_pp": b["held_out_families"]["delta_oa_pp"],
            "held_out_positive_scenes": b["held_out_families"]["positive_scenes"],
            "held_out_positive_folds_descriptive": b["held_out_families"]["positive_folds_descriptive"],
            "exact_clean_audit": "27/27",
        })
    write_csv(OUT / "final_cross_backbone_summary.csv", cross)

    lines = [
        "# Final D3 cross-backbone evaluation summary",
        "",
        "All three completed matrices use the frozen Binary hard gate, compact D3 descriptor, bottleneck 16, frozen B0 checkpoints, and sealed held-out degradation protocol.",
        "",
        "## Cross-backbone result",
        "",
        "| Backbone | Seen ΔOA (pp) | Unseen severity ΔOA (pp) | Held-out families ΔOA (pp) | Exact clean audit |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in cross:
        lines.append(f"| {r['backbone']} | {r['seen_delta_oa_pp']:+.3f} | {r['unseen_severity_delta_oa_pp']:+.3f} | {r['held_out_families_delta_oa_pp']:+.3f} | {r['exact_clean_audit']} |")
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "Structural conclusion: the exact clean-preservation constraint transfers across CenterMamba, SpectralFormer, and SSRN-8 (81/81 passed audits).",
        "",
        "Utility conclusion: recovery utility is architecture-dependent. CenterMamba is positive in all three groups. SSRN-8 is positive in all three equal-scene aggregates but has a negative held-out-family scene mean on HongHu. SpectralFormer is positive for seen and unseen-severity masks, but its equal-scene held-out-family mean is slightly negative. These results do not support a uniform cross-architecture claim for held-out degradation-family recovery.",
        "",
        "Fold counts in the CSV are descriptive only: the independent inference unit remains the spatial fold after averaging the three initialization seeds.",
        "",
        "The final D3 mask-error sensitivity rerun remains a separate pending deliverable; this file is not the final freeze report.",
        "",
    ])
    (OUT / "CROSS_BACKBONE_RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "output": str(OUT), "clean_audit": "81/81"}, indent=2))


if __name__ == "__main__":
    main()
