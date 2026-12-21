"""Resume-safe launcher for the sealed 27-unit HIIL training matrix."""
from __future__ import annotations

from cma_paths import workspace_root, resolve_asset_path, external_root

import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_phase10_sensor_response import PROJECT_ROOT
from seal_hiil_baseline_protocol import validate


SCENES = ("hanchuan", "honghu", "salinas")
FOLDS = ("rep_fold_1", "rep_fold_2", "rep_fold_3")
SEEDS = (20260911, 20260912, 20260913)
ROOT = resolve_asset_path(PROJECT_ROOT / "runs/jprs_hiil_formal")


def completed(scene: str, fold: str, seed: int) -> bool:
    directory = resolve_asset_path(ROOT / scene) / fold / f"init_{seed}"
    reports = sorted(directory.glob("*/validation_report.json"))
    valid = []
    for report in reports:
        document = json.loads(report.read_text(encoding="utf-8"))
        if (
            document.get("status") == "COMPLETED_VALIDATION_ONLY"
            and document.get("scope") == "formal_training"
            and int(document.get("steps", -1)) == 4800
            and document.get("test_data_accessed") is False
        ):
            valid.append(report)
    if len(valid) > 1:
        raise ValueError(f"Duplicate completed HIIL units: {(scene, fold, seed)}")
    return len(valid) == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard selection")
    protocol = validate()
    units = [(scene, fold, seed) for scene in SCENES for fold in FOLDS for seed in SEEDS]
    units = [unit for index, unit in enumerate(units) if index % args.num_shards == args.shard_index]
    state_path = protocol_path = resolve_asset_path(PROJECT_ROOT / "final_evidence/jprs_revision/hiil_baseline_v1") / f"training_state_shard_{args.shard_index}.json"
    for index, (scene, fold, seed) in enumerate(units, start=1):
        if completed(scene, fold, seed):
            print(json.dumps({"status": "SKIP_COMPLETED", "scene": scene, "fold": fold, "seed": seed}), flush=True)
            continue
        state_path.write_text(json.dumps({
            "status": "RUNNING", "protocol_sha256": protocol["manifest_sha256"],
            "shard_index": args.shard_index, "num_shards": args.num_shards,
            "unit_index": index, "unit_count": len(units), "scene": scene, "fold": fold, "seed": seed,
        }, indent=2) + "\n", encoding="utf-8")
        command = [
            sys.executable, "-u", str(resolve_asset_path(PROJECT_ROOT / "scripts/run_hiil_spatial_baseline.py")),
            "--scene", scene, "--fold", fold, "--init-seed", str(seed),
            "--steps", "4800", "--scope", "formal_training", "--output-root", str(ROOT),
        ]
        print(json.dumps({"status": "START", "index": index, "total": len(units), "unit": [scene, fold, seed]}), flush=True)
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    remaining = [unit for unit in units if not completed(*unit)]
    state_path.write_text(json.dumps({
        "status": "COMPLETED" if not remaining else "INCOMPLETE",
        "protocol_sha256": protocol["manifest_sha256"], "shard_index": args.shard_index,
        "num_shards": args.num_shards, "completed": len(units) - len(remaining),
        "required": len(units), "remaining": remaining,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "units": len(units)}), flush=True)


if __name__ == "__main__":
    main()

