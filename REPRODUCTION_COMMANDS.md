# Reproduction commands and Stage 2 execution evidence

Commands below use preserved scripts. Full experiments require authorized upstream backbones, data, original split arrays, sealed runtime metadata, B0 weights and the expected CUDA environment.

## Setup

```bash
conda env create -f environment.yml
conda activate cma-reproducibility
python -m pip install --no-deps -e .
python -m cma init-workspace /path/to/cma-workspace --metadata-bundle /path/to/authorized-metadata
python -m cma doctor --workspace /path/to/cma-workspace
```

Set `CMA_CENTERMAMBA_CODE`, `CMA_SPECTRALFORMER_ROOT`, `CMA_WORKSPACE_ROOT` and, when needed, `CMA_OPTIONAL_MODELS_DIR`. Stage dataset, split and checkpoint files only after confirming their access terms.

## Final Binary+D3 protocol dispatch

The following dry-run forms were executed successfully. `--dry-run` prints arguments and does not launch model code:

```bash
python -m cma run centermamba train --workspace /path/to/cma-workspace --dry-run
python -m cma run centermamba evaluate --workspace /path/to/cma-workspace --dry-run
python -m cma run centermamba aggregate --workspace /path/to/cma-workspace --dry-run
python -m cma run spectralformer train --workspace /path/to/cma-workspace --dry-run
python -m cma run spectralformer evaluate --workspace /path/to/cma-workspace --dry-run
python -m cma run spectralformer aggregate --workspace /path/to/cma-workspace --dry-run
python -m cma run ssrn8 train --workspace /path/to/cma-workspace --dry-run
python -m cma run ssrn8 evaluate --workspace /path/to/cma-workspace --dry-run
python -m cma run ssrn8 aggregate --workspace /path/to/cma-workspace --dry-run
```

After assets and license terms are ready, remove `--dry-run` to run the existing train/evaluate/aggregate function. This preserves each original protocol and does not certify that current SF/SSRN linked updates equal their historical actual count.

## Preserved historical tools

The original CLIs are available through `python -m cma script <relative-script-path> --workspace <workspace> --extra <original-args>`. These help forms were executed; they do not run the experiment:

```bash
python -m cma script scripts/descriptor_binary_final.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/run_final_d3_cross_arch.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/run_gate_decomposition_ablation.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/evaluate_gate_decomposition_ablation.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/run_soft_preservation_baseline.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/evaluate_soft_preservation_baseline.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/evaluate_main_comparison_fixed_grid.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/evaluate_final_d3_mask_error_sensitivity.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/prepare_salinas_envi.py --workspace /path/to/cma-workspace --extra --help
python -m cma script scripts/build_independent_spatial_replication_splits.py --workspace /path/to/cma-workspace --extra --help
```

P0/B5 and NewPaired original scripts remain available, with their development-validation status and original guard dependencies. Old D8 and P0 methods are not aliases for final D3.

## Low-cost checks executed in Stage 2

- PASS — `top-level CLI`
- PASS — `installed console CLI`
- PASS — `dependency/path availability`
- PASS — `archive hashes`
- PASS — `path and dispatch tests`
- PASS — `centermamba train dry-run`
- PASS — `centermamba evaluate dry-run`
- PASS — `centermamba aggregate dry-run`
- PASS — `spectralformer train dry-run`
- PASS — `spectralformer evaluate dry-run`
- PASS — `spectralformer aggregate dry-run`
- PASS — `ssrn8 train dry-run`
- PASS — `ssrn8 evaluate dry-run`
- PASS — `ssrn8 aggregate dry-run`
- PASS — `scripts/descriptor_binary_final.py help`
- PASS — `scripts/run_final_d3_cross_arch.py help`
- PASS — `scripts/run_gate_decomposition_ablation.py help`
- PASS — `scripts/evaluate_gate_decomposition_ablation.py help`
- PASS — `scripts/run_soft_preservation_baseline.py help`
- PASS — `scripts/evaluate_soft_preservation_baseline.py help`
- PASS — `scripts/evaluate_main_comparison_fixed_grid.py help`
- PASS — `scripts/evaluate_final_d3_mask_error_sensitivity.py help`
- PASS — `scripts/prepare_salinas_envi.py help`
- PASS — `scripts/build_independent_spatial_replication_splits.py help`
- PASS — `experiments/cma_p0_review/run_p0.py help`
- PASS — `experiments/cma_d3_new_paired_ablation/run_paired_ablation.py help`

No planned CLI/interface checks were blocked.

The separate `examples/synthetic_smoke.py` passed on CPU (Python 3.11.9, PyTorch 2.1.2+cpu, NumPy 1.26.4). It exercises the final adapter classes, the true SSRN-8 module on generated tensors, training-center normalization, patch extraction and deterministic fixed-grid corruption. No original CenterMamba/SpectralFormer source, data, checkpoint, CUDA extension or formal experiment was loaded.

Archive verification (`python evaluation/inspect_archives.py --verify`) passed for the included CSV bytes and row counts; it performs no metrics aggregation or inference. Run `python -m unittest discover -s tests -p 'test_*.py'` for the workspace/path/dispatch unit checks.

## Not tested

Full CenterMamba and SpectralFormer forward passes, CUDA extension build/runtime, real ENVI input, historical checkpoint loading, actual training, real-data evaluation and complete archive-to-source execution binding. These depend on separate code/data/checkpoint/license availability. No formal model was trained or evaluated during Stage 2.
