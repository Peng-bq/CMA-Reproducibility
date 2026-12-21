
# CMA: Clean-Safe Missing-Band Adaptation

Official implementation of:

**Parameter-Efficient Function-Preserving Adaptation of Frozen Hyperspectral Classifiers under Missing Spectral Observations**

## Overview

Clean-Safe Missing-Band Adaptation (CMA) is a parameter-efficient framework for adapting frozen hyperspectral image classifiers to incomplete spectral observations while preserving their established classification function on complete inputs under the stated preservation conditions.

CMA integrates three components:

- Preservation-constrained classifier adaptation.
- Compact spectral availability encoding.
- Availability-conditioned residual compensation with binary gating.

The framework supports three representative backbone architectures: CenterMamba, SpectralFormer, and SSRN-8.

## Method

CMA introduces a lightweight residual adapter between a frozen feature extractor and its original classification head.

The three-dimensional spectral availability descriptor (D3) encodes:

- Missing-band fraction.
- Normalized number of missing spectral segments.
- Normalized maximum missing spectral segment length.

The residual adapter follows the architecture:

```text
Linear(F + 3, 16)
        |
       GELU
        |
Linear(16, F)
        |
Binary Availability Gate
        |
Residual Addition
        |
Frozen Classification Head
```

The binary gate structurally suppresses residual compensation for correctly declared complete spectral observations. The backbone and classification head remain frozen in evaluation mode during adaptation.

The final affine layer of the adapter is initialized to zero.

In the reference implementation, the D3 descriptor is selected from the original descriptor using zero-based indices `[0, 2, 3]`. The residual is evaluated before multiplication by the binary gate.

| Backbone | Patch Size | Feature Dimension | Trainable CMA Parameters |
|---|---:|---:|---:|
| CenterMamba | 11 × 11 | 64 | 2,176 |
| SpectralFormer | 11 × 11 | 64 | 2,176 |
| SSRN-8 | 7 × 7 | 24 | 856 |

## Repository Structure

```text
CMA-Reproducibility/
├── cma/                # CMA implementation and command-line interface
├── baselines/          # Baseline interfaces
├── configs/            # Experiment configurations
├── datasets/           # Dataset preparation utilities
├── docs/               # Documentation
├── evaluation/         # Evaluation and result inspection
├── examples/           # Synthetic examples
├── experiments/        # Experimental protocols
├── licenses/           # Third-party license notices
├── models/             # Model interfaces
├── results/            # Archived experimental results
├── scripts/            # Reference experiment entry points
├── src/                # Supporting source code
├── tests/              # Engineering tests
├── training/           # Training utilities
├── environment.yml
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── CITATION.cff
└── README.md
```

## Installation

Python 3.10 is recommended. The reference CUDA environment targets Linux, PyTorch 2.1.2, and CUDA 11.8.

Clone the repository:

```bash
git clone https://github.com/Peng-bq/CMA-Reproducibility.git
cd CMA-Reproducibility
```

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate cma-reproducibility
python -m pip install --no-deps -e .
```

Check the command-line interface:

```bash
python -m cma --help
```

Alternatively, install a device-appropriate PyTorch 2.1.2 distribution and the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

CUDA extension installation depends on the external CenterMamba implementation and its selective-scan dependencies.

The full CUDA environment has not been independently recreated during preparation of this repository.

## Quick Start

A synthetic-data example is provided to demonstrate the CMA implementation without downloading hyperspectral datasets or pretrained backbone checkpoints.

```bash
python examples/synthetic_smoke.py
```

This example is intended as an engineering demonstration rather than a reproduction of the reported classification accuracy.

## Datasets

The experiments use three hyperspectral image classification benchmarks:

| Dataset | Spectral Bands |
|---|---:|
| WHU-Hi HanChuan | 274 |
| WHU-Hi HongHu | 270 |
| Salinas corrected | 204 |

Datasets must be obtained from their original providers subject to the applicable access and distribution terms.

- WHU-Hi: https://rsidea.whu.edu.cn/
- Salinas: https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

Dataset readers, Salinas conversion utilities, and buffered spatial splitting tools are provided.

The preprocessing protocol uses training-center statistics, reflection padding, spatial separation, and explicit spectral availability masks.

For additional preparation instructions, see [Dataset Documentation](docs/datasets.md).

## Backbone Preparation

CMA operates at the feature interface of pretrained hyperspectral classifiers.

### CenterMamba

Official upstream repository:

https://github.com/zhang2508/CenterMamba

Provide an authorized external implementation and the required selective-scan dependencies through:

```text
CMA_CENTERMAMBA_CODE
```

### SpectralFormer

Official upstream repository:

https://github.com/danfenghong/IEEE_TGRS_SpectralFormer

Configure the external implementation through:

```text
CMA_SPECTRALFORMER_ROOT
```

### SSRN-8

The relevant SSRN interface is included with its original upstream MIT copyright and license notice.

See [Third-Party Documentation](docs/third_party.md) for additional configuration instructions.

Original datasets, sealed split files, frozen B0 checkpoints, and trained checkpoints are external assets and are not bundled with this repository.

Required asset paths are specified in:

```text
configs/asset_requirements.json
```

## Training

Create an independent experiment workspace:

```bash
python -m cma init-workspace /path/to/cma-workspace \
    --metadata-bundle /path/to/authorized-metadata
```

The metadata bundle is an external, author-supplied asset containing the historical manifests and path mappings required by the preserved experiment entry points. It is not included in this repository.

Inspect the workspace configuration:

```bash
python -m cma doctor --workspace /path/to/cma-workspace
```

Preview the CenterMamba training command:

```bash
python -m cma run centermamba train \
    --workspace /path/to/cma-workspace \
    --dry-run
```

Once all required external assets and dependencies are available, remove `--dry-run` to execute the training entry point.

The corresponding backbone identifiers are:

- `centermamba`
- `spectralformer`
- `ssrn8`

Each backbone follows its corresponding experiment configuration.

## Evaluation

Preview the evaluation commands:

```bash
python -m cma run centermamba evaluate \
    --workspace /path/to/cma-workspace \
    --dry-run

python -m cma run spectralformer evaluate \
    --workspace /path/to/cma-workspace \
    --dry-run

python -m cma run ssrn8 evaluate \
    --workspace /path/to/cma-workspace \
    --dry-run
```

Remove `--dry-run` after preparing the required checkpoints and external assets.

The evaluation protocol includes:

- Complete-input logit preservation.
- Prediction consistency.
- Seen missing-band conditions.
- Unseen missing-band severity.
- Held-out missingness conditions.

CenterMamba uses five controlled mask seeds. SpectralFormer and SSRN-8 use initialization-keyed mask realizations following their respective evaluation protocols.

## Main Results

The following results summarize the archived overall accuracy improvements relative to the corresponding frozen classifiers.

All accuracy differences are reported in percentage points.

| Backbone | Seen | Unseen Severity | Held-out (5) | Complete-Input Preservation |
|---|---:|---:|---:|---:|
| CenterMamba | +7.589 | +5.393 | +4.291 | 27/27 |
| SpectralFormer | +1.007 | +0.799 | -0.034 | 27/27 |
| SSRN-8 | +2.411 | +2.134 | +1.349 | 27/27 |

The reported historical evaluations show zero maximum and mean absolute logit differences and no top-1 prediction changes on correctly declared complete inputs across the 81 evaluated model instances.

CenterMamba recovery estimates are post-selection evaluations, as described in the manuscript.

## Archived Results

The repository preserves selected experimental summaries and evaluation records:

- `results/archived/`: Historical experiment summaries.
- `results/development/`: Development-validation experiments.
- `results/smoke/`: Synthetic engineering tests.

Inspect the available archives:

```bash
python -m cma archives
```

Verify archived CSV files:

```bash
python evaluation/inspect_archives.py --verify
```

Archive verification checks recorded file hashes and row counts. It does not execute model inference or independently reproduce the reported accuracy.

Historical experiment protocols, including D8 gate variants, interpolation baselines, descriptor comparisons, and explicit routing controls, are maintained separately from the final Binary+D3 CMA method.

## Reproducibility

Detailed instructions are available in:

- [Reproduction Guide](docs/reproduction.md)
- [Verified Commands](REPRODUCTION_COMMANDS.md)
- [Dataset Documentation](docs/datasets.md)
- [Third-Party Documentation](docs/third_party.md)
- [Experiment Mapping](docs/experiment_mapping.md)
- [Known Limitations](docs/known_limitations.md)

The repository has been checked through Python syntax validation, configuration parsing, command-line dry runs, archive integrity checks, and a CPU-based synthetic smoke test.

Full reproduction of the historical experiments requires the corresponding external data, backbone implementations, checkpoints, and experiment metadata.

Historical execution settings that could not be independently authenticated are distinguished from the supplied runnable configurations in the experiment documentation.

## License

The original CMA implementation and author-developed code are released under the MIT License. See [LICENSE](LICENSE).

Third-party components retain their respective copyright and license terms.

The original SSRN MIT License is preserved in:

[licenses/SSRN-MIT.txt](licenses/SSRN-MIT.txt)

CenterMamba, HIIL, unresolved selective-scan components, and SpectralFormer are external dependencies and are not bundled.

The CMA license does not grant redistribution rights for third-party datasets, pretrained models, or trained checkpoints.

## Citation

If you use this work in your research, please cite:

**Parameter-Efficient Function-Preserving Adaptation of Frozen Hyperspectral Classifiers under Missing Spectral Observations**

Citation metadata is provided in [CITATION.cff](CITATION.cff).

## Contact

Binqing Peng

Xinjiang University, China
