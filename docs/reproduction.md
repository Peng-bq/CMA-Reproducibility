# Reproduction workflow

Use the editable source checkout and a fresh workspace. Source/configuration files live in the checkout; model/data/runtime I/O belongs to the workspace. `cma init-workspace` requires an empty directory and writes a `.cma_workspace` marker. The launcher requires that marker and never initializes an existing research project in place.

## External assets

The repository contains original YAML configuration files and lists of required metadata, splits and checkpoints. It does not contain data, normalization caches, weights, split-coordinate arrays, the unpublished runtime metadata bundle or unresolved third-party code. Obtain the necessary permissions and assets from the authors/providers.

The author review handoff includes a separate private metadata directory outside this candidate. `--metadata-bundle` verifies the listed metadata hashes before copying them to the new workspace. These files preserve their original contents and seals. `local_paths.json` maps original path prefixes to the new workspace without rewriting the manifests. It is a local file excluded by `.gitignore`.

`CMA_WORKSPACE_ROOT` selects the runtime root. `CMA_PATH_MAP` optionally selects an alternative local JSON file with `{"prefixes": {"<original-root>": "${CMA_WORKSPACE}"}}`. Longest prefix wins. A local mapping can also route data to an authorized external data directory. No private server address is embedded in the candidate. Staged configs take precedence over repository fallbacks; their method values are unchanged.

| Workspace path | Purpose |
|---|---|
| `configs/` | Exact supplied dataset and experiment YAMLs |
| `data/` | User-provided ENVI cubes/labels and wavelength resources |
| `runs/spatial_replication/.../split.npz` | Original CenterMamba splits |
| `reports/cross_backbone/splits/.../split.npz` | Original SF/SSRN splits |
| `runs/.../*.pt` | Original B0/comparator checkpoints, where required |
| `final_evidence/...` | Sealed protocol metadata and newly requested runner outputs |

`configs/asset_requirements.json` enumerates the exact final D3 B0, split and final-checkpoint locations for 81 units. Recorded byte hashes and semantic split digests are labeled separately. `configs/runtime_metadata_requirements.json` lists the seven core metadata files. Historical baseline/development entry points additionally need their own seals, checkpoints and original runtime artifacts; those are not inferred from final-D3 metadata.

## Separate protocols

CenterMamba final D3 uses the three `spatial_confirmation.yaml` configs: AdamW, lr 1e-3, weight decay 1e-4, batch 16, 4,800 updates, nominal 85/7.5/7.5 clean/Random-30/Contiguous-20 mixture. Its initializations are 20260911/12/13 and controlled mask seeds are 927639112, 965152041, 1242469985, 174464845 and 172390014.

SF final D3 currently links AdamW, lr 1e-3, weight decay 1e-4, batch 16 and 400 updates. SSRN links lr 3e-3 and 400 updates with the same weight decay/batch. Both use one initialization-keyed controlled mask per patch and condition. Their B0 settings and split identities remain separate from CenterMamba. The manuscript Table 3 reports a shared 4,800-update, lr 1e-3 setup; actual historical SF/SSRN D3 optimizer counts are NOT_VERIFIED. Current settings are runnable source settings, not certification of those earlier trajectories.

Five-condition held-out summaries weight the five conditions equally; three-family summaries first average within families. Do not substitute either for the other. The old Gate summary CSV uses the latter, while manuscript Table 9 retains the former; its table-source transcription is included separately. Original unit-level records remain external rather than regenerated.

## Training, evaluation and aggregation

`python -m cma run <target> <action> --workspace <workspace> --dry-run` prints the exact preserved entry point. After all required assets are staged, remove `--dry-run` to execute. The launcher does not alter steps, losses, sampling, masks, metrics, original assertions or numerical tolerances. Use `--extra` for the original script's own arguments; do not redefine a formal protocol merely to run a smoke test.

The `script` command exposes the unchanged historical argument interface for any included script. For example, Gate's three trained arms and full learned-gate reuse remain available through the original scripts. See `REPRODUCTION_COMMANDS.md` for tested help interfaces and conditional examples.

Some original seals bind source-byte hashes or depend on historical artifacts. Path plumbing necessarily changes integration-file hashes; an original byte-hash assertion may therefore require the corresponding original artifact. Such assertions have not been disabled or relaxed. This is recorded as an operational limitation of those archived entry points, not a reason to change the method or rerun formal research in this stage.

Archive CSV inspection is independent of model execution. New model outputs go to the workspace. Newly executed synthetic checks are explicitly labeled under `results/smoke/`; they do not authenticate published accuracy or GPU behavior.
