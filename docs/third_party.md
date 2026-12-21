# External code and licensing

| Component | Included material | Preparation / license status |
|---|---|---|
| Original CMA and engineering wrappers | Copied original source and new path/CLI plumbing | License to be chosen by authors/rightsholders |
| SSRN | Existing PyTorch adaptation | MIT at reference commit `94689c23b5400bfe61b928d9275a3fab31f90867`; complete copyright/permission/disclaimer retained |
| CenterMamba | Interface wrapper only | Official https://github.com/zhang2508/CenterMamba; upstream code not bundled; set `CMA_CENTERMAMBA_CODE` to its `code/` directory |
| SpectralFormer | Interface wrapper only | Official https://github.com/danfenghong/IEEE_TGRS_SpectralFormer; upstream README declares GPLv3; set `CMA_SPECTRALFORMER_ROOT` to an authorized checkout |
| HIIL | Original experiment callers, no implementation | Official source and the precise integration dependency are listed in `THIRD_PARTY_PENDING.md`; authorized local module can be exposed through `CMA_OPTIONAL_MODELS_DIR` |
| selective_scan | No source, binary or extension | Use the separately authorized CenterMamba installation; component license/notice coverage remains pending |

CenterMamba's original `legacy_explicit` policy is retained for the relevant frozen sources. SpectralFormer retains CAF, near-band 3, width 64, depth 5, heads 4 and the original LayerNorm-plus-linear head. SSRN retains patch 7, width 24, dropout in frozen evaluation mode and its original linear head. These interface wrappers are not replacement backbone implementations.

SSRN upstream: https://github.com/zilongzhong/SSRN/tree/94689c23b5400bfe61b928d9275a3fab31f90867. The MIT notice does not authorize redistribution of datasets, pretrained weights or other components. Python dependencies in requirements/environment are installed independently under their own licenses and are not vendored.

SpectralFormer has deliberately not been copied while release obligations are unresolved. GPLv3 redistribution of a covered/combined work requires an appropriate compatible licensing decision, preservation of notices and the license text, identification of modifications, and provision of Complete Corresponding Source as required by the chosen conveyance method. Providing it as an external runtime dependency does not by itself decide whether a later combined distribution is covered. Do not declare the whole candidate MIT or use dynamic imports as a claimed license exemption. See https://www.gnu.org/licenses/gpl-3.0.html.
