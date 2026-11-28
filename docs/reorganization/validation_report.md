# Reorganization Validation Report

Validation date: 2026-11-02. New copy: `DeSCORT/other_model/DeSCORT`.

This historical report records checks performed during the initial reorganization. It is not a validation report for every subsequent release; referenced scripts and artifacts may have changed since that date.

| Check | Result | Evidence |
|---|---|---|
| Original-project protection | SHA-256 matches for all 2,880 original files; original timestamps restored | `original_restoration_check.json`, `original_files.json` |
| Original regression suite run in the new copy | 46 / 46 passed | `checks/unit_tests.log` |
| Model and numerical core preservation | 9 core modules byte-identical to the originals | `numerical_preservation.json` |
| Shared embedding function | Function AST matches the original extraction implementation | `numerical_preservation.json` |
| Three embedding tutorial entry points | Identical output values for the same small model and inputs | `checks/embedding_parity.log` |
| Minimal CPU pipeline | 3 synthetic Parquet rows → random-model save/load → 3×16 embeddings; finite values and matching metadata | `checks/minimal_embedding.log` |
| CLI execution from a different working directory | All 44 Python entry points passed `--help` from `/tmp` | `cli_checks.json` |
| Installation package | Wheel built and installed in an isolated `/tmp` venv; model/config/evaluation APIs imported outside the source tree | `checks/wheel_build.log`, `checks/wheel_install.log` |
| Package contents | Only descort and package metadata; no tutorial data, historical model copies, or checkpoints | `structural_checks.json` |
| Syntax, documentation links, and configuration | Python/Bash checks passed, no broken local reorganization-document links; argv spaces preserved and undefined path variables rejected | `structural_checks.json` |
| Resource index | 127 local resources; SHA-256 for small files without reading large-file payloads | `../../resources/manifest.json` |
| Architecture figure | assets/workflow.png byte-identical to the supplied original | `structural_checks.json` |

Tests used existing dependencies, including Python 3.9.15, PyTorch 2.7.0, and Transformers 4.51.3. The isolated venv shared installed dependencies and received the newly built wheel; dependencies were not freshly installed from the network. Its older bootstrap setuptools did not support project metadata, so the wheel was built with the existing setuptools 69.5.1 environment and installed into the isolated venv.

The first mAP `--help` check failed because Numba's cache directory was not writable in the restricted environment. It passed after setting `/tmp/descort-numba-cache`. The installation guide records this setting; metric formulas were not changed for this issue.

The original suite had one provenance-fixture error. Fields were added only to the fixture in the new copy, and the original file was restored. Model or metric assertions were not relaxed to hide the error.

Unverified scope: actual GPU training, complete paper datasets, all third-party baseline training, redrawing every paper figure, and scientific performance. The checks established working imports, entry-point wrappers, core regressions, and small inference pipelines after reorganization, not full reproduction of the paper's results.

The original-file recheck command recorded at that time was:

```bash
python scripts/check_original_integrity.py
```
