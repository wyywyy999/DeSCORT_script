# Reorganization Scope and Original-Project Protection

Reorganization date: 2026-11-02. All final new code was placed under `DeSCORT/other_model/DeSCORT`.

This is a historical record of the initial reorganization. Some documented scripts and files have since been removed or updated; consult current tutorial entry points for running the project.

Changes had been made in the original directory before the user clarified the destination requirement. Those files were subsequently restored from a pre-reorganization snapshot and checked individually using SHA-256. `original_restoration_check.json` records 2,880 files with zero differences; `original_files.json` lists the originals. Original code, data, models, and results remained in place.

The new copy implemented:

- Packaging with a src layout, optional dependencies, `import descort`, and required `__init__.py` files.
- `model/modeling_descort.py` as the canonical model implementation; other historical versions were archived for traceability.
- Three identical embedding-extraction implementations consolidated into `embedding.extract`, broken mAP imports corrected, and shared training log callbacks consolidated into `training`.
- Four virtual-cell workflows based on the original `06_vc_new` entry points, and biological Python/Bash workflows based on `07_biological_new`, retaining their algorithms and task responsibilities.
- Source lookup relative to entry-point files, argument forwarding through the then-existing generic `run.sh` wrappers, and inspectable commands supplied by JSON profiles.
- `main()` and path arguments for batch-effect scripts, with lazy backend loading; model forward passes, losses, and metric formulas were not rewritten.
- The architecture figure, installation/format/model/reproducibility documentation, resource and baseline provenance manifests, and synthetic CPU examples.

`migration_map.json` records **source correspondences for the new copy**, not a claim that original files were moved or deleted. Historical notebooks, ablations, baselines, checkpoints, and results were not automatically deleted based on their names or copied wholesale into the new repository.

The original pre-reorganization test suite ran 46 tests, with one failure caused by missing newly required provenance fields in an output fixture. Only the new copy's fixture was completed and metadata persistence verified; the original test file was restored. See `validation_report.md` for the new copy's initial checks.

Items requiring actual project materials or compute remained: public data and weight URLs, author citations and licensing, full GPU training and paper-metric reproduction, all third-party environments, and rerunning every paper figure. Directory reorganization alone did not resolve them.

At the time of reorganization, `python scripts/check_original_integrity.py` provided a read-only original-file check. The initial download wrappers added `main()`, explicit output directories, and `--dry-run` while retaining original sources and default selections; no actual download was performed during that validation. These statements describe the historical implementation, not a guarantee that current download scripts expose the same options.
