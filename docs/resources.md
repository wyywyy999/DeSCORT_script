# External Resources

See [resources/README.md](../resources/README.md) and the machine-readable [manifest](../resources/manifest.json). The original `common_files` directory remains in place; large embedding files are not copied.

In the new copy, `PROJECT` points to the new repository. Shared biological modules allow resource/workspace roots to be overridden through `DESCORT_RESOURCE_ROOT` and `DESCORT_WORKSPACE_ROOT`. In the current nested layout, defaults can locate the original project's `common_files` and the CellPainting workspace for read-only reuse.

Other preprocessing and training entry points still receive resource paths through the CLI. Do not assume that the new directory contains all original data. Record source versions for CORUM/STRING, GO/KEGG, manual pathway annotations, and ESM2/Morgan/UniMol2 resources with each experiment. Without an offline gene-set JSON, biological analysis may retrieve and cache Enrichr libraries; supply a fixed library snapshot for offline reproduction.
