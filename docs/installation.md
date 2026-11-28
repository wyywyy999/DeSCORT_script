# Installation and Environment

Run commands from the new repository root; the original project does not need to be changed.

```bash
python -m pip install -e .
python -c 'from descort import DeSCORTConfig, DeSCORTForContrastiveLM; print(DeSCORTConfig().model_type)'
```

Since source version 0.1.1, the default installation includes training, pycytominer preprocessing, virtual-cell, mAP, Scanpy, and biological-analysis dependencies. Use `python -m pip install .` for a regular installation; `-e` links the local source for development. The old `train`, `preprocess`, `vc`, and `analysis` extras remain for compatibility. Install DeepSpeed separately or through `.[distributed]`. Keep Transformers on the 4.51 series to match the current model interfaces. TestPyPI 0.1.8 includes these dependencies by default as well; see the root README for installation commands.

Batch correction requires method-specific backends such as `bbknn`, `harmonypy`, `scanorama`, `mnnpy`, and `desc`. scIB evaluation requires `scib`; kBET additionally depends on R / rpy2 and the corresponding experimental environment. These are not mandatory dependencies of the base installation. Each adapter loads its backend only when the method runs.

Reuse the existing environment on this machine:

```bash
conda activate DeSCORT
python -c 'import descort; print(descort.__version__)'
```

For an isolated installation, use `python -m venv --system-site-packages /tmp/descort-check`, then install the repository using that environment's pip. Without network access, if build dependencies are already available, use `--no-build-isolation --no-deps` to check packaging and imports. This validates installation against existing dependencies, not fresh dependency resolution from the network.

Multi-GPU training uses `configs/deepspeed/zero2.json`, derived from the original project's ZeRO-2 configuration. GPU count, CUDA, and bf16 support depend on the actual training machine. Minimal CPU examples do not enable DeepSpeed.

If Scanpy/Numba reports `no locator available` in a restricted or read-only environment, set a writable cache directory before running:

```bash
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/descort-numba-cache"
```
