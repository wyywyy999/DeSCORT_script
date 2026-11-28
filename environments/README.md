# Environment Records

This machine uses the `DeSCORT` environment with Python 3.9.15. `environment.yml` and `requirement.txt` record a full environment snapshot from the original server, including additional tools and known version-constraint conflicts; they are not cross-platform lock files. See the root README for creating an environment and installing PyTorch and DeepSpeed.

```bash
conda activate DeSCORT
python -m pip install -e .
```

Configure CUDA/DeepSpeed for the training machine separately. Backends such as scIB, R/rpy2, DESC/TensorFlow, GEARS, STATE, and UniMol2 use their respective original environments; do not put all of them into the minimal inference environment. Not all third-party method environments were recreated during reorganization.
