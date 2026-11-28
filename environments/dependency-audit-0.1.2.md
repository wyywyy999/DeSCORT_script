# DeSCORT 0.1.2 Dependency Audit

Subsequent correction: version 0.1.3 added `python-dateutil>=2.9.0.post0,<3` and introduced separate steps for downloading the test package and installing dependencies from production PyPI. The original 0.1.2 audit findings are retained below; environment snapshots remain historical records.

Audit date: 2026-11-04. Scope: published TestPyPI 0.1.2 metadata, the corresponding local wheel/sdist, `pyproject.toml`, environment snapshots in this directory, and the installation log supplied by the user. This audit did not modify an existing Conda environment or publish another release.

## 1. Dependencies Used by the Published Package

SHA256 hashes for both TestPyPI 0.1.2 distribution files matched their local counterparts in `dist/testpypi/0.1.2`. The wheel's `Requires-Dist` entries matched `pyproject.toml`: 24 default dependencies plus optional DeepSpeed.

Installation did not read `environment.yml` or `requirement.txt`, and the wheel did not include `environments/`. The package declares version ranges, not an exact reproduction of the original experimental environment. Differences between installed versions in the user's log and the snapshots follow from that installation strategy.

| Package | Environment snapshot | 0.1.2 requirement | User installation log | Assessment |
|---|---|---|---|---|
| NumPy | 1.23.5 | >=1.23,<2 | 1.26.4 | Satisfies the release constraint; replacing the existing 2.0.2 is expected |
| pandas | 2.3.3 | >=2.0,<3 | 2.3.3 | Satisfies the release constraint |
| Transformers | 4.51.3 | >=4.51.3,<4.52 | 4.51.3 | Satisfies the release constraint |
| datasets | 4.0.0 | >=4,<5 | 4.5.0 | Satisfies the release constraint, but differs from the snapshot |
| AnnData | 0.10.8 | >=0.10,<0.12 | 0.10.9 | Satisfies the release constraint |
| scikit-learn | 1.1.3 | >=1.6 | 1.6.1 | The logged version satisfies the constraint; the snapshot does not |
| Scanpy | 1.9.3 | >=1.10,<1.12 | 1.10.3 | The logged version satisfies the constraint; the snapshot does not |
| python-dateutil | 2.9.0.post0 | No direct constraint; transitive dependency | 3.9.0 | Conflicts with the installed botocore requirement |
| PyTorch | 2.7.0 | >=2.7,<3 | Not listed in this log excerpt | This excerpt alone cannot establish the installed version or CUDA build |

Sources: [TestPyPI 0.1.2 metadata](https://test.pypi.org/pypi/descort/0.1.2/json), local `pyproject.toml`, and the two environment files in this directory.

## 2. Confirmed Installation Conflict and Index Provenance

The logged `botocore==1.42.84` requires `python-dateutil>=2.1,<3.0.0`, but installation produced `python-dateutil==3.9.0`, violating that constraint.

At audit time, production PyPI's `/pypi/python-dateutil/3.9.0/json` returned 404, while the corresponding TestPyPI endpoint existed. Combined with the user's dual-index command, this indicates that the candidate came from the test index. Without an installation report or original download URLs, the source of every other logged package cannot be established individually.

`--extra-index-url` does not mean that pip searches the second index only when the first has no match. pip considers candidates from all configured indexes. A higher-version test package may be selected if it satisfies the dependency range. The direct fix for this conflict was to restore production PyPI's `python-dateutil==2.9.0.post0`:

```bash
conda activate DeSCORT
python -m pip install --index-url https://pypi.org/simple/ 'python-dateutil==2.9.0.post0'
python -m pip check
python -c "import descort, torch; from descort import DeSCORTConfig, DeSCORTForPerturbPrediction; print(descort.__version__, torch.__version__, torch.cuda.is_available())"
```

The log reports that DeSCORT installed successfully, but this does not establish that the whole environment passed dependency checks. `pip check` validates declared constraints among installed packages, and model import checks establish basic imports in the current environment. Neither substitutes for running the complete task.

Sources: [botocore 1.42.84 metadata](https://pypi.org/pypi/botocore/1.42.84/json), [TestPyPI dateutil 3.9.0 metadata](https://test.pypi.org/pypi/python-dateutil/3.9.0/json), [production PyPI dateutil 2.9.0.post0](https://pypi.org/project/python-dateutil/2.9.0.post0/), [pip candidate selection across indexes](https://pip.pypa.io/en/stable/cli/pip_install/#finding-packages), and [pip check](https://pip.pypa.io/en/stable/cli/pip_check/).

## 3. Confirmed Inconsistencies in the Original Environment Snapshot

These findings were checked against official package metadata applicable to Python 3.9. Only verified entries are listed; this is not an exhaustive audit of the complete snapshot.

| Conflict | Evidence |
|---|---|
| `chex==0.1.90` with `numpy==1.23.5` | Chex requires `numpy>=1.24.1` |
| `decoupler==1.8.0` with `numba==0.56.3` | decoupler requires `numba>=0.60.0,<0.61.0` |
| Snapshot `scikit-learn==1.1.3` versus DeSCORT 0.1.2 | The release requires `scikit-learn>=1.6` |
| Snapshot `scanpy==1.9.3` versus DeSCORT 0.1.2 | The release requires `scanpy>=1.10,<1.12` |

The first two are internal snapshot inconsistencies; the other two are mismatches between the snapshot and the release requirements audited here. The user's logged NumPy 1.26.4, Numba 0.60.0, scikit-learn 1.6.1, and Scanpy 1.10.3 do not have the specific combinations above. Other packages still require checking with `pip check` in the actual environment.

Sources: [Chex 0.1.90 metadata](https://pypi.org/pypi/chex/0.1.90/json), [decoupler 1.8.0 metadata](https://pypi.org/pypi/decoupler/1.8.0/json), DeSCORT release metadata, and local environment files. Running `pip install -r environments/requirement.txt` in the current environment is therefore not recommended as a fix for this incident; it could reintroduce known conflicts.

## 4. Installation and Validation Boundaries

At the time of this audit, the root README was changed to download a specific DeSCORT wheel from TestPyPI using `pip download --no-deps`, then install that local wheel and its dependencies using production PyPI. This avoided searching both indexes together. The audit did not change release dependency ranges or republish TestPyPI. Consult the current root README for current installation instructions.

Earlier release validation covered package building, Twine checks, remote hashes, installation without dependencies into a temporary directory, and model imports in the existing DeSCORT environment. It did not install and run every dependency in a fresh environment. The mixed-index issue exposed by the user's installation log was outside that validation scope.

The audit did not modify the server's existing environment. The user's installation might have been on another machine or in another Conda environment, so full compatibility must be checked in that environment with `python -m pip check` and actual task runs.
