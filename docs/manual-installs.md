# Manual-Install Packages

Several scientific packages have incompatible transitive dependency pins
(numpy, scikit-learn, tensorflow) that prevent them from coexisting in a
single `uv`/`pip` environment. They are **not** listed in `pyproject.toml`
and each needs an environment of its own.

The core pipeline (`uv sync --extra dev`) works without any of these.

For the three that the pipeline uses (CASCADE, FISSA, keypoint-MoSeq), the EC2
launcher of the stage builds the environment on the machine; nothing has to be
installed by hand for a normal run ([runbook.md](runbook.md), sections 5.6 and
5.7). The recipes here are for running one of them on a local machine.

---

## Packages

| Package | Issue | How it is installed |
| --- | --- | --- |
| **CASCADE** (`cascade2p`) | Not on PyPI; the released package pins `tensorflow==2.3` (Python 3.8) | From the source repository with TensorFlow 2.15 or later and `tf-keras`: recipe below. On EC2: `scripts/launch_cascade_ec2.py` |
| **FISSA** >=1.0 | Pins `scikit-learn<1.2` | Python 3.10 venv with `numpy==1.23.5 scipy==1.9.3 scikit-learn==1.1.3 fissa h5py tifffile`, as in `scripts/launch_stage4_fissa_ec2.py`; used through `scripts/fissa_bridge.py` |
| **keypoint-MoSeq** >=0.6 | Pins `numpy<=1.26` | `docker/kpms.Dockerfile`, built on the machine by `scripts/launch_kpms_ec2.py` |
| **brainrender** | `brainglobe-atlasapi` 3 changes the atlas format | [injection-sites.md](injection-sites.md) |
| **vame-py** >=0.12 | Requires `numpy>=2.2` (conflicts with kpms) | Not part of the pipeline. `pip install vame-py` in a dedicated env |
| **CEBRA** >=0.6 | Pins `numpy<2.0` on some platforms | Not part of the pipeline. `pip install cebra` in a dedicated env |
| **CaImAn** | Not on PyPI (PyPI `caiman` is unrelated v0.1) | Not part of the pipeline: the extractor code for it was removed ([testing-strategy.md](testing-strategy.md)) |

---

## Usage pattern

These packages are used in specific pipeline stages or analysis steps:

- **CASCADE** — Stage 4 spike inference. Run in its own env, read/write `ca.h5`.
  Working recipe without conda or docker (verified 2026-09-25, aarch64, Python 3.11):

  ```bash
  uv venv -p 3.11 .venv-cascade
  uv pip install --python .venv-cascade/bin/python "tensorflow>=2.15" tf-keras pip \
      h5py numpy scipy boto3 ruamel.yaml pyyaml tqdm matplotlib seaborn
  git clone https://github.com/HelmchenLabSoftware/Cascade.git .cascade-src
  # Pretrained models are hosted on drive.switch.ch, which the devcontainer
  # cannot reach. Copies of the 10 Hz models live at
  # s3://hm2p-derivatives/models/cascade/<model>.zip (fetched once with
  # scripts/fetch_cascade_model_ec2.py). The zips are flat: unzip each into
  # .cascade-src/Pretrained_models/<model_name>/ so config.yaml sits inside
  # the model folder.
  TF_USE_LEGACY_KERAS=1 PYTHONPATH=.cascade-src .venv-cascade/bin/python \
      scripts/run_cascade.py --cascade-src .cascade-src --profile hm2p-agent
  ```

  The runner predicts in chunks of 24 ROIs unless ``--chunk`` gives another
  number; a whole session at once exceeds the container's 8 GB and is killed
  without a traceback. One session (111 ROIs, 18 000 frames) takes a few minutes
  on 4 cores. From 2026-09-25, when it was added, to 2026-12-31 ``--chunk`` was
  read and not passed on, so every run in that time used 24. All sessions are
  processed unless ``--session`` is given; ``--all`` is accepted and has no effect.
  `.venv-cascade/` in the repository was made in the devcontainer (Linux) and
  does not run on the Mac.

  `TF_USE_LEGACY_KERAS=1` is required: the saved models are Keras-2 `.h5`
  files and Keras 3 rejects their optimizer config. `cascade2p/config.py`
  imports `pip` and `utils.py` imports matplotlib, hence those extras.
- **FISSA** — Stage 4 neuropil subtraction, used for every session. The stage runs
  in the main environment and calls `scripts/fissa_bridge.py` with the interpreter
  of the FISSA environment (`run_stage4_fissa.py --fissa-python`, default
  `/opt/fissa/bin/python`).
- **keypoint-MoSeq** — Stage 3b behavioural syllables, one fit over all sessions.
- **VAME**, **CEBRA**, **CaImAn** — not part of the pipeline as it is run.

Each tool reads/writes the same HDF5 files, so they interoperate via the filesystem
even though they can't share a Python environment.
