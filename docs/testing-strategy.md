# Testing Strategy

Practical guide to how tests are written, run, and enforced in hm2p.

**Date:** 2026-03-14

---

## Unit Tests

### Framework

- **pytest** (>=8.2) with **pytest-cov** (>=5.0) for coverage
- **hypothesis** (>=6.108) for property-based testing of numerical functions
- **pandera** (>=0.20) for runtime DataFrame/HDF5 schema validation

### Conventions

- All tests live in `tests/`, mirroring the `src/hm2p/` module structure
- Every function (public and private) should have at least one test
- **Synthetic data only** -- tests never load real experimental data files. The sole
  exception is small synthetic arrays constructed inline or via fixtures
- Shared fixtures are in `tests/conftest.py`:
  - `penk_session` / `nonpenk_session` -- synthetic `Session` objects
  - `n_frames` (1000), `n_rois` (50), `fps_imaging` (29.97), `fps_camera` (100.0)
  - `synthetic_dff` -- `(n_rois, n_frames)` float32 array with sparse transients
  - `rng` -- seeded `np.random.default_rng(42)` for reproducibility
  - `tmp_h5` -- temporary HDF5 path via `tmp_path`

### Coverage

- **Target: 90%+** (hard requirement, enforced in CI via `--cov-fail-under=90`)
- Branch coverage enabled (`[tool.coverage.run] branch = true`)
- Excluded from coverage: `pragma: no cover`, `if TYPE_CHECKING:`, ellipsis stubs
- Count on 2026-11-28: 5,048 test functions in 211 files; on 2026-12-31 about 5,250
  in 230 files
- The threshold applies to `src/hm2p`. Code under `scripts/` is not counted, linted
  or type-checked by CI; its functions are tested in `tests/scripts/`
- No tests that only check that a file exists, a module imports or source
  compiles, and no tests for modules that nothing imports (see
  "Modules without tests" below)

### Property-based testing with hypothesis

Numerical functions (dF/F, HD tuning, MVL, information theory) use hypothesis to
generate adversarial inputs and verify invariants. Example from
`tests/analysis/test_hypothesis_analysis.py`:

```python
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

def hd_signal_strategy(min_frames=100, max_frames=500):
    return st.integers(min_value=min_frames, max_value=max_frames).flatmap(
        lambda n: st.tuples(
            arrays(np.float64, n, elements=st.floats(0, 10, allow_nan=False, allow_infinity=False)),
            arrays(np.float64, n, elements=st.floats(0, 360, allow_nan=False, allow_infinity=False, exclude_max=True)),
            st.just(np.ones(n, dtype=bool)),
        )
    )

class TestMVLInvariants:
    @given(hd_signal_strategy())
    @settings(max_examples=30, deadline=5000)
    def test_mvl_bounded(self, data):
        signal, hd, mask = data
        tc, bc = compute_hd_tuning_curve(signal, hd, mask, n_bins=18)
        mvl = mean_vector_length(tc, bc)
        assert 0 <= mvl <= 1 + 1e-9
```

### Test module inventory

| Directory | Modules tested |
|---|---|
| `tests/analysis/` | activity, tuning, significance, comparison, decoder, population, ahv, information, gain, speed, anchoring, save, run, hypothesis invariants |
| `tests/calcium/` | dff, events, event_dynamics, neuropil, spikes, run |
| `tests/extraction/` | run_suite2p, zdrift |
| `tests/ingest/` | daq, daq_parse, validate |
| `tests/io/` | hdf5, s3, aws_cost |
| `tests/kinematics/` | compute, compute_dataset, syllables |
| `tests/maze/` | topology, discretize, analysis, hypothesis, e2e |
| `tests/patching/` | config, io, ephys, protocols, spike_features, morphology, metrics, statistics, pca, run |
| `tests/pose/` | preprocess, quality, run |
| `tests/scripts/` | downstream_pipeline, stage3_helpers |
| `tests/sync/` | align, validate |
| `tests/` (root) | cli, config, session |

---

## Integration Tests

### Snakemake dry-run

CI runs a Snakemake dry-run (`snakemake -n`) to verify the DAG resolves correctly.
This creates mock directories and placeholder files for one session, then runs:

```bash
cd workflow && snakemake -n --profile profiles/local \
    --config data_root="../data" metadata_dir="../metadata"
```

This catches broken rules, missing inputs, and config errors without executing any
pipeline stages.

### Schema validation with pandera

The lint workflow runs pandera-related tests separately:

```bash
pytest tests/ -k "pandera or schema or validate" --no-header -q
```

This validates that DataFrame schemas (metadata CSVs) and HDF5 output schemas
conform to their declared pandera models.

---

## CI/CD

### Two GitHub Actions workflows

State as of 2026-11-28.

**`ci.yml`** -- Tests + coverage:
- Trigger: push/PR to `main` (no scheduled run)
- Python 3.12
- Steps: checkout, install uv, `uv sync --frozen --all-extras`, pytest with coverage,
  then `coverage report --fail-under=90`
- Includes a Snakemake dry-run job

**`lint.yml`** -- Static analysis:
- Trigger: push/PR to `main`
- Python 3.12
- Checks:
  - **ruff check** -- linting (pycodestyle, pyflakes, isort, bugbear, pyupgrade, simplify)
  - **ruff format --check** -- formatting
  - **mypy** -- type checking (default checks, not strict)
  - **bandit** -- security analysis of `src/`
  - **vulture** -- dead code detection (90% confidence)
  - **detect-secrets-hook** -- secret scan of the files changed by the pull request,
    against `.secrets.baseline`

Removed on 2026-11-28: the nightly scheduled run, pip-audit, the schema-test step in
`lint.yml` (the same tests run in `ci.yml`), the pre-commit configuration
(which also held the only checkov and nbstripout hooks), and the Codecov upload
(the coverage threshold is still enforced in `ci.yml`; the per-file report is in
the job log).

### Ruff configuration (from pyproject.toml)

```toml
line-length = 99
target-version = "py311"
select = ["E", "W", "F", "I", "B", "UP", "N", "ANN", "SIM"]
```

- Tests exempt from annotation checks (`ANN`)
- Neuroscience variable names (`F`, `F0`, `Fneu`, `T`) exempt from naming checks in
  calcium/extraction modules

---

## Running Tests Locally

The commands in use on 2026-12-31 are in section 8 of [runbook.md](runbook.md): in
the devcontainer `uv run pytest`, `uv run ruff check src/ tests/`,
`uv run ruff format --check src/ tests/` and `uv run mypy src/`; on the Mac
`PYTHONPATH=src results/venv-qc/bin/python -m pytest tests/<path> -p no:cacheprovider`
(that environment has no pytest-cov, and `hm2p` is not installed in it). The `make`
targets below call `python` and `pip` of whatever environment is active and are kept
from the first setup.

### Quick test run

```bash
make test
```

Runs `python -m pytest tests/ -q --tb=short` (no coverage enforcement).

### Full coverage run

```bash
make test-cov
```

Runs `python -m pytest tests/ --cov=hm2p --cov-report=term-missing --cov-fail-under=90`.

### PYTHONPATH

The package is installed in editable mode (`pip install -e ".[dev]"`), so `src/hm2p` is
on the path. If running without installation, set:

```bash
PYTHONPATH=src:. pytest tests/
```

### Running specific tests

```bash
# Single file
pytest tests/calcium/test_dff.py

# Single class
pytest tests/analysis/test_tuning.py::TestHDTuningCurve

# Single test
pytest tests/analysis/test_tuning.py::TestHDTuningCurve::test_uniform_signal_flat_curve

# By keyword
pytest tests/ -k "hypothesis"

# Skip slow tests (hypothesis)
pytest tests/ -k "not hypothesis"
```

### Linting locally

```bash
make lint         # ruff check
make fmt          # ruff format + fix
make typecheck    # mypy
```

---

## Current Coverage Gaps

### Modules with potentially thin coverage

- `src/hm2p/kinematics/syllables.py` -- keypoint-MoSeq wrapper (requires kpms)

### Modules without tests

Seven modules had no importer in `src/`, `scripts/`, `frontend/` or `workflow/`
(checked 2026-11-28) and their test files were removed on that date. Three of
the modules were then deleted (`analysis/celltype_dynamics.py`,
`extraction/caiman.py`, `io/nwb.py`). `anatomy/injection.py` and
`anatomy/register.py` were rewritten with tests on 2026-12-26. One is still in the
repository without tests:

- `src/hm2p/analysis/cache.py`

Also removed on 2026-11-28: `tests/frontend/test_remaining_pages.py` (file-exists
and compile checks for 42 Streamlit pages) and seven import-only test functions
in `tests/kinematics/test_syllables.py`, `tests/frontend/test_sync_report_page.py`,
`tests/frontend/test_tracking_quality_page.py` and `tests/pose/test_finetune.py`.
The Streamlit app and the rest of `tests/frontend/` were removed on 2026-12-25; the
test of `src/hm2p/pose/retrain.py` moved to `tests/pose/test_retrain.py`.
The nine modules that only the app used, and their tests, were removed on the same
date: `analysis/stability`, `analysis/classify`, `analysis/rastermap_analysis`,
`calcium/neuropil_analysis`, `calcium/population`, `extraction/suite2p` (with
`extraction/base`), `plotting`, `anatomy/render`, `patching/plotting/morph_plots`.

### Recommended next steps

1. Add hypothesis tests for kinematics functions (`_windowed_gradient`, `_median_filter_1d`)
2. Add pandera schema tests for all HDF5 output files (ca.h5, kinematics.h5, sync.h5, analysis.h5)
