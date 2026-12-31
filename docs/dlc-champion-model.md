# DLC Champion Model — Design Specification

_Design of 2026-04-23 (decisions locked: Q1 auto-promotion, Q2 machine identity fields, Q3 single-PR migration, Q4 no retroactive champion). Status note added 2026-12-31._

**What holds today and what does not** (checked against the code on 2026-12-31):

- In force: the manifest `dlc-champion.json` and its history folder (section 1), the
  id format (1.3), the `dlc_champion_id` attribute of `kinematics.h5`, `sync.h5` and
  `analysis.h5` (2.1), `hm2p.pose.select.is_session_current()` (section 3), and the
  upgrade steps 1 and 2 (4.1).
- The model is declared by `scripts/promote_finetuned_pose.py` when a run is
  promoted. The training script does not declare it; section 4.5 still says it does.
- The date in the id is the date of promotion. Declaring the same model again on
  another day gives a new id.
- `promoted.json` (2.3, section 8) is not written by the promotion in use; only the
  earlier `scripts/promote_dlc_model.py` writes it.
- Stages 3 and 3b take the pose file whose name holds the snapshot number of the id
  and stop if there is none. Stage 5 refuses a `kinematics.h5` of another model.
  Stage 6 and the main findings scripts do not check.
- The annotated videos and their `.provenance.json` are made by
  `scripts/render_tracking_qc_videos.py` into `results/qc/videos/`, not by
  `scripts/render_dlc_videos.py` into `pose/`.
- Sections 5, 6 and 9, and every mention of the frontend, describe the Streamlit app
  that was removed on 2026-12-25. The QC pages show the comparison instead
  ([qc-reports.md](qc-reports.md)).
- The commands in use are in [runbook.md](runbook.md), sections 5.4 to 5.10.

---

## Problem Statement

The pipeline produces per-session DLC pose outputs (`pose/{sub}/{ses}/*.h5`). As the
model is periodically retrained and improved, new inference runs overwrite or sit
alongside older outputs. Three problems follow:

1. No single authoritative record exists for "which model is currently the champion
   used for all analysis."
2. Rendered videos (`labelled_30fps.mp4`) carry no provenance — there is no way to
   tell whether a video was produced by the current champion or an older model.
3. The frontend has no mechanism to refuse to display analysis derived from
   a superseded model — it can only check whether an EC2 instance is running.

This document defines the champion-model concept, the provenance contract every
derivative must satisfy, the frontend enforcement mechanism, and the upgrade flow.

---

## 1. Champion Model Manifest

### 1.1 Location

One file acts as the single source of truth for the entire project:

```
s3://hm2p-derivatives/dlc-champion.json
```

This file is distinct from the per-session `pose/{sub}/{ses}/promoted.json` files,
which record which h5 was promoted for each session. The champion manifest records
what the current project-wide champion is. Per-session promoted.json files remain
as a session-level convenience cache.

### 1.2 Schema

```json
{
  "champion_id": "dlc-20260423-hrnetw32-snap50000",
  "model_name": "hm2p_hrnetw32_shuffle1",
  "architecture": "HrnetW32",
  "snapshot": "50000",
  "training_date": "2026-04-23",
  "training_run_id": "retrain-20260423T142500Z",
  "promoted_by_ec2_instance": "i-0abc123def456",
  "promoted_by_git_sha": "8f3a2b1",
  "promoted_at": "2026-04-23T14:30:00Z",
  "training_s3_prefix": "dlc-retrain/models/",
  "note": "",
  "notes": "Retrained after adding 183 labeled frames including head_midpoint."
}
```

**Field definitions:**

| Field | Type | Description |
| --- | --- | --- |
| `champion_id` | string | Stable, human-readable identifier. Format: `dlc-{YYYYMMDD}-{arch}-snap{N}`. Never reused. |
| `model_name` | string | DLC project/model name extracted from output filenames. |
| `architecture` | string | `"HrnetW32"` or `"Resnet50"`. |
| `snapshot` | string | Training iteration number as string. |
| `training_date` | string | ISO date the model training completed. |
| `training_run_id` | string | Identifier from the EC2 retrain run. The outputs are under `dlc-retrain/runs/<run-id>/`. |
| `promoted_by_ec2_instance` | string | EC2 instance ID that ran `declare_dlc_champion.py`. Retrieved from the AWS Instance Metadata Service (IMDS) at promotion time. |
| `promoted_by_git_sha` | string | Output of `git rev-parse HEAD` from the hm2p repo clone on the EC2 instance at promotion time. Ties the promotion event to a specific codebase revision. |
| `promoted_at` | string | ISO 8601 UTC timestamp of promotion. |
| `training_s3_prefix` | string | S3 prefix where model weights live. |
| `note` | string | Optional free-text annotation. Empty string by default. Set by passing `--note "..."` when invoking `declare_dlc_champion.py` manually. |
| `notes` | string | Auto-generated description written by `run_dlc_retrain.py` summarising training parameters and labeled-frame count. |

### 1.3 Champion ID Format

The `champion_id` is the single string used to compare provenance across all
derivative files. Its format is:

```
dlc-{YYYYMMDD}-{arch_lower}-snap{N}
```

Examples:
- `dlc-20260423-hrnetw32-snap50000`
- `dlc-20260101-resnet50-snap30000`

The ID is constructed deterministically from the manifest fields so it can be
reconstructed from HDF5 attributes without fetching the manifest.

---

## 2. Provenance Contract

Every derivative that depends on DLC pose data must carry the same three identifiers
as attributes or sidecar metadata. These three fields form the **provenance triplet**:

| Field | Value |
| --- | --- |
| `dlc_model_name` | e.g. `"hm2p_hrnetw32_shuffle1"` |
| `dlc_snapshot` | e.g. `"50000"` |
| `dlc_champion_id` | e.g. `"dlc-20260423-hrnetw32-snap50000"` |

`dlc_champion_id` is new. The first two fields already exist in kinematics.h5 and
sync.h5; they are retained for backward compatibility with any code that reads them.

### 2.1 HDF5 Derivatives

`kinematics.h5`, `sync.h5`, and `analysis.h5` must all carry the provenance triplet
as HDF5 root attributes:

```python
# At write time (kinematics/compute.py, sync/align.py, analysis/save.py)
attrs["dlc_model_name"]   = model_name     # already written
attrs["dlc_snapshot"]     = snapshot       # already written
attrs["dlc_champion_id"]  = champion_id   # NEW — must be added
```

`analysis.h5` does not currently copy kinematics attrs. It must be updated to write
the provenance triplet sourced from its input `sync.h5`.

Reading back at verification time:
```python
with h5py.File(path, "r") as f:
    cid = f.attrs.get("dlc_champion_id", "")
```

### 2.2 Rendered Videos — Sidecar JSON

Rendered videos cannot carry embedded metadata without re-encoding. Instead each
rendered video gets a sidecar file at the same S3 path with `.provenance.json` suffix:

```
pose/{sub}/{ses}/labelled_30fps.provenance.json
pose/{sub}/{ses}/labelled_median_30fps.provenance.json
pose/{sub}/{ses}/labelled_pipeline_30fps.provenance.json
```

Schema:
```json
{
  "dlc_champion_id": "dlc-20260423-hrnetw32-snap50000",
  "dlc_model_name": "hm2p_hrnetw32_shuffle1",
  "dlc_snapshot": "50000",
  "source_h5_key": "pose/sub-1114353/ses-20210823T165950/video_hm2p_hrnetw32_shuffle1_snap50000.h5",
  "rendered_at": "2026-04-23T15:00:00Z",
  "render_mode": "raw"
}
```

This sidecar is written by `scripts/render_dlc_videos.py` immediately after the video
upload, in the same S3 `put_object` call batch.

### 2.3 Per-Session Promoted.json — Champion ID Added

The existing `pose/{sub}/{ses}/promoted.json` is extended with `dlc_champion_id`:

```json
{
  "h5_filename": "video_hm2p_hrnetw32_shuffle1_snap50000.h5",
  "h5_key": "pose/sub-1114353/ses-20210823T165950/video_hm2p_hrnetw32_shuffle1_snap50000.h5",
  "model_name": "hm2p_hrnetw32_shuffle1",
  "architecture": "HrnetW32",
  "snapshot": "50000",
  "dlc_champion_id": "dlc-20260423-hrnetw32-snap50000",
  "promoted_at": "2026-04-23T14:35:00Z"
}
```

`select_best_dlc_h5_s3` in `pose/select.py` is extended to return the
`dlc_champion_id` alongside the h5 key (or `None` if absent — for backward compat
with pre-champion promoted.json files). The caller passes this id into the kinematics
computation so it can be stamped into kinematics.h5.

### 2.4 What Does NOT Carry Provenance

The following are explicitly excluded because they do not depend on DLC pose data:

- `ca.h5` (Stage 4 — calcium-only, tracker-independent)
- `timestamps.h5` (Stage 0 — DAQ only)
- `ca_extraction/` (Stage 1 — Suite2p/CaImAn, tracker-independent)

---

## 3. Checking a File against the Current Model

`hm2p.pose.select.is_session_current(attrs, champion)` takes the root attributes of
`kinematics.h5`, `sync.h5` or `analysis.h5` and the parsed manifest
(`get_champion_manifest`) and returns `(is_current, reason)`:

- no manifest: current, since there is nothing to compare with;
- no `dlc_champion_id` in the file, or `"unknown"`: not current;
- id different from the manifest's `champion_id`: not current;
- same id: current.

Code that reports from these files should use this function and not reimplement it. The
QC pages show stale sessions with their state and do not hide them, because looking at a
stale session is sometimes the purpose. The tracking page also compares the id in the
`.provenance.json` file of the rendered videos.

Until 2026-12-25 this section described the checks of the Streamlit app, which was
removed on that date. Mentions of a frontend in the sections below refer to it.

---

## 4. Upgrade Flow — When a New Model Becomes Champion

### 4.1 Step-by-Step

1. **Train and run on the videos.** `scripts/launch_dlc_finetune_ec2.py` starts
   `scripts/run_dlc_retrain.py` on a GPU machine (procedure in
   `docs/dlc-retraining.md`). Weights, scores and pose files go to
   `dlc-retrain/runs/<run-id>/`; the pose files in use are not touched.

2. **Compare and promote.** After looking at the scores on the held-out recordings,
   `scripts/promote_finetuned_pose.py --run-id <run-id>` copies the pose files to
   `pose/{sub}/{ses}/` and writes `dlc-champion.json` (Section 4.2). The files of the
   previous model stay beside the new ones; readers pick the file of the declared
   model by the snapshot number in its name.

3. **Rebuild downstream derivatives.** Run stage 3, stage 3b, then stages 5 and 6
   for all 26 sessions with `scripts/launch_downstream_cpu.py` and
   `scripts/launch_kpms_ec2.py` (commands in [runbook.md](runbook.md), sections 5.5
   to 5.9). Each output file then carries `dlc_champion_id` in its HDF5 root attrs.
   `scripts/run_downstream_pipeline.py`, which this step used to name, runs stages
   3, 5 and 6 without the syllable step and is no longer called by any launcher.

4. **Re-render videos.** `scripts/render_tracking_qc_videos.py --all` writes the
   annotated videos and a `.provenance.json` beside each
   ([runbook.md](runbook.md), section 6).

5. **Verify.** Collect and build the QC pages. The tracking, movement, behaviour and
   syllables pages show for each session whether its files were made with the model
   in use.

### 4.2 New Script: `scripts/declare_dlc_champion.py`

This script writes the manifest. It is called by `promote_finetuned_pose.py` after
the pose files of a run have been copied to `pose/`. It can also be invoked directly from the command line when a manual re-declaration is
needed (e.g. to correct metadata or add a note).

Steps:
1. Constructs `champion_id` from model name, architecture, and snapshot.
2. Reads EC2 instance ID from IMDS (`http://169.254.169.254/latest/meta-data/instance-id`).
3. Reads current git SHA (`git rev-parse HEAD`) from the hm2p repo clone on the instance.
4. Reads the current `dlc-champion.json` (if it exists) and archives it to
   `dlc-champion-history/{champion_id}.json` on S3 before overwriting.
5. Writes the new `dlc-champion.json` with `promoted_by_ec2_instance`,
   `promoted_by_git_sha`, and `promoted_at`.
6. Logs the promotion event to `dlc-champion-history/promotions.log` on S3.

Manual invocation (for corrections or re-declarations):
```bash
uv run python scripts/declare_dlc_champion.py \
    --model-name MODEL_NAME \
    --snapshot SNAPSHOT_ITER \
    --training-run-id RUN_ID \
    [--note "optional free-text annotation"] \
    [--dry-run]
```

The `--note` flag writes to the `note` field in the manifest (distinct from the
auto-generated `notes` field). Use it to annotate a re-declaration with a reason.

### 4.3 What Happens to Old Derivatives

Old derivatives (kinematics.h5, sync.h5, analysis.h5, videos) produced by the
previous champion are **kept in S3**. They are not deleted. They become stale in the
sense that `dlc_champion_id` no longer matches, and the frontend shows the warning.
Once re-run completes, the files are overwritten in place and the warning disappears.

Old rendered videos are overwritten in place by `render_dlc_videos.py` (no
`--skip-existing` flag when running a full re-render after a champion change).

### 4.4 Champion History

The archived `dlc-champion-history/{old_champion_id}.json` files provide a full audit
trail of every promoted model. This is append-only — nothing is deleted from the
history prefix. It is separate from `promoted.json` (per-session) and from the git
history of the trained DLC config in `sourcedata/trackers/dlc/`.

### 4.5 SuperAnimal Fine-Tune Promotion Gate (operator-driven, optional)

When the new champion comes from
`scripts/run_dlc_retrain.py --sa-finetune` (Ye et al. 2024,
doi:[10.1038/s41467-024-48792-2](https://doi.org/10.1038/s41467-024-48792-2)),
the EC2 run still auto-declares the SA shuffle as the project-wide
champion at the moment training+inference completes — same flow as the
ImageNet path. This is intentional and unchanged: champion declaration
is the responsibility of `declare_dlc_champion.py`, not of the gate.

The **promotion gate** is the operator's tool for deciding whether to
*keep* the new champion or to roll back. It is run locally after the
EC2 run self-terminates:

```bash
uv run python scripts/compare_models.py \
    --baseline-id <prior champion id> \
    --candidate-id <new champion id; from dlc-champion.json> \
    --labels-dir sourcedata/trackers/dlc/hm2p-retrain-tristan-2026-03-20/labeled-data/ \
    --output verdict.json --upload-s3
```

`compare_models.py` writes a `verdict.json` (schema 1.0) with the
non-parametric paired test results per keypoint plus the v2 plan §4.6
gate outcome. Exit codes: `0` = pass, `2` = fail, `3` = no overlapping
data. The verdict is uploaded to
`s3://hm2p-derivatives/dlc-retrain/models/_compare_verdict.json` when
`--upload-s3` is set; the frontend tracking-quality page reads it and
renders a per-keypoint table plus a green/red banner.

If the gate fails (`exit 2`), roll back via `declare_dlc_champion.py`
with the prior champion's identifiers (the prior manifest is archived
under `dlc-champion-history/`):

```bash
uv run python scripts/declare_dlc_champion.py \
    --model-name <prior model_name> \
    --architecture HrnetW32 \
    --snapshot <prior snapshot> \
    --training-run-id <prior run_id> \
    --note "Rolled back; SA-finetune failed promotion gate; verdict at <s3 url>"
```

Rolling back has a cost: any downstream derivatives rebuilt under the
SA champion become stale and must be rebuilt again. The gate is
intentionally not automatic, because the sample size for promotion
decisions is one (per training run) and adding automatic rollback
would encourage non-deterministic post-hoc gate tweaking.

The architecture token in the champion manifest is unchanged by SA
fine-tuning: SA-init shuffles still produce `HrnetW32` output filenames
(only the shuffle index and snapshot number differ). The init source
(`init: superanimal_topviewmouse_hrnet_w32`) is recorded
in the manifest's `notes` field. The frontend's staleness check
(`is_session_current`) therefore continues to work without any schema
change.

Full design: [`docs/superanimal-fine-tune-design.md`](superanimal-fine-tune-design.md).
Scientific motivation: [`docs/superanimal-fine-tune-plan-v2.md`](superanimal-fine-tune-plan-v2.md).

---

## 5. Codebase Touch Points

The following files require changes to implement the champion system. Changes are
ordered by dependency (earlier changes enable later ones).

### Phase 1 — Core Infrastructure (no UI changes yet)

| File | Change |
| --- | --- |
| `src/hm2p/pose/select.py` | Extend `select_best_dlc_h5_s3` to return `(h5_key, champion_id)`. Add `get_champion_manifest(s3, bucket)` function. Add `compute_champion_id(model_name, architecture, snapshot)` helper. |
| `scripts/promote_dlc_model.py` | Stamp `dlc_champion_id` into each `promoted.json` when writing it. Requires fetching `dlc-champion.json` once at script start. |
| `scripts/declare_dlc_champion.py` | New script (Section 4.2). Records `promoted_by_ec2_instance`, `promoted_by_git_sha`, `promoted_at`. Supports `--note` for optional manual annotation. |
| `scripts/run_dlc_retrain.py` | Add call to `declare_dlc_champion.py` (or its importable function) as the final step of a successful training+inference run. The script already self-terminates on completion — champion declaration must happen before that. |

### Phase 2 — Derivative Provenance

| File | Change |
| --- | --- |
| `src/hm2p/kinematics/compute.py` | Add `dlc_champion_id` parameter to `compute_kinematics(...)`. Write it to `attrs["dlc_champion_id"]` at line ~1844. |
| `scripts/run_stage3_kinematics.py` | Pass `champion_id` from `find_dlc_h5()` into `run_session()`. Fetch manifest once at script start; fall back to `None` if absent. |
| `src/hm2p/sync/align.py` | Copy `dlc_champion_id` from `kin_attrs` into `sync.h5` root attrs (add it to the list at line 153). |
| `src/hm2p/analysis/save.py` | Copy provenance triplet from input `sync.h5` attrs into `analysis.h5` root attrs. |
| `scripts/render_dlc_videos.py` | After uploading each video, write `.provenance.json` sidecar (Section 2.2). Pass `champion_id` through from `render_session()`. |

### Phase 3 — Frontend

| File | Change |
| --- | --- |
| `frontend/data.py` | Add `get_dlc_champion()`, `is_session_current()`, `render_champion_staleness_warning()`, `get_video_champion_id()`, `_video_is_current()`. |
| `frontend/pages/dlc_viewer_page.py` | Use `_video_is_current()` to guard the video sync button. Add champion identity display. |
| `frontend/pages/pipeline_page.py` | Show champion identity in the DLC Training row. |
| All analysis/QC pages listed in Section 3.6 | Call `is_session_current()` and `render_champion_staleness_warning()`. |

### Phase 4 — Migration of Existing Data

See Section 6.

---

## 6. Migration Path for Existing Data

At the time this design is adopted, 26 sessions of derivatives exist that were
produced before the champion system. They lack `dlc_champion_id` in their HDF5 attrs
and no sidecar provenance files exist for rendered videos.

### 6.1 Treatment of Pre-Champion Derivatives

These derivatives are treated as stale. `is_session_current()` returns `False` for
any session whose `dlc_champion_id` attribute is absent (Section 3.2). The frontend
will show a staleness warning on all 26 sessions until Phase 2 re-processing is
complete. This is intentional — the warnings motivate the re-run without blocking QC.

No retroactive champion is declared for pre-Phase-2 derivatives. The first
`dlc_champion_id` written into the system will be a real finetuned-snapshot ID
produced by the first full training run after Phase 1 is implemented.
Pre-existing derivatives from before Phase 2 are simply stale pending that re-run.

### 6.2 Migration Timeline

1. Implement Phase 1 (pose/select.py, declare_dlc_champion.py, run_dlc_retrain.py hook).
2. Run the next DLC training job via `launch_dlc_finetune_ec2.py`. The job
   auto-declares the first real champion on completion.
3. Implement Phase 2 (derivative provenance).
4. Re-run Stages 3 → 5 → 6 for all 26 sessions to stamp champion_id into HDF5.
5. Re-run `render_dlc_videos.py --all` to produce sidecar files.
6. Implement Phase 3 (frontend — single PR, all pages at once). By this point all
   26 sessions are current and the warnings only appear for future stale states.

### 6.3 Rendered Videos

Existing rendered videos have no sidecar. `_video_is_current()` returns `False`
for any video with no sidecar (no provenance = predates champion system = stale).
The DLC viewer warns about these videos and excludes them from bulk sync operations.
Individual playback still works — the warning is non-blocking. After
`render_dlc_videos.py --all` is re-run in step 5 above, sidecars are written and
the warnings disappear.

---

## 7. Marker of a Re-run in Progress

`pipeline_rerun.json` marked stages as "pending re-run" in the Streamlit app. Nothing
reads it since the app was removed, and since 2026-12-26 nothing writes or deletes it.
Whether a file belongs to the current model is told by its `dlc_champion_id`.

---

## 8. Schema Summary

### `s3://hm2p-derivatives/dlc-champion.json`

```json
{
  "champion_id": "dlc-{YYYYMMDD}-{arch}-snap{N}",
  "model_name": "<string>",
  "architecture": "<HrnetW32|Resnet50>",
  "snapshot": "<string>",
  "training_date": "<ISO date>",
  "training_run_id": "<string>",
  "promoted_by_ec2_instance": "<EC2 instance ID>",
  "promoted_by_git_sha": "<7-char git SHA>",
  "promoted_at": "<ISO 8601 UTC>",
  "training_s3_prefix": "<string>",
  "note": "<string — empty by default; set via --note flag on manual invocation>",
  "notes": "<string — auto-generated by run_dlc_retrain.py>"
}
```

### `pose/{sub}/{ses}/promoted.json` (extended)

```json
{
  "h5_filename": "<string>",
  "h5_key": "<string>",
  "model_name": "<string>",
  "architecture": "<string>",
  "snapshot": "<string>",
  "dlc_champion_id": "<string>",
  "promoted_at": "<ISO 8601 UTC>"
}
```

### `pose/{sub}/{ses}/labelled_30fps.provenance.json`

```json
{
  "dlc_champion_id": "<string>",
  "dlc_model_name": "<string>",
  "dlc_snapshot": "<string>",
  "source_h5_key": "<string>",
  "rendered_at": "<ISO 8601 UTC>",
  "render_mode": "<raw|median|pipeline>"
}
```

### HDF5 root attributes (kinematics.h5, sync.h5, analysis.h5)

New attribute added alongside existing `dlc_model_name` and `dlc_snapshot`:

```
dlc_champion_id  str  — e.g. "dlc-20260423-hrnetw32-snap50000"
```

---

## 9. Why This Design Is Fool-Proof

The design has one failure mode: a developer forgets to call `is_session_current()`
on a new page. To guard against this, the following convention is enforced:

Every page that calls `load_session()` (the function in `frontend/data.py` that
returns the dict of sync.h5 data) receives the champion check as part of that call:

`load_session()` is extended to accept a `champion` parameter and, if the session
data is stale, to attach a `"stale"` key to the returned dict:

```python
session = load_session(sub, ses, champion=get_dlc_champion())
if session.get("stale"):
    render_champion_staleness_warning(session["stale_reason"])
```

Because the champion check is embedded in `load_session()` — the one function every
data-loading page must call — any page that loads session data and omits the check
simply never surfaces the staleness flag, which is a visible omission during code
review. Pages that explicitly pass `champion=None` to opt out must document why.

This does not make it impossible to display stale data (the page can still ignore
`session["stale"]`), but it makes staleness visible in the data structure every
page receives, so omitting the check requires active effort rather than forgetting.
