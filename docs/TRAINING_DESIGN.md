# Trick-Detection Training Design (`turnip-ml`)

**Scope.** This document is the training-side detailed design for `turnip-ml`,
implementing §6 of the master plan
(`https://github.com/hoiekim/turnip-farm/blob/main/docs/MASTER_PLAN.md`).
It covers dataset construction, the training task and architecture,
evaluation, the anti-poisoning quarantine loop, promotion, and versioning.
Companion docs: the farm's `BACKEND_DESIGN.md` (tables, export endpoint)
and `POSE_FORMAT.md` (pose wire format). In-flight implementation this design
aligns with: PR #17 (deterministic stratified splitter), PR #18 (champion
training script + CI smoke test), PR #19 (holdout evaluation), PR #20
(champion/challenger promotion gate). Where this document proposes beyond
what those PRs implement, it says so explicitly.

## 1. Data contract: what training consumes

- Only **confirmed** clips + labels. The farm has no draft/pending clip
  lifecycle (master plan §1–§2), so everything reachable via
  `GET /api/labels/export?since=` is training-eligible by construction.
- **Whole recordings.** Training reads each source's whole-session
  pose (`TKP1`, 17 keypoints at 10 Hz, `Training/tkp1.py`) and the
  confirmed clip windows on it.
- Privacy posture: pose keypoints (pose format) + labels only. Never
  video, and no account identifier: the farm links a source to the
  account that last wrote it only internally, until that account is
  deleted, and never exports that link (master plan §1;
  `BACKEND_DESIGN.md` §1.2.17). Deleting the account deletes all of its
  data (`BACKEND_DESIGN.md` §7.3, `DELETE /api/account`), so nothing it
  contributed stays as training data. That makes
  the data de-linked and hard to re-identify, not anonymous: a pose
  sequence can still be matched to a video of the same clip
  (`BACKEND_DESIGN.md` §9 Q9).
- *Removed: short re-targeted segments.* For a while the farm served
  `TKS1` segments (13 joints, the clip plus 0.5 s of context, re-targeted
  onto a standard body) so that de-linked data could be kept after an
  account was deleted. Account deletion now deletes all of a user's
  data, so the farm stopped cutting segments and training went back to
  whole recordings, which give windows and background their full
  context (§2.5, §4.1).
- The export excludes quarantined sources (master plan §4) and presents
  one **(source, clip, canonical trick name)** row per label — see §2.2.
- Each row also carries the label's provenance (`BACKEND_DESIGN.md`
  §1.2.18): its `origin` (`typed` | `vocabulary` | `model`), and the
  clip's `proposal_model_version`, `suggested_names` and
  `suggestions_withheld`. Training will use them to measure and limit the
  model learning from its own suggestions (§6.4, proposed — not yet
  implemented, turnip-ml#40).
- On-device personalization (`MODEL_CONTRACT.md` §3.5) adds nothing to
  the export. It trains on the device from the user's own library and
  uploads nothing it learns.

## 2. Dataset construction

### 2.1 Export and watermarking

- **Change detection.** The nightly job first pulls
  `GET /api/labels/export?since=<watermark>` and proceeds only when the
  new label rows exceed 50 (master plan §6). The watermark is the
  export cursor (the farm's opaque `next_cursor`) of the last successful
  run, stored in the training workspace (not in the farm). It advances
  only when a run completes. A watermark the segment pipeline stored (a
  set of segment ids) holds no cursor for this export, so the first run
  after the switch counts every label row as new and goes ahead, but
  lists no source as changed: nothing tells that night's rows from the
  rest, and listing every source would quarantine the whole dataset on
  a fixture regression (§7). A regression that night still skips
  promotion.
- **Dataset pull.** The dataset itself is always built from a **full
  pull** (no `since`). The export carries no deletions
  (`BACKEND_DESIGN.md` §6): a source deleted by its owner, by account
  deletion, or by a quarantine purge, and a label dropped when a clip's
  label set is replaced, simply stop appearing. A dataset accumulated
  from incremental pulls would keep training on deleted data.
- **Row contents.** Each row carries the pose-blob R2 reference and its
  digest, the clip window, the raw label string, the
  `taxonomy_version` in effect at label time, and the provenance fields
  (§1). There is no account identifier.
- **Blob cache.** Pose blobs may be cached locally, keyed by `r2_key`
  and verified against `blob_sha256`. After each full pull, every
  cached blob whose source is absent from the pull is deleted.
- **Scheduled retrain.** A full pull keeps deleted data out of new
  training, but the nightly run fine-tunes the champion, whose weights
  carry everything it was ever trained on, and it runs only past 50 new
  label rows. So the farm job also retrains from scratch on a fixed
  schedule (`Training/retrain_schedule.py`). Once the last full retrain
  is 30 days old, or none is recorded, the next nightly run trains from
  scratch whatever the label count. Its promotion gate runs as a
  refresh (§8), so the challenger replaces the champion unless it is
  clearly worse. *(Judgment call on 30 days, §10 Q12.)*
  - A from-scratch challenger that becomes the champion (promoted or
    bootstrapped) records the date in R2
    (`training/state/retrain_state.json`).
  - Until one lands, every nightly run tries again. Data deleted right
    after a full retrain leaves the published model within about 30
    days, plus any nights a gate refuses the refresh.
  - **Overdue alert.** A refused refresh keeps the champion. The first
    refused night is recorded in the same state file (`refused_since`),
    and once the refresh has been refused for 7 days in a row
    (`OVERDUE_ALERT_DAYS`), every further refused night sends the
    fixture gate's Discord alert, counts only: the days overdue and the
    gate that refused (`fixture_gate`, `membership_inference`,
    `promotion`, or `not_run` when the gates did not run). Days count
    calendar days from the first refused night, so a night that failed
    for another reason does not reset them; a from-scratch champion
    landing does. *(Judgment call on 7 days, §10 Q12.)*

### 2.2 Canonicalization (raw → canonical)

Applied **at dataset build time**, pinned to a single `taxonomy_version`
for the whole training run. The farm preserves raw free-text strings
forever; training consumes canonical names via `label_taxonomy`.

- **The farm's resolution comes first.** Each export row may carry
  `canonical`: the farm's resolution of `trick_name` by its normalized
  form (trim, collapse whitespace runs, lowercase) against every
  taxonomy raw **and** canonical (`BACKEND_DESIGN.md` §1.2.25, §7.3).
  When it is a string, the label trains as that name. This finds what
  an exact raw lookup misses: a name accepted through a canonical with
  no raw row (after `labels:promote`), or one typed with odd spacing or
  case.
- **`null` or missing falls back to the steps below.** `null` marks a
  pre-vocabulary free-text label the farm could not resolve, so it goes
  through the lookup here and its unknown tokens are unmapped (step 4).
  A missing field gets the same treatment.
- A `canonical` that is not a normalized name without `+` is malformed:
  the build fails.

- **The pin is the farm's current version:** the greatest
  `taxonomy_version` in the taxonomy the export ships, not the greatest
  among the label rows. A curation-only bump (new mappings, no new
  labels yet) therefore applies to every label at the next run.
- **Versions are append-only:** a bump adds only new or changed
  mappings, so each raw string resolves to its mapping with the greatest
  `taxonomy_version` ≤ the pin (the farm's `(raw, taxonomy_version DESC)`
  lookup). The export must therefore ship the whole table, not only the
  versions present in its rows (`BACKEND_DESIGN.md` §7.3).

Deterministic pipeline per label string without a farm `canonical`:

1. Normalize: lowercase, trim, collapse internal whitespace.
2. Strip parentheticals like `(combo)`.
3. Look the whole label up first (as typed, then without
   parentheticals). On a miss, split it on `-`, `/`, `+`, `,` and look up
   each token — e.g. `"hook - scoot - gainer - cartfull (combo)"` becomes
   `[hook, scoot, gainer, cartfull]` on one window. Whole-label lookup
   comes first so a mapped name that contains a delimiter (`b-twist`) is
   not split.
4. **Judgment call:** tokens with no mapping keep their normalized form
   as the canonical name and are appended to a curation queue
   (`unmapped_labels.log`) for later taxonomy work. They train only if
   the farm's contributor counts cover them or the hold-back is off
   (§6.2); otherwise the rare-trick hold-back holds their clips back. Rationale: failing
   closed on unmapped names would starve early training when the
   vocabulary is still growing; the log feeds the taxonomy curation loop
   (master plan §9, open question 1). A model trained on an unmapped
   name is not published, though: the manifest is public and the name
   is a contributor's free text (`MODEL_CONTRACT.md` §1), so publishing
   waits until the taxonomy maps it.

Clip → Label shape (decided): the farm stores **one label row per
`(clip_id, trick_name)`** (`BACKEND_DESIGN.md` §1.1) — one-to-many at
every level (Source → Clip → Label). The export is already
label-granular (§1), so the dataset builder consumes one
`(clip_id, raw trick name)` row per export row and trains it under the
farm's `canonical`, or canonicalizes it through `label_taxonomy` at the
pinned `taxonomy_version` (above).

### 2.3 Training targets

- One **segment** per confirmed clip window: `(start_frame, end_frame)`
  in source-frame coordinates (absolute indices into the source's
  canonical 10 Hz pose sequence).
- Multi-label: a combo clip with N canonical names becomes one segment
  with an N-hot target vector over the canonical vocabulary (vocabulary
  size fixed at the pinned `taxonomy_version`).
- `is_combo` is derived (`len(trick_names) > 1`); the combo MVP does not
  sub-segment individual tricks (master plan §6).

### 2.4 Gap handling

- pose-format gap frames (all-zero confidence) are **missing data**. They break
  interpolation and are never synthesized across (master plan §3).
- Input features per frame: 17×3 `(x, y, confidence)` **plus one binary
  gap-indicator channel** = 52 dims per frame. The indicator lets the
  model distinguish "athlete at origin" from "no observation".
- Loss masking: any frame-level auxiliary loss ignores gap frames.
  Segment-level targets are unaffected — a labeled window may contain
  gaps; the label still applies to the window.
- Sequences are consumed at full source length in the dataset. Windowing,
  if needed for memory, is an architecture/training detail, not a
  dataset one.

### 2.5 Background negatives

- Non-labeled regions of contributed sources serve as background
  negatives (master plan §6).
- **Judgment call:** exclude a ±2 s margin around every labeled window
  from the background pool. Boundaries are where labelers disagree, and
  training on them as hard negatives injects label noise. The margin
  width is a config constant in seconds (`background_margin_seconds`,
  converted to frames at the canonical 10 Hz), to be tuned empirically.
  A whole recording leaves background outside the margin; a 0.5 s
  segment context did not, which is why the segment pipeline ran with
  no margin (§1, §10 Q15).

### 2.6 Splits (aligns with PR #17)

- **Holdout is the farm's flag.** Each export row carries `holdout`, the
  farm's mark on the maintainer-curated holdout footage; a missing field
  means false. The holdout split is exactly the flagged sources. Rows of
  one source that disagree, or a value that is not a boolean, fail the
  build. A dataset with no flagged source stops the pipeline before
  training: there would be nothing to evaluate on.
- **Train and val by a stable source hash.** Every other source goes
  to val iff the first 8 bytes of SHA-256(`turnip-split-v2:` +
  `source_id`), read as an integer, fall below `val_ratio` of the range
  (default 0.1), else to train; all clips of one source land in one
  split. A source's split depends on its own id alone: not on which
  other sources the export holds, their order, or the Python version.
  So it is the same on every run, and a new source never moves an old
  one. That matters because the nightly run fine-tunes the champion: a
  source it trained on must never come back as validation, where it
  would inflate the val metric the promotion gate reads (§8) and pose as
  a non-member in the membership-inference check (§6.2). `val_ratio` is
  each source's probability of landing in val, so the realized share is
  only near it, and a small dataset can leave one side short (training
  refuses an empty val).
  - *Changed from a seeded shuffle.* Before, the split shuffled all
    unflagged sources with a seed and cut them greedily toward 90/10,
    so a new source could move an old one between train and val from
    one run to the next. No contributed data existed then, so nothing
    needs migrating, and a champion trained before the change saw no
    contributed source, so it needs no from-scratch retrain for this;
    the scheduled retrain (§2.1) replaces it within its cycle anyway.
- **Person leakage is a measured risk.** The export carries no account
  identifier (§1), so one person's different videos can land in both
  train and val. With few contributors this is not a rounding error:
  one prolific contributor can be a large share of both splits, the
  model is rewarded for learning that person, and val is what the
  promotion gate reads (§8). Three measures (master plan §6, decided
  2026-10-15):
  - The admin-curated holdout is built from footage of people outside
    the contributor pool — the maintainer and volunteers recorded for
    the purpose, who agree not to contribute through the app. With no
    account on contributions this is an agreement, not a check the
    pipeline can run.
  - Every run reports `val − holdout` for the promotion metric and
    segment F1 in `holdout_report.json` and the nightly summary.
  - A gap above 0.05 absolute on three consecutive promoted runs is
    flagged in the Discord summary and reopens how splits group
    sources — e.g. a per-install contributor tag used only to group
    splits, which links one person's sources to each other but not to
    an account. It does not by itself reopen unlinking (master plan §1).
    *(Judgment call on both numbers.)*
- Deterministic: a pure function of the manifest and `val_ratio`, no
  RNG, byte-identical `split.json` on any Python version
  (`split_dataset.py` is the implementation).
- The flagged holdout is the poisoning-defense anchor. It stays
  admin-curated (master plan §6), composed as above; the farm, not a
  pipeline-side id list, names it.
- The holdout split is **never loaded for training** — enforced at load
  time by the training script (PR #18), not by convention.
- The dataset manifest (sample ids, split assignment, taxonomy_version,
  export watermark) is written next to the dataset; a
  training run is reproducible from the manifest alone.

### 2.7 Class balance

The app's Profile rewards naming clips per trick (master plan §5.6), so
contributions will crowd toward the tricks most people do — gainers,
backflips — and a long tail of rarer ones will stay thin.

- **Judgment call:** sample training windows with weight
  ∝ 1/√(count of the canonical name) rather than uniformly, so a
  frequent name does not drown the rest while a rare name with a
  handful of examples is not repeated into memorization. A combo
  window takes the weight of its rarest name. The scheme is a config
  constant; the per-name counts it reads are this run's train-split
  counts — the same numbers the run later publishes as `train_count`
  in `name_metrics` (§6.1).
- Background negatives (§2.5) are sampled separately and keep their
  own ratio.

## 3. Task definition

- **Input:** pose key sequence, `T × 52`, canonical 10 Hz pose format (features
  per §2.4).
- **Output:** trick segments in **source-frame coordinates** — absolute
  frame indices into the source's canonical 10 Hz sequence — each with
  `trick_names: [...]` (canonical names) and derived `is_combo`.
- This is detection + naming, not pose estimation. Pose estimation is
  MoveNet's job; fine-tuning MoveNet is off the table (master plan §6).

## 4. Architecture

### 4.1 In-flight baseline (PR #18)

The current training script implements a **windowed softmax-linear
classifier** over per-joint mean position + mean speed, with an
`init_checkpoint` path that continues from the champion (the fine-tune
path). Its windows are 1.6 s long at a 0.8 s stride (16 and 8 frames at
10 Hz). The config states window, stride and the §2.5 margin in seconds;
`train.py` converts them at the canonical 10 Hz, refuses a duration
that is not a whole number of frames, and records frames in the
checkpoint, as the model contract reads them (`MODEL_CONTRACT.md`
§3.2.1). The CI smoke test trains it on a synthetic fixture, with
0.8 s windows at a 0.4 s stride. This is the
MVP that proves the pipeline end-to-end; it is not the production
architecture. Its export also returns the standardized window features
the softmax layer reads, as the embedding output the app's on-device
personalization uses (`MODEL_CONTRACT.md` §3.2.2).

### 4.2 Proposed production architecture

- **Temporal encoder** over the keypoint sequence (52-dim with gap
  channel): a **dilated temporal convolutional network (TCN)** is the
  first choice — small footprint, strong local temporal structure, and
  straightforward Core ML conversion. A small Transformer encoder is the
  fallback if long-range context proves decisive; it costs more
  parameters and latency.
- **Segment proposal head:** anchor-free per-frame boundary regression
  (predict start/end offsets per frame) or per-frame BIO tagging with
  boundary refinement. Either emits candidate segments with scores.
- **Per-segment classification head:** multi-label classifier over the
  canonical vocabulary — sigmoid per class, not softmax, because combos
  carry multiple names. Those per-class sigmoids are the output
  contract's `name_scores` (`MODEL_CONTRACT.md` §3.2), which the app
  thresholds before pre-filling a name, so their calibration matters
  as much as their ranking.
- **Embedding output:** the encoder's output pooled per window,
  `D ≤ 128`, exported next to the heads (`MODEL_CONTRACT.md` §3.2.2).
  The app's on-device personalization ranks names by how close a clip
  is to the user's own named clips in this space (§3.5 there), so it
  works best when the encoder places windows of one trick close
  together.
  *(Judgment call on 128: the app stores one embedding per saved clip.)*
- **Rationale:** tricks are temporal patterns in joint trajectories;
  frame-wise classifiers (the §4.1 baseline) cannot model duration or
  boundaries. The encoder → proposal → classification split mirrors the
  output contract directly (segments + names).
- **On-device constraint (proposal — unmeasured):** the published model
  must run on-device via Core ML. Budget: ≤ 2 M parameters and < 100 ms
  inference for a 60 s (600-frame) sequence on a recent iPhone.
  Architecture choices that break the budget don't ship, regardless of
  validation score.

### 4.3 Post-training conversion

`coremltools` → a Core ML ML Program package (`.mlpackage`, fp16),
zipped byte-reproducibly and uploaded to R2; `POST /api/models`
publishes the champion with its manifest (see `MODEL_CONTRACT.md` §2).
Conversion is a pipeline step, not a manual action
(`Training/export_coreml.py`, run by `Training/publish_model.py` after
promotion). The client compiles the package on device: compiling to
`.mlmodelc` needs macOS, and the pipeline runs on Ubuntu. The §4.1
baseline exports as a window classifier whose per-window probabilities
the client decodes into segments (`MODEL_CONTRACT.md` §3.2.1). The
export also writes the embedding output and its `output_desc.embedding`
descriptor (`MODEL_CONTRACT.md` §3.2.2).

## 5. Training loop

Nightly pipeline order:

1. Count new labels since the watermark; when they exceed 50, take a
   full pull of `GET /api/labels/export` and prune the blob cache
   (§2.1).
2. Build the dataset (§2): canonicalize at the pinned
   `taxonomy_version`, expand to (clip, name) pairs, attach gap-masked
   pose-format sequences, sample background negatives.
3. Split deterministically by `source_id` (§2.6).
4. Train the challenger on the train split, initializing from the
   current champion (`init_checkpoint` — the standing fine-tune path;
   from-scratch training is the exception: architecture change or
   taxonomy major bump, decided by the maintainer). Val split for model
   selection; holdout never loaded.
5. Fixture regression gate (§6.3) — the fixture runner scores the
   challenger on the trick-labeled fixture set, and the gate compares
   that against the champion's recorded fixture scores. Its quarantine
   candidates (§7) come from a second `since=<watermark>` pull, taken
   after step 1's full pull; on completion the watermark advances to
   that pull's newest cursor. After a regression it advances only once
   the farm has accepted the quarantine (§7 step 2): until then the
   suspect sources are still in the export, so the watermark holds and
   the next run's candidates still cover them.
6. Holdout evaluation (§6.2) — report written next to the artifact.
7. Promotion gate (§8) — champion/challenger on the validation metric.
8. Publish (§9, `MODEL_CONTRACT.md`).

Further loop properties:

- **Cadence:** nightly cron or manual dispatch; skipped when new labels
  since the watermark are ≤ 50 (master plan §6).
- **Determinism:** seeded RNG everywhere, sorted iteration order, no
  timestamps in artifacts — re-runs yield byte-identical `metrics.json`
  (established by PR #18; required of all future training code).
- **Config:** hermetic TOML; unknown/missing keys fail closed (PR #18).
- **Compute:** `compute = "cpu"|"gpu"` remains the single GPU-worker
  seam (PR #18); the nightly job targets the GPU worker when available.
- **Fixture scores** are recorded with the champion when it is
  promoted, next to its model and val metrics (and in the gate's
  registry record), so the nightly job compares against the champion's
  fixture scores without re-running the champion. A change to the
  fixture set re-scores the champion once (§6.3).

## 6. Evaluation

### 6.1 Metrics (aligns with PR #19)

`Training/evaluate.py` scores a predictions file against the holdout
split and writes a deterministic `holdout_report.json` next to the
artifact:

- **Detection rate** — temporal IoU ≥ 0.5, name-agnostic (did we find
  the trick?).
- **Segment precision / recall / F1** — name match required (did we
  find it *and* name it?).
- **Name accuracy given detection** — of the detected segments, how many
  names are right.
- **Per-name precision/recall** — exposes weak vocabulary entries and
  guides taxonomy curation. Published with each promoted model as
  `name_metrics` (`MODEL_CONTRACT.md` §1): per canonical name,
  `precision`, `recall`, `holdout_count`, and `train_count` (that
  name's training examples). It is what the app shows users as "the
  model now knows this trick this well", so a name with fewer than 5
  holdout examples publishes its counts with `null` precision and
  recall rather than a number that small a sample can't support.
  *(Judgment call on 5.)* Precision is also `null` for a name the
  model never predicted on the holdout (0 of 0 is undefined).
  `Training/name_metrics.py` writes it as `name_metrics.json` next to
  the holdout report, taking `train_count` from `train.py`'s
  `metrics.json` (`train_name_counts`), the counts §2.7 trains with.
- **Background false-positive count** — spurious segments fired in
  unlabeled regions.
- **By origin** — name accuracy and segment F1 split by label `origin`
  and by blind vs. not (§6.4), reported, not gated. **Proposed (not yet
  implemented)** — tracked as turnip-ml#40; the evaluator does not split
  by origin yet.

Additionally recommended for the champion/challenger comparison:
**mAP at tIoU ∈ {0.3, 0.5, 0.7}** as the segment-quality summary. The
evaluator (PR #19) computes the core set above except the By-origin split
(§6.4, proposed); mAP is the proposed promotion-facing roll-up.

Deliberately **not** PCK: PCK is a pose-estimation metric. Pose
estimation is MoveNet's job, and fine-tuning it is off the table
(per the PR #19 discussion).

### 6.2 Holdout protocol

- The holdout split is admin-curated, flagged by the farm (§2.6). The
  evaluator rejects predictions for non-holdout or unknown samples —
  fail closed, never silently evaluated (PR #19).
- The evaluator is decoupled from training: it scores predictions
  files, so it works with any architecture emitting the output contract,
  including the §4.2 proposal, without duplicating model math.
- The holdout report is written next to the model artifact, uploaded to
  R2, and referenced from the model manifest (`holdout_report_r2_key`).
  It is recorded for every nightly candidate; the promotion decision
  itself is the validation-metric gate (§8).
- The report carries the `val − holdout` gap that measures person
  leakage (§2.6). The holdout's people are outside the contributor
  pool, so a model that learned individuals rather than tricks shows
  up as a gap here.
- **Anonymity evidence: membership inference.** Every device receives
  the model, so treating it as anonymous needs evidence
  (`BACKEND_DESIGN.md` §9 Q8, EDPB Opinion 28/2024). The holdout report
  carries a membership-inference check (`Training/membership_inference.py`):
  can the model's outputs tell training sources from validation sources
  better than chance?
  - **Attack:** a confidence attack (Yeom et al., 2018). Each window
    scores the model's probability for its true label, windowed and
    standardized as training saw it; a source scores the mean over its
    windows. A window whose label the model has no class for is left
    out and counted.
  - **Non-members: the validation sources.** They come from the same
    contributor pool as the training sources and differ from them only
    in not being trained on, so the AUC measures memorized sources, not
    a shift in who is filmed. The curated holdout (§2.6) is a few people
    outside the pool, too few sources to reach the minimum below. A
    model that learned a person rather than their sources can pass,
    since the same people are on both sides; the `val − holdout` gap
    above watches for that.
  - **Measure:** the ROC AUC of training-source scores against
    validation-source scores. 0.5 is chance.
  - **Pass** iff AUC ≤ 0.60 and each side has at least 20 sources.
    *(Judgment call on both, §10 Q6; the maintainer confirmed 20.)*
    With 20 validation sources a model that leaks nothing still scores
    above 0.60 in about 7% of runs; fewer sources give no evidence
    either way, so the check fails rather than pass on noise.
  - The promotion gate archives a challenger that did not pass (§8).
- **Scheduled retrain.** Models are retrained from scratch on a set
  schedule, so deleted data leaves within one cycle (§2.1, scheduled
  retrain).
- **Release checks: nothing but the model ships.** No pose sequences
  and no per-example embeddings ship inside a model artifact (the
  second is the farm's privacy plan, `BACKEND_DESIGN.md` §8.1).
  `Training/publish_model.py` runs `Training/release_checks.py` on the
  exported zip before anything is uploaded, and a failure publishes
  nothing. The checks are allow-lists, so whatever is not one of the
  model's parameters fails however it is stored:
  - the checkpoint holds only the model's keys, at the shapes the
    export reads;
  - the zip holds only the package's spec, weight file and manifest;
  - every floating-point value in the Core ML program equals one of the
    model's parameters (`feat_mean`, `1 / feat_std`, `W`, `b`), and
    every other value (shapes, axes, flags) has at most 8 elements;
  - the weight file holds only blobs the program reads;
  - the metadata, inputs and outputs are the contract's
    (`MODEL_CONTRACT.md` §3). The `window_embeddings` output is computed
    on the device from its own input; it stores nothing.
- **Rare-trick hold-back.** A trick, with its metrics, ships only once
  enough distinct people have contributed it (`BACKEND_DESIGN.md` §8.1).
  - Both numbers come from the farm, which alone knows the accounts
    (`BACKEND_DESIGN.md` §1.2.27, §7.3). Every export page carries
    `trick_contributors`, distinct contributors per canonical trick
    (a trick missing from it has 0), and `contributor_minimum`, the
    count a trick needs (the farm's judgment call, §10 Q12). A trick
    trains iff `contributors >= contributor_minimum`.
  - **Off for now.** *Changed 2026-12 by the maintainer.* Traffic is too
    low for any trick to reach 5 contributors, so with 5 nothing trained
    at all. The farm sends `contributor_minimum` 0: every trick trains,
    unmapped tokens and tricks with no counted contributor included, and
    every curated one ships. A model naming an unmapped token still waits
    for the taxonomy to map it before it is published (§2.2). A page
    without either field still holds every trick back. The farm keeps
    sending the counts, so raising its minimum turns the hold-back back
    on with no change here.
  - Both are the same on every page, but read conservatively: a trick's
    count is its minimum over the pages and the minimum is the greatest
    any page gives.
  - Fail closed: a page without either field holds every trick back,
    whatever the minimum, and an unmapped token (§2.2) has no count, so
    it is held back unless the minimum is 0.
  - `fetch_dataset.py build` holds back every clip carrying a name below
    the minimum, whole, combos included: no trick entry, so no name,
    `train_count` or holdout metric. Its window goes to the sample's
    `held_back_windows`, and training drops every window that overlaps
    one or lies within the §2.5 margin of one, so the trick trains
    neither as a name nor as background.
  - `dataset_manifest.json` lists the held-back names, and
    `publish_model.py` refuses a model that names one. Logs carry only
    how many names and clips were held back.

### 6.3 Fixture regression gate (anti-poisoning)

- **Fixtures:** a trick-labeled fixture set (`Training/fixtures/tricks/`)
  — fixed (pose sequence, labeled segments) pairs covering the core
  vocabulary and known combos, plus background-only sequences. The
  labels are the maintainer's, never inferred from footage or taken
  from the export, so nothing contributed can move them. The set's
  `fixtures.json` (labels plus each pose's SHA-256) is versioned with
  the repo; adding a fixture is a code change, never data-dependent.
  The pose blobs stay out of git, content-addressed in the private
  bucket (`training/fixtures/poses/<sha256>.tkp1.gz`), and are verified
  against their committed hashes before use. The set guards the trick
  model's *output*. Nothing guards its pose *input* any more: the
  pose-accuracy fixtures went with the pose-accuracy harness (PR #22),
  as pose estimation is MoveNet's job (§3).
- **Fixture runner** (`Training/fixture_runner.py`): runs a model over
  every fixture exactly as the holdout predictor runs it, and pools two
  scores over the set. Labeled and predicted segments are matched
  one-to-one at temporal IoU ≥ 0.5, with the evaluator's greedy
  best-IoU matching:
  - `segment_iou` = Σ matched IoU ÷ (labeled + predicted − matched):
    a missed segment and a spurious one (on a background fixture too)
    each count as IoU 0.
  - `name_accuracy` = labeled segments matched with the exact name set
    ÷ labeled segments. Unlike §6.1's name accuracy given detection, it
    does not condition on detection, so finding less lowers both
    scores.

  Its output, `{"fixture_set", "segment_iou", "name_accuracy"}`, is
  byte-identical on re-run. `fixture_set` is a SHA-256 over the whole
  set (ids, labels, pose hashes) and the scoring rule, so any fixture
  change changes it, and the gate refuses to compare scores across it.
- **Gate:** after training a candidate, run it over the fixtures and
  compare segment IoU + name accuracy against the champion's recorded
  fixture scores (`Training/fixture_gate.py`).
- **Recorded champion scores:** a challenger's fixture scores are
  stored with it when it is promoted, next to its model and metrics, so
  the nightly job never re-runs the champion. Each champion is a version
  in the private bucket (`training/champion/versions/<version>/`), made
  current by a pointer written last (`training/champion/current.json`)
  that carries every file's SHA-256. A failed upload therefore leaves
  the old champion whole, and every restore is hash-verified. When the
  scores are missing or carry another `fixture_set` (the set or the
  scoring rule changed), the pipeline re-scores the champion once and
  stores it again as a new version with the new scores.
- **First champion:** with no champion there is nothing to compare
  against, and the nightly path never promotes ungated: the run records
  the challenger's fixture scores and stops. The maintainer seeds the
  first champion explicitly (pipeline dispatch `bootstrap_champion`);
  the gate guards every promotion after it. The bootstrapped champion is
  the fine-tune base and gate baseline but is never published: only a
  gated promotion is (§8). *(Judgment call: an automatic first champion
  would be the one promotion nothing checks.)*
- **Nothing to score:** until the set has a fixture with a labeled
  segment, the gate and promotion don't run, and a bootstrap is refused
  (the first champion needs fixture scores); the pipeline says so and
  changes no champion. The fixture runner is the one judge of this
  (`fixture_runner.py check`). A fixture shorter than the model's window
  is refused rather than scored: the model cannot see it.
- **Regression policy (judgment call):** regression iff
  `challenger_fixture_score < champion_fixture_score − 0.01` (absolute,
  on the composite fixture score, the mean of the two). Any regression
  beyond that tolerance triggers the quarantine flow (§7) and skips
  promotion. No human override exists in the nightly path; the
  maintainer can re-run with an explicit override flag, which is
  logged.

### 6.4 Provenance and rubber-stamping

**Proposed (not yet implemented)** — tracked as turnip-ml#40. The
measures below describe the intended design, not current behavior:
nothing computes them yet, and the nightly summary reports none of
them.

Once the model pre-fills names (`MODEL_CONTRACT.md` §3.3), keeping its
suggestion is the cheapest way to name a clip, and the app's Profile
rewards naming clips. A model trained on names it suggested itself
learns its own mistakes back. Label provenance (§1) makes that
measurable:

- **Keep rate** — on model-proposed clips that were not blind, the
  share of `suggested_names` (the names the model pre-filled) that the
  user kept: labels with `origin: model` ÷ `suggested_names`.
- **Blind agreement** — on blind clips (`suggestions_withheld`), the
  share of `suggested_names` (the names the model would have
  pre-filled) that the user gave anyway, without seeing them.
- **Rubber-stamp gap** = keep rate − blind agreement, per proposing
  model version. Users who judge each suggestion keep it about as
  often as they would have named it unprompted; a large positive gap
  means suggestions are being kept that would not have been given.

All three are computed over the export, so over contributed clips
only, and reported in the nightly summary next to the §6.1 metrics by
origin. A contributed clip always carries at least one name, so a clip
whose suggestions were all removed still appears, through the name the
user gave instead. What the measures cannot see is clips never
contributed, and users may contribute the clips they are surest of —
read the keep rate as a lower bound on how much rubber-stamping the
app's naming as a whole sees. How they are used:

- **Down-weighting.** Training weights labels with `origin: model` on
  non-blind clips by a config constant, default 1.0. When the gap
  stays above 0.1 the maintainer lowers it; the change is a reviewed
  config change, never automatic. *(Judgment call on 0.1.)*
- **Independent evaluation.** Blind clips in the val split are scored
  separately: the model's name accuracy against names given without
  its influence, comparable across model versions.
- **No penalty for blindness.** The app counts a blind clip exactly
  like any other everywhere, the Profile included
  (`turnip-ios/docs/PROFILE_DESIGN.md` §6), so users have no reason to
  treat the blind sample differently, and the sample stays unbiased.

Provenance is client-reported and unverifiable, like the names
themselves; a client that lies about it is a poisoning case, which the
fixture gate (§6.3) remains the defense against.

On-device personalization (`MODEL_CONTRACT.md` §3.5) leaves these
measures as they are. It never pre-fills, so `suggested_names` and
`origin: model` stay the central model's. Its ranking is withheld on
blind clips along with the model's, so blind names stay independent of
both. What it does change, the export cannot see: a name picked from a
personally ranked list arrives as `origin: vocabulary`, and a window the
personal keep layer passed looks like any other model proposal
(`MODEL_CONTRACT.md` §6 item 9).

## 7. Quarantine mechanics (anti-poisoning)

On fixture regression (master plan §6), in order:

1. **Discord alert** via webhook with the metrics delta (challenger vs
   champion fixture scores) and how many sources step 2 quarantines.
   **Counts only:** no source or account IDs. A Discord message
   outlives every deletion; the ids stay in the run's private R2
   record.
2. **Quarantine the sources changed since the watermark:** one
   `data_quarantine` row per source —
   `(source_id, reason, metrics JSONB snapshot, quarantined_at)`, with
   no `user_id`.
   - **Which sources:** every source with a label row changed since the
     previous successful watermark. That is new uploads and relabels of
     old sources alike (a relabel can poison as well as an upload), and
     the same rows the trigger counts (§2.1). It is not "sources with
     `created_at` after the watermark", which would miss relabels.
   - **How the list is built:** a `since=<watermark>` pull taken after
     the dataset pull, so the list covers every new row the challenger
     trained on. A source that changes between the two pulls is
     over-quarantined, which is harmless.
   - **How it reaches the farm:** the pipeline sends the source ids
     explicitly, so the alert and the quarantine list are the same. The
     farm inserts one row per id and skips sources already under an
     open quarantine. The farm does not pick sources by time window: it
     does not know the pipeline's watermark. The gate writes the list
     as `quarantine.json`; the nightly job sends it with
     `Training/report_quarantine.py` (`POST /api/quarantine` body
     `{source_ids, reason, metrics}`, at most 10000 ids per request) and
     holds the watermark until the farm has accepted every request (§5).
     The script checks the farm's answer accounts for every id it sent
     and prints counts only, never the ids.
3. **Training exclusion:** the export excludes sources with an
   unresolved quarantine row (`resolution IS NULL`) or
   `resolution='purged'`; `resolution='released'` rows are re-included.
4. **Skip promotion** for that night's candidate, regardless of its
   validation metrics.
5. **Review workflow:** the maintainer reviews the quarantine queue and
   marks each row **released** (good data — re-included next night) or
   **purged** (bad data — excluded permanently). To find who uploaded a
   purged source, the maintainer reads the farm's `source_attribution`,
   which links a source to the account that last wrote it until that
   account is deleted. Repeated purges traced to one account feed the
   `users.is_blocked` decision, which remains a manual call.
6. The next nightly run retries with the quarantine applied. The loop
   cannot promote poisoned data even when validation metrics look fine,
   because the fixture gate (§6.3) runs **before** the promotion gate.

**Volume spikes.** The Profile makes contribution volume spiky — a new
release, a popular achievement — and a regression on a spike night
quarantines every source changed that night, not only the bad ones.
Accepted for now: the review releases the good sources, and the cost is
a day's delay for them. Revisit if a spike night's queue is more than
one review can clear.

## 8. Promotion (aligns with PR #20)

- **Champion/challenger:** `Training/promote.py` compares the
  challenger's `metrics.json` against the champion's. Promote iff the
  challenger passed the membership-inference check in its holdout
  report (§6.2) and beats the champion by **≥ 1% relative** improvement
  on the configured validation metric —
  `(challenger − champion) / champion ≥ 0.01` (PR #20). A challenger
  that did not pass the check archives whatever its metric, and a
  report without the check is an input error.
- **Refresh:** a scheduled retrain (§2.1) exists to replace the
  champion, whose weights still carry data deleted since it was
  trained, so it need not beat the champion. `promote.py --refresh`
  promotes it unless it is more than 2% worse, relative
  (`(challenger − champion) / champion ≥ −0.02`). *(Judgment call on
  2%.)* The fixture gate runs before it as for every challenger, and
  a refresh that did not pass the membership-inference check archives
  like any other.
- **Judgment call:** for the production architecture (§4.2), the
  promotion metric should be the segment-quality composite (segment F1
  / mAP), not raw window accuracy — `val_accuracy` (PR #20's default)
  is the right default for the §4.1 windowed baseline only. The gate's
  `--metric` flag already supports this; the nightly config chooses
  the metric appropriate to the active architecture.
- Exit codes: 0 = promote, 3 = archive, 2 = input error (fail closed).
  Each decision is appended to the model registry (local
  `Training/registry.json`; the nightly job keeps it in the private
  bucket as `training/registry.json`, next to every champion version;
  the farm's `models` table once `POST /api/models` exists).
- **Gate order:** holdout evaluation and the membership-inference check
  (§6.2, recorded) → fixture regression (§6.3) → promotion gate. A
  candidate that regresses on fixtures never reaches champion/challenger
  comparison. A bootstrapped first champion (§6.3) passes no gate, the
  check included; it is never published.
- **Rollback:** the registry and the farm `models` table retain every
  promoted champion. Rollback publishes a new `models` row that
  re-promotes the previous champion's artifacts — a new unique
  `version` (`trick-v<major>.<minor>-rb<N>`, e.g. `trick-v1.3-rb1`;
  versions are never re-published, so the rollback needs its own) with
  `promoted_at = now()`. The manifest follows because "current" is the
  row with the greatest non-null `promoted_at` (BACKEND_DESIGN.md §4).
  A champion trained on more than 1,000 sources re-sends its list in
  pages, as any publish does (MODEL_CONTRACT.md §2). No retraining, no
  re-point endpoint — see MODEL_CONTRACT.md §5 for the full procedure.

## 9. Versioning

- **Model version:** `trick-v<major>.<minor>` (judgment call).
  Minor = retrain on new data, same architecture and taxonomy major.
  Major = architecture change, or a taxonomy change that alters the
  output space (canonical renames/removals).
- **Taxonomy coupling:** every model records the `taxonomy_version` it
  trained on (in `models.taxonomy_version` and the manifest). A
  taxonomy change that renames or removes canonical names forces a
  model major bump — otherwise the model's name outputs would disagree
  with the current vocabulary. Additive vocabulary growth (new names
  only) is a minor bump.
- `taxonomy_version` itself is a monotonic int, bumped when canonical
  names are added or changed (master plan §2).
- **What a promoted model publishes beyond its artifact:** its
  `name_metrics` (§6.1) and `training_source_ids`, the `source_id`s of
  its train split, both sent with `POST /api/models` (a list over 1,000
  ids in pages ahead of it, `MODEL_CONTRACT.md` §2). The farm turns
  the list into each owner's `trained_in` (`BACKEND_DESIGN.md`
  §1.2.20). The registry keeps both per version, so a rollback
  re-sends the re-promoted champion's own list (§8).
- **Input format:** the published model reads `TKP1`-shaped pose,
  `T × 52` (`MODEL_CONTRACT.md` §3.1). The segment pipeline's `TKS1`
  input and its client transform (`MODEL_CONTRACT.md` §3.6) are
  removed. The currently published model reads `TKP1`, so going back
  needs no input-format change and no `min_client_version` bump.

## 10. Open questions

1. Unmapped raw labels (§2.2) — keep-training-with-logging vs
   fail-closed exclusion.
2. Background margin width (§2.5) — ±2 s is a starting guess; tune
   against validation.
3. Fixture regression tolerance (§6.3) — 0.01 absolute is a starting
   point.
4. On-device budget (§4.2) — ≤ 2 M params / < 100 ms needs on-device
   measurement before it can gate anything.
5. Promotion metric for the production architecture (§8) — segment
   composite vs window accuracy.
6. Membership-inference check (§6.2) — a confidence attack against the
   validation sources, passing at AUC ≤ 0.60 with at least 20 sources a
   side (20 confirmed by the maintainer), is a starting point. A
   stronger attack (shadow models, per-window rather than per-source
   scores) may replace it.
7. Person-leakage threshold (§2.6) — 0.05 absolute over three promoted
   runs is a starting point.
8. Class-balance scheme (§2.7) — 1/√count is a starting point.
9. Down-weighting kept suggestions (§6.4) — the 0.1 rubber-stamp gap
   that prompts it, and how far to lower the weight.
10. Landed or bailed (master plan §9 Q4) — if clips gain an optional
    outcome, whether a bail trains as its trick, as a separate class,
    or not at all.
11. Offline check of on-device personalization (`MODEL_CONTRACT.md`
    §3.5) — the export never carries a contribution's account link, so
    the export cannot group contributions by user. Replaying personalization per
    source (built on a source's earlier clips, scored on its later ones)
    is the closest offline proxy, and the contract's fixed clip-embedding
    rule makes that replay match the client.
12. Rare-trick hold-back (§6.2) — the farm's `contributor_minimum` was 5
    distinct contributors before a trick ships; it is 0 (off) while
    traffic is too low for any trick to reach 5. Open: when to turn it
    back on, and at what count. The
    retrain schedule that bounds how long deleted data stays in a model
    (§2.1) is a starting point too: a from-scratch retrain every 30 days
    that replaces the champion unless it is more than 2% worse. A
    refresh refused 7 days in a row alerts on Discord every refused
    night after, and keeps retrying nightly (§2.1); 7 is a starting
    point. Open: whether a long-overdue refresh should ever replace the
    champion without passing its gates.
13. Admin-curated holdout (§2.6) — *resolved.* The farm flags the
    curated footage per export row (`holdout`), and the holdout split is
    exactly the flagged sources; the pipeline keeps no id list. A
    missing flag is false, so an export from before the field yields no
    holdout and the pipeline stops before training.
14. Quarantine (§7) — *resolved.* `report_quarantine.py` sends the
    changed sources' ids as `source_ids` again; the farm's answer is
    checked against them and only counts are printed or alerted.
15. Windows and margin (§2.5, §4.1) — *resolved.* Whole recordings
    give background its context back, so windows are 1.6 s at a 0.8 s
    stride again with the ±2 s margin, set in seconds in the config.
