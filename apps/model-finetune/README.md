# Model Fine-tune (μSAM + Cellpose) 🔬

Serves [micro-sam](https://github.com/computational-cell-analytics/micro-sam)
(μSAM) for microscopy segmentation and interactive annotation, and adds in-app
fine-tuning of **[Cellpose](https://github.com/MouseLand/cellpose)** — both the
SAM backbone (`cpsam`) and the DINOv3 backbone (`cpdino` / `cpdino-vitb`) — as an
isolated second backend (see *Architecture* below). On the micro-sam side,
**one fine-tuned SAM image encoder stays resident on the GPU and backs three cheap
consumers** (the paper's "Leg B" — one resident encoder, many lightweight
decoders):

1. **Image embedding** — run the encoder once per image; the embedding feeds an
   in-browser ONNX prompt decoder, so "draw a bounding box → get a cell mask"
   needs no GPU round-trip per prompt.
2. **Automatic instance segmentation (AIS decoder)** — the UNETR instance
   decoder on the generalist models produces a full instance label mask without
   prompts. This is the propose-and-prune pre-segmentation.
3. **ONNX prompt decoder** — the lightweight interactive decoder exported to
   ONNX bytes for `onnxruntime-web`.

Motivated by annotation ergonomics and low-contrast brightfield (where drawing
masks from scratch is slow); **not** an accuracy claim over Cellpose-SAM.

## Architecture (CPU entry + two GPU runtimes)

Like `model-runner`, the app is split into a **CPU `EntryApp`** (`entry.py`) and
GPU runtimes; only the entry is named in the manifest and it composes the
runtimes by type hint. The client always talks to the entry.

- **EntryApp** (CPU, 1 replica) — Hypha/S3 transport, training data
  materialization, session orchestration, and request routing to the runtimes.
- **RuntimeApp** (GPU, autoscaling `min=1 / max=3`, `runtime.py`) — the micro-sam
  backend: resident SAM encoder, a single `asyncio` **GPU lock over every GPU op**
  (serving *and* training), and fine-tuning in a **subprocess** (VRAM fully
  reclaimed on exit; the resident inference model is evicted first).
- **CellposeRuntime** (GPU, same shape, `runtime_cellpose.py`) — the Cellpose
  backend (`cpsam`, `cpdino`, `cpdino-vitb`), in its **own pip env**: cellpose
  pins `numpy==1.26.4` while micro-sam's `python-elf` needs `numpy>=2`, so the two
  backends cannot share a deployment. The env also carries `dinov3` for the cpdino
  ViT backbone. The entry routes by `model_type` (`cpsam`/`cpdino*` →
  CellposeRuntime, `vit_*` → RuntimeApp). Only one fine-tuning runs at a time
  across **both** backends (a single entry-side training lock).

Because each GPU runtime autoscales, a long training run holds one GPU replica's
lock while a concurrent inference request spins up and runs on the **second GPU
replica** — training and inference at the same time. Returned arrays are
hypha-rpc ndarray wire-dicts, which decode to real ndarrays on the client.

## Models

Pick a generalist for your modality — all six carry the AIS decoder, so automatic
segmentation works out of the box. Light-microscopy (`*_lm`) for
brightfield/fluorescence cells; EM-organelles (`*_em_organelles`) for organelles
in electron microscopy. Their weights load from **version-pinned bioimage.io
records** (`runtime.py` `ZOO_MODELS`), so a zoo-side update never changes what is
served without an app release.

| `model_type` | Notes |
|---|---|
| `vit_l_lm` (default) | Best quality for cells & nuclei in LM (~5 GB resident) |
| `vit_b_lm`, `vit_t_lm` | Lighter/faster LM, lower quality |
| `vit_l_em_organelles`, `vit_b_em_organelles`, `vit_t_em_organelles` | Organelles in EM (AIS decoder) |
| `vit_b`, `vit_l`, `vit_h` | Base SAM — no AIS decoder → AMG fallback |
| `cpsam` | Cellpose-SAM (SAM ViT-L backbone) — routed to the isolated CellposeRuntime; segmentation only (no embedding/ONNX). Best for fine-tuning cell segmentation with dense masks. |
| `cpdino`, `cpdino-vitb` | Cellpose-DINO (DINOv3 ViT-L / ViT-B backbone) — same CellposeRuntime, segmentation only. `cpdino-vitb` is the lighter ViT-B variant. |

Switching `model_type` frees the previous model's VRAM and loads the new one
(one resident at a time, per runtime).

## Who can do what with a run identifier

A run belongs to the token that started it, not to all tokens of the same person: a token made
for one program must not be able to stop or delete everything else that person trained.

**A run identifier grants access to that run. Sharing the identifier is how you share the run, and it cannot be withdrawn.** An identifier is a timestamp plus 32 random bits, so nobody will guess one — but anyone you give it to keeps what it grants for as long as the run exists. There is no revoke, and there is no list of who holds it.

What holding an identifier lets anyone do:

| Call | Who | |
|---|---|---|
| `get_training_status(session_id)` | anyone holding the identifier | what was trained, the configuration, and how far it got |
| `get_export_status(export_id)` | the export's creator, or `rw`/admin on `bioimage-io` | ⚠ **hands over the weights** — a READY record carries `download_url`, a 6-hour presigned link to the packaged weights, and `resume_checkpoint_file` |
| `push_export(export_id)` | the export's creator, or `rw`/admin on `bioimage-io` | ⚠ streams the package to any presigned URL the caller supplies |
| `infer(session_id=…)` | anyone holding the identifier | **run inference with the run's model** |
| `compute_embedding(session_id=…)` | anyone holding the identifier | likewise |
| `stop_training(session_id)` | the run's owner, or `rw`/admin on `bioimage-io` | acts on somebody else's run |
| `export_model(session_id=…)` | the run's owner, or `rw`/admin on `bioimage-io` | hands out the weights |
| `contribute(session_id=…)` | the run's owner, or `rw`/admin on `bioimage-io` | publishes them into the shared pool |
| `start_training(resume_session_id=…)` | the run's owner, anyone who owns or manages the dataset it was trained on, or `rw`/admin on `bioimage-io` | continues training from the checkpoint, producing a model derived from it |

The line is not "touches the weights" — it is whether the call **hands out or creates** weights. Inference returns an *output* computed with the model; the caller never receives the checkpoint and no new model derives from it. Several people trying one run's model in a shared notebook is the intended flow, so inference is deliberately open to any holder of the run identifier. Exporting, contributing and resuming each put the weights themselves in somebody's hands, so none of them is open to a stranger holding the id. Exporting and contributing need the run's owner or a holder of `rw`/admin on `bioimage-io`. **Resuming is deliberately wider**: it also admits anyone who owns or manages the dataset the run was trained on, because a run's collaborators are its dataset's managers and a colleague should be able to carry the work on — while disposing of somebody else's run is not something sharing a dataset consents to.

⚠ **An export handle is not a progress token — treat it as the weights themselves.** A READY export record carries `download_url`, a presigned link to the packaged weights with a six-hour life, plus `resume_checkpoint_file`, and `push_export` streams the whole package to any presigned URL the caller supplies.

**An `export_id` is bound to the identity that created it**, so it is not a shareable link: `get_export_status` and `push_export` are allowed only for the caller `export_model` recorded, or for a holder of `rw`/admin on `bioimage-io`. A refusal does not say whether the export exists, so a wrong id and somebody else's id are answered identically. An export minted before that rule existed records no creator and is admin-only; those expire within hours. If you want somebody to see a run or try its model, share the run identifier — not an export handle.

For the per-caller run listing, and what an id does and does not grant, see `list_training_sessions` under Methods below; that paragraph is the authoritative one and this section does not restate it.

## Methods

- **`infer(input_arrays=None, embeddings=None, model_type="vit_l_lm", min_size=None, session_id=None)`**
  Automatic μSAM instance segmentation (propose-and-prune). Returns a **bare
  list**, one item per input, each `{"output": <int32 [H,W] instance label
  mask>}` (bg 0, one positive int per object). Pass **`input_arrays`** (numpy
  arrays HxW/HxWx3/3xHxW, http(s) URLs, or `get_upload_url` file paths) **or**
  **`embeddings`** — a list of precomputed embeddings (an `embedding_url` from
  `compute_embedding(return_url=True)`, or a `compute_embedding` result dict).
  With `embeddings` the AIS decoder runs on the stored embedding **without
  re-encoding** (the model is inferred from the embedding). `min_size` drops
  smaller objects. `session_id` serves a fine-tuned checkpoint (micro-sam **or**
  cellpose — the session's backend picks the runtime). `model_type` in
  `{cpsam, cpdino, cpdino-vitb}` (or a cellpose `session_id`/`model_id`) routes to
  the Cellpose runtime; `embeddings` are micro-sam only. A `postprocessing` key
  the model does not use has no effect, and each item then carries a `warning`
  that names it.
- **`compute_embedding(inputs, model_type="vit_l_lm", return_url=False, embedding_upload_url=None, session_id=None)`**
  Run the resident encoder once. Returns `{features (1,256,64,64) f32,
  original_image_shape [H,W], input_size [h,w], sam_scale, mask_threshold,
  model_type}`. With `return_url=True` the embedding is saved as a
  self-contained `.npz` in a temporary S3 file and returned as `embedding_url`
  (feed straight to `infer(embeddings=[…])`). With `embedding_upload_url` (a
  presigned PUT URL from `get_upload_url('.npz')`) the `.npz` is stored at your
  own URL instead — you keep the matching download URL for `infer`.
- **`get_onnx_model(model_type="vit_l_lm", quantize=True, session_id=None)`**
  The interactive prompt decoder as ONNX bytes. Fetch once per annotation
  session, run with `onnxruntime-web`, decode each box locally using the
  `compute_embedding` features. **Pass the same `session_id` you passed to
  `compute_embedding`**, so both halves of the decode come from one model;
  omit it and you get the published base model's decoder, which is what
  every caller could already fetch. With a `session_id` only that run's
  owner or a workspace administrator may have the decoder, because it is
  derived from the run's fine-tuned weights — a caller who is neither is
  refused whether or not the run exists. Cached per model type, per
  quantization and, with a `session_id`, per state of the run's checkpoint
  file — the same identity the resident model is keyed on, so a decoder
  fetched while a run is still training is re-exported from reloaded weights
  on the first request after the run writes better ones, rather than served
  from either cache. `compute_embedding` and `get_onnx_model`
  are **micro-sam only** — cpsam has no encoder embedding or ONNX prompt
  decoder.
- **`get_upload_url(file_type)`** Presigned S3 PUT URL for staging an input image
  (`.npy`/`.png`/`.tif`/`.jpg`) or an embedding bundle (`.npz`). **The one-hour
  figure covers BOTH the staged file and the URL** — the file is deleted about an
  hour after this call returns, and the presigned signature expires on the same
  clock. See "Staged files" below.

**Staged files live about an hour, and the clock starts at `get_upload_url`.**
Two things expire, both an hour after you asked for the URL: the **object**,
which `ttl` schedules for deletion, and the **URL itself**, whose signature has a
separate `expires_in` defaulting to the same hour. So it is an upload deadline
*and* a file lifetime — and raising `ttl` alone widens neither in a way a caller
can use, because the signature still dies on the hour.

Two consequences. Staging a dataset by minting many URLs up front and uploading
them in a long sequential loop spends the window on the loop — the first files
staged are near the end of their life by the time the last lands, so mint each
URL next to its own upload. And anything that stages and then **waits** — a run
queued behind another one, a second evaluation pass after a long training — must
re-stage before it uses those paths. A `404` on a staged path is most likely a
deleted file; a never-uploaded path and a typo answer identically.

**Embedding reuse (Leg B).** Encode once, reuse the embedding for both the
in-browser interactive decoder and automatic segmentation without a second
encoder pass:
`image → get_upload_url → compute_embedding(return_url=True) → embedding_url →
infer(embeddings=[embedding_url]) → mask`.

> `device` is chosen internally (CUDA, CPU fallback) — not an API parameter.

### Fine-tuning (train → serve)

Retrain μSAM **or Cellpose** on your own annotated pairs and serve the
just-trained model — no export step needed. Both backends need **dense** labels
(annotate *all* objects per image): micro-sam's AIS decoder
(`with_segmentation_decoder=True`) and cellpose both learn from full instance
masks. Pick the backend with `model_type` (`vit_*` vs `cpsam`/`cpdino`/`cpdino-vitb`);
the same annotated-pair inputs feed both. The cellpose types differ only in
backbone — `cpsam` (SAM ViT-L), `cpdino` (DINOv3 ViT-L), `cpdino-vitb` (DINOv3
ViT-B) — and share the same training/serve/export path; a fine-tuned checkpoint
self-identifies its backbone, so serving is identical.

**Hardware requirements (model gating).** Fine-tuning is gated on GPU VRAM: each
model carries a minimum (`training.MODEL_TRAIN_VRAM_MB`). `get_training_capabilities()`
reports, per model, whether it fits the hardware, and `start_training` rejects an
unfit model immediately rather than OOMing mid-run. The gate is **on/off per model**
at the smallest viable config — it does not cap `n_objects_per_batch`, which stays
your lever to fit a model that does qualify (lower it on small GPUs). On our 16 GB
clusters (deNBI T4, KTH A40-16C slices) `vit_b`/`vit_t`, `cpsam`, `cpdino*` train
fine, while **`vit_l`/`vit_h` are inference-only** — full-encoder ViT-L
fine-tuning needs >16 GB (an A100/A40), though ViT-L *inference* runs on 16 GB.

`cpsam` trains on a card with 12 GB: everything the app holds peaked at 9.4 GB with images of 1024
pixels a side and at 9.9 GB with 4096. Images of 8192 pixels a side did not fit, because Cellpose
turns a whole image on the card; cut such images into pieces. A `batch_size` above 1 was not
measured on so small a card. The gate compares the card's total memory, so other programs on it
can still take the room.

**Busy is not gone.** Calls that need the GPU wait for it behind trainings and other calls, as long
as the worker lets a call last (ten minutes). Only the tenth caller at once is not kept while a
training or an averaging of a community holds the card: the worker lets ten callers into an app, and the state of the training must stay within
reach. It is refused after some seconds with "The GPU is busy, not gone" and the number of trainings
that run and wait: try again later. "Not available yet" is only said when the GPU part does not run.

`get_training_capabilities()` answers the VRAM question **CPU-side** so it never
wakes a GPU. On a SLURM-autoscaled worker (where a live probe would trigger a cold
GPU allocation and time out the call) deploy the entry with a declared VRAM number:
`deploy_app(..., application_kwargs={"EntryApp": {"declared_gpu_memory_mb": 40960}})`,
matching the launch flavour and assuming one GPU per worker. Capabilities then report
`source: "declared"`; with no declaration they fall back to a live runtime probe
(`source: "detected"`), the default on a warm cluster. Either way `start_training`
enforces against the **real** detected VRAM, so a wrong declaration fails fast at
launch instead of OOMing mid-train.

- **`get_training_capabilities()`** → `{gpus: {microsam, cellpose}, models: [{model_type, backend, min_gpu_memory_mb, trainable, reason, family, size, source}, ...], parameters: [{name, applies_to, type, default, min, max, description}, ...]}`.
  Which models the worker's GPU(s) can fine-tune, so a UI can offer every model
  and grey out the unfit ones. `trainable` is `false` when the total VRAM is below
  the model's minimum (e.g. `vit_l`/`vit_h` on a 16 GB card), and `null` when that
  backend's runtime is unavailable. `source` says where the VRAM figure came from
  — `declared` (deploy-time config), `detected` (live probe), or `unavailable`
  (runtime down, pairs with `trainable: null`). `family` ∈ `{lm,
  em_organelles, sam, cpsam, cpdino}` and `size` ∈ `{tiny, base, large, huge}`
  are machine-readable grouping keys so a UI needn't string-match `model_type`.
  `parameters` is the `start_training` control schema, derived from its signature
  (so it never drifts): each entry carries the numeric bounds (`min`/`max`),
  `default`, and `applies_to` (which backends the control affects — micro-sam,
  cellpose, or both). `start_training` **hard-rejects** a model whose backend GPU
  can't fit it (a clear `ValueError` up front, instead of a mid-training CUDA
  OOM). See *Hardware requirements* below.
- **`start_training(train_images, train_labels, val_images=None, val_labels=None, model_type="vit_l_lm", n_epochs=None, n_objects_per_batch=8, patch_size=512, diam_mean=30.0, batch_size=1, learning_rate=1e-5, val_fraction=None, n_samples=None, resume_session_id=None, init_checkpoint=None, metrics=None, label="", seed=0, method="full")`**
  Starts a background fine-tuning session and returns immediately with the
  status (incl. `session_id`). `train_images` are arrays / URLs / `get_upload_url`
  paths; `train_labels` are dense instance masks (`.tif`/`.png`/`.npy`) or a
  `.geojson` FeatureCollection of polygons (rasterized to instances). Polygon
  coordinates are **image pixels in `(x, y)` order, origin at the top-left pixel
  and y increasing downward** — the raster convention, not y-up. One instance per
  polygon **part**, numbered from 1 in document order: a `Polygon` is one
  instance, and **each part of a `MultiPolygon` is its own**, so the count is per
  part and not per feature. Only the outer ring of each part is drawn, so an
  interior ring (a hole) **adds no instance**: it is filled with the outer id
  rather than cut out, and a holed polygon is one instance, not two. A
  FeatureCollection that carries polygons but rasterizes to nothing is rejected
  rather than trained on; a **y-up** one is not, because it rasterizes mirrored
  with every polygon still inside the image, so nothing raises and the run trains
  on wrong masks. Flip y before uploading if your annotator writes y-up.
  A feature with `properties.kind == "region"` marks an annotated area, not an
  object: it is not drawn and takes no instance id (the count skipped is logged
  per image). A FeatureCollection holding only regions is refused with
  `[refusal:annotation_only_regions]`.
  `n_objects_per_batch`/`patch_size` are micro-sam knobs; `diam_mean` (mean object
  diameter, px) is the cellpose knob (cpsam and cpdino alike). Only one session
  trains at a time across both backends (`QUEUED` while another holds the slot).
  **Images held back.** Without `val_images` the app holds back a fifth of the images from
  10 images on. With fewer, every image is used for training: the validation then runs on
  the training images (`val_reused_train`), no `pixel` or `instance` score is made, and the
  reply and the status say in `quality_note` that no quality was measured. Compare the
  model with the untouched one on a few more annotated images before you use it. A
  `val_fraction` you give always holds. Cellpose keeps the weights of the end of the
  training in either case; micro-sam keeps the epoch with the lowest validation loss, here
  on the training images.
  **Length.** Leave `n_epochs` out and the app decides: 5 epochs, but at least 500 training
  steps, however few the images are. Cellpose then draws the images again and again; before,
  3 images were 10 steps. micro-sam draws at least 100 crops an epoch by itself, so for it
  this matters only with a `batch_size` above 1. A number you give is used as it is, and
  `n_samples` counts as one for micro-sam. External trainers get 5 epochs. The status names
  the steps (`n_steps`), the minutes to expect (`expected_minutes`, a range over the GPUs it
  was measured on, for Cellpose-SAM only) and says in `length_warning` when they are few,
  or when there is only one training image. 500 steps are a safe default, not the best length: they were
  measured for Cellpose-SAM on 2D images with one channel, with 1, 3 and 10 training
  images, about a minute on a fast GPU. They were not measured for Cellpose-DINO, micro-SAM
  or volumes. Where the untouched model already does well (F1 above about 0.65) training
  brought little, and single runs came back worse: compare the result with the untouched
  model on images that were not trained on.
  **Small added weights (`method="lora"`).** For Cellpose-SAM only, and never the default. All
  weights stay as they are; small ones beside the attention of every block are trained, and
  the output layers. In our tests it was as accurate on average as training all weights, not
  better: on 14 image sets with 3 annotated images, also through this app (84 trainings), and on
  11 sets with 1 and with 10 images, where the tie with 10 was less certain. A single training
  can differ in either direction. What it saves is GPU memory, about half in the training
  itself (the whole app peaked at 5.6 instead of 9.4 GB), and size: the session keeps an ordinary
  Cellpose checkpoint, so everything else works as usual, and beside it `lora.pt`, about 22 MB
  with only what was learned. That file names what it belongs to (`trained_from`, with the
  checksum of the weights the run began from); added to other weights it gives another model. An
  exported package holds it too, if the run began from Cellpose-SAM itself. The method sets its
  own learning rate, and another one is refused: three times higher, some trainings ended with a
  model that finds nothing. Such a run, and one that goes on from it, cannot be contributed to a
  community yet; that has not been tested. An exported model that comes back as
  `init_checkpoint` cannot be recognised: please do not contribute what was trained from one.
  **A model that finds nothing.** After every Cellpose training the app looks at up to three of the
  training images. If the model finds no object in any of them although their masks hold some,
  the status says so in `result_warning`. The loss curve does not show this.
  **Seed.** With `seed` above 0 (Cellpose only) two runs with the same images and settings
  draw the same images, augmentations and network masks, so an experiment can be repeated.
  On the same kind of GPU the curves were identical; on another kind they are not. 0, the
  default, trains as before. A micro-sam run with a seed is refused. The seed is in the
  run's configuration and in the record of a contribution to a pool.
  micro-sam trains on crops of `patch_size`, or of the smallest TRAINING image if that is
  smaller; a smaller validation image is padded. Every crop holds an object of at least 25
  connected pixels with some background: where chance finds none, it is cut around an
  object. Images without such an object are left out and counted
  (`n_train_images_without_objects`, `n_val_images_without_objects`); if none is left the
  run ends before the training and says why. A run that fails later keeps its best model.
  The starting checkpoint comes from one of three sources: the base model
  (default), `resume_session_id` (continue a prior session on this worker), or
  `init_checkpoint` — an http(s) URL (or `get_upload_url` path) to a weights file
  to fine-tune *from*, e.g. an exported BioImage.IO draft's
  `resume_checkpoint_file`. This closes the train → export → refine loop with a
  replica-independent checkpoint. `resume_session_id` and `init_checkpoint` are
  mutually exclusive, and `model_type` must match the checkpoint's architecture.
  `metrics` selects which quantitative metrics to compute, from the **fixed set**
  `["loss", "pixel", "instance"]` (cellpose backend). The set is closed: an
  unrecognised name raises a `ValueError` naming the valid ones rather than being
  silently ignored, because in the returned status a typo and a metric that
  legitimately produced nothing look identical. `"loss"` is the per-epoch
  train/validation loss curves `train_seg` already computes — free, so it is the
  default. `"pixel"` and `"instance"` score the finished model on the validation
  split and therefore need `val_images`/`val_labels`; they share a single
  inference pass, so asking for both costs the same forward passes as either
  alone. `"instance"` additionally runs Hungarian matching at three IoU
  thresholds — the expensive part, and why it is never computed unless asked.
  Pass `metrics=[]` to compute none. Defaults to `["loss"]`; results surface in
  `get_training_status`.
- **`preflight_training_dataset(train_images, train_labels, val_images=None, val_labels=None, enable_clahe=False, stage=True)`**
  Validate and ingest a dataset from an external store *before* committing to a run.
  `train_images`/`train_labels` are http(s) URLs (e.g. BioImage Archive FIRE files) or
  `get_upload_url` paths, paired 1:1. Each pair is resolved and checked (readable,
  matching H×W, a 2-D integer instance-label map with ≥1 object); a bad or missing
  source is reported per-pair as `{ok: false, error}` rather than failing the batch.
  With `stage=True` (default) the prepared arrays are re-staged into the app's temp
  store and the returned `train_images`/`train_labels` URL lists feed straight into
  `start_training` (call it promptly — the re-staged files are deleted about an
  hour after they were staged, so a dataset prepared and then left to wait has to
  be prepared again: see "Staged files" above). `enable_clahe`
  applies contrast-limited adaptive histogram equalisation while staging (forces
  `stage` on) — reintroducing the old Cellpose app's CLAHE as an explicit opt-in for
  low-contrast fluorescence. Returns `{ok, train_pair_count, train_pair_ok,
  val_pair_count, pairs:[...], message, train_images?, train_labels?, ...}`.
- **`get_training_status(session_id)`** → `{status, elapsed_s, n_epochs, n_epochs_completed, n_epochs_completed_basis, checkpoint_available, message, ...}`. `status` ∈ `PREPARING | TRAINING | COMPLETED | FAILED | STOPPED`. `n_epochs` is the requested count; `n_epochs_completed` is how many actually ran (updated live during training) — for micro-SAM this can be below `n_epochs` when early stopping fires, so a COMPLETED run with `n_epochs_completed < n_epochs` is expected, not a truncation. **`n_epochs_completed_basis` tells you which kind of number that is**, because the two backends produce different kinds under one name: `measured` (micro-SAM — read from torch_em's per-epoch `latest.pt`, an observation that can disagree with the request) versus `floor_if_completed` (cellpose — `train_seg` has no early stopping and only checkpoints after the full loop, so on COMPLETED the count *equals* `n_epochs` and is a guaranteed lower bound, **not** a measurement that the epochs ran; cellpose exposes no per-epoch counter). Do not read a `floor_if_completed` value as evidence of how long the run ran — it can only ever equal the request. A terminal status carries `terminated_by` (`child` | `supervisor` | `user_stop` | `entry`) recording who wrote it; the child's outcome overrides a bystander's premature terminal, while a user stop is never overwritten by a late completion. For runs that predate this field, retrospective recovery starts by matching an absent `end_time`. Recovering the *epoch count* from there is **micro-SAM only** — read the host-mount `train.log` for its "Finished training after N epochs" line; cellpose's `train_seg` emits no such line. Recovering only the *yes/no* — did the trainer outlive its terminal record — is backend-independent and needs no log parsing: a newest-checkpoint mtime (`latest.pt`/`best.pt`) later than the last `status.json` write means the run kept training past a bystander's premature terminal. Both signals read host-mount files, so neither is reachable through an RPC handle — which is why `n_epochs_completed` is surfaced in status going forward. A COMPLETED cellpose status also carries `metrics_requested` (the normalised selection, so you can tell what was actually computed from what you asked for) plus one field per selected metric. `"loss"` → `train_losses`/`test_losses`, per-epoch, with `test_losses` entries `null` for epochs where `train_seg` skipped validation (it validates only on its `validation_interval` cadence and reports `0.0` off-cadence; a real segmentation loss is never exactly `0.0`, so those are surfaced as `null` rather than as a loss of zero). `"pixel"` → `pixel_metrics` (`{n_val, n_true, n_pred, pixel_accuracy, precision, recall, f1, iou}`) — a foreground/background scorecard pooled over the validation split, **not** an instance metric: a high `iou` there says nothing about whether touching cells were separated. `"instance"` → `instance_metrics` (`{n_val, n_true, n_pred, thresholds, mean_ap, f1, tp, fp, fn}`, the last six keyed by IoU threshold `"0.5"`/`"0.75"`/`"0.9"`) — `mean_ap` is averaged over images, `f1` is micro-averaged from pooled `tp`/`fp`/`fn` so one sparse image cannot outweigh a crowded one. Both held-out metrics are best-effort: if the eval cannot run, the field carries `{error}` and the training run still reports COMPLETED, because a checkpoint that exists must not be reported as a failure over an unscored metric. Note that when no `val_images` are supplied and the train/val split cannot produce a held-out set, status carries `val_reused_train: true` — the validation metrics are then measured on training data and are not a generalisation estimate.
- **Channels, in `get_training_status`.** micro-SAM takes images of 1 or 3 channels.
  For any other count it trains on channel 1 only, and `channels_message` says how many
  images that applied to and how many channels were ignored. Inference does the same and
  says so in the app log. Cellpose is given every channel. A multi-channel TIFF is read
  whole up to 8 channels; one with more pages than that, or with pages labelled as z or
  time, is read as its first page. A label TIFF is always read as its first page: its
  pages are separate masks, not channels.
- **Contention, in `get_training_status`.** `slot_busy` is true when all training
  slots were held at the moment this one started, and `slot_busy_message` says
  so in words. It answers "was my run sharing a worker?", which `status` cannot answer
  during preparation — a contended run and an uncontended one both read `PREPARING` while
  they resolve inputs, so a fault in that phase used to arrive as a bare transport error
  with nothing attributing it. The field is the state AT SUBMISSION and is never written
  back, so it stays true-as-written on a finished run; the live "is it waiting now?" is
  `status` reaching `QUEUED`. A failure under contention carries the same note appended to
  `message`, after the underlying error rather than instead of it.
- **`list_training_sessions()`** → **the runs the CALLER may see**, keyed by `session_id` — not every run on the worker. A run is returned to the caller whose identity it was recorded under, and to anyone who owns or manages the dataset it was trained on (see `dataset_artifact_id` on `start_training`); a run carrying no owner only to a caller holding `rw` or admin on the `bioimage-io` workspace. An anonymous caller is a real identity here (Hypha mints a fresh one per connection), so it sees the runs it started on that connection and no others — which also means an anonymous caller's history does not survive a reconnect. **An empty result means "none that you own", not "none on this worker".**
  **Runs started before owners were recorded have no owner, and are listed only for `bioimage-io` administrators.** That is every run created before version 0.30.38, the release that began recording it. They are not attributed retrospectively — there is no record of who started them, so any attribution would be a guess — and they are not deleted either; they simply do not appear in any ordinary caller's listing. If you trained a model before that version, an administrator can give you its `session_id`, which still grants read access and still lets you run inference with that run's model — but **not** resume training from it: resuming an ownerless run requires `rw`/admin on `bioimage-io`, because with no recorded owner there is nobody for the ownership check to match you against. From 0.30.38 onwards a run is recorded against the caller who started it and appears in that caller's own listing.
  **A run's `session_id` grants read access to that run.** The listing is per-caller, but `get_training_status(session_id)` is not: anyone holding a run's id can read that run's status and the configuration it was trained with. So sharing an id shares the run, and there is no way to withdraw that afterwards — treat an id like a link to the run, not like a name for it. Changing a run is different and is restricted: only the caller it was recorded under, or a holder of `rw`/admin on `bioimage-io`, can stop it, export it, or contribute it to a pool. **Resuming sits between the two**: continuing training from a run's checkpoint is open to its owner, to anyone who owns or manages the dataset it was trained on, and to an administrator — but not to a stranger holding the id. A run's collaborators are its dataset's managers, so a colleague can carry the work on; disposing of somebody else's run is not something sharing a dataset consents to. **An id also lets any caller run inference with that run's fine-tuned model** (`infer`, `compute_embedding`). That is deliberate: those calls return outputs computed with the weights, the caller never receives the checkpoint, and no new model derives from it — and shared sessions exist for several people to try one run's model. So sharing an id shares both viewing the run and running its model, and neither can be withdrawn afterwards.
- **`stop_training(session_id)`** Request cancellation (an in-flight epoch may finish first).
- **`export_model(session_id, name, description="", authors=None, license="CC-BY-4.0", provenance=None)`**
  Build a BioImage.IO package from a COMPLETED session and **self-test it on CPU**
  (`bioimageio.core.test_model`) before saving, so a returned package is already
  spec-valid and reproducible. Async, like `start_training`: returns immediately
  with an `export_id` — poll `get_export_status`. The package shape depends on the
  session's backend:
  - **micro-sam** — a **standard combined SAM+decoder** package: the interactive
    prompt head *and* the AIS decoder in one `{model_state, decoder_state}`
    checkpoint (run without prompts for AIS), via
    `micro_sam.bioimageio.export_sam_model`. `provenance` → `config.microsam_provenance`;
    `license` is **ignored** (`export_sam_model` hard-codes `CC-BY-4.0`). The
    package carries a test example made from a training image. One labelled
    object is enough. A model with a decoder is tried on up to 5 of the images
    until it finds something; if it finds nothing in any, the export is refused
    and says so.
  - **cpsam / cpdino / cpdino-vitb** — a `pytorch_state_dict` package wrapping the
    fine-tuned Cellpose net (`CellposeSAMWrapper` bundled as `model.py`, which
    rebuilds the SAM or DINOv3 backbone from the session's `model_type`, with
    cellpose flow-dynamics postprocessing). The RDF's `output_sample` is a **real
    CPU forward pass** of the wrapper (so `test_model` reproduces it
    deterministically — the served GPU path bypasses this RDF). Its input is a
    256 px crop of a training image; where every object is larger than that, a
    crop on the edge of one, the whole object or, as the last try, the whole image,
    each up to 1024 px. `provenance` →
    `config.cellpose_provenance`; the license is Cellpose's `BSD-3-Clause`. A model
    trained from cpdino or cpdino-vitb also carries `LICENSE.txt` as an attachment, with
    the DINOv3 License beside it, because those weights are derived from DINOv3.

  **Draft-only.** The package is staged on temporary storage; `export_model`
  **publishes nothing**. The frontend creates the draft artifact with the user's
  own token, then either downloads the zip from `download_url` or calls
  `push_export(export_id, files)` to stream the package files straight into the
  draft. `get_export_status` also returns `resume_checkpoint_file` — the name of
  the package's resumable weights file (micro-sam: the combined
  `{model_state, decoder_state}` checkpoint; cellpose: `model_weights.pth`) — to
  feed back into `start_training(init_checkpoint=<presigned url of that file>)`.

  **Several exports of one run do not disturb each other.** Each builds in a folder
  of its own, with its own name, description and authors. Asking again for the
  *same* export while it is still being built — a page that was reloaded does this —
  returns the `export_id` that already runs instead of starting a second build. Any
  difference in the request, or another caller, is a build of its own.

  **How long the files stay.** A package is over 1 GB, so old ones are removed
  whenever an export ends: the files of a failed export at once, those of any other
  export once it ended more than 6 hours ago (as long as `download_url` lives),
  except the newest READY export of each run, which stays. An export that is still
  being built or pushed is never touched. `push_export` of a removed package says
  that it is gone; call `export_model` again and push the new one.

  **An `export_id` is bound to the identity that created it.** Unlike a `session_id`, it is not a shareable link: `get_export_status` and `push_export` are allowed only for the caller `export_model` recorded, or for a holder of `rw`/admin on `bioimage-io`. That is because the READY record carries a presigned `download_url` to the packaged weights with a six-hour life, plus `resume_checkpoint_file`, and `push_export` streams the whole package to any presigned URL the caller supplies — so the id would otherwise hand over the trained weights to whoever learned it. A refusal does not say whether the export exists, so a wrong id and somebody else's id are answered identically. An export minted before this rule existed records no creator and is admin-only; those expire within hours.

**Serve the just-trained model:** once `checkpoint_available` is true, pass
`session_id` to any serving method — the fine-tuned checkpoint flows through the
exact same path as the pretrained model:

```python
sid = (await svc.start_training(train_images=imgs, train_labels=lbls, n_epochs=10))["session_id"]
# poll get_training_status(sid) until status == "COMPLETED"
out = await svc.infer(input_arrays=[img], session_id=sid)          # AIS masks from the fine-tuned model
emb = await svc.compute_embedding(inputs=img, session_id=sid) # embedding from the fine-tuned encoder
```

Sessions live under `~/.bioengine/micro_sam_sessions/<session_id>/`. Use
`export_model(session_id, ...)` to build a standard BioImage.IO package of the
fine-tuned model (draft-only — see the method note above).

## Interactive annotation loop (Option A — in-browser decode)

```
once per session:  onnx = get_onnx_model("vit_l_lm", quantize=True, session_id=S)
once per image:    emb  = compute_embedding(img, session_id=S)
per user box:      decode locally via onnxruntime-web using onnx + emb.features   # no GPU
auto pre-seg:      infer([img], "vit_l_lm") -> [{"output": int32 [H,W]}]          # propose-and-prune
```

## Operator notes

- **Stray `.mutex-<pid>-<uuid>` files in a run's directory are expected and harmless.** Each writer creates one to take the record lock by hard link, and removes it on the way out; a writer that dies mid-write leaves its copy behind. Nothing reads them, and the run listing only looks at directories, so they do not appear as runs. They are not cleaned up automatically: a sweep that deleted another process's lock file would be the same check-then-act race the lock itself is built to avoid. Delete them by hand if a store accumulates many, which means writers are dying.

## Deployment

The app reads `HYPHA_TOKEN` at startup (Hypha connection + S3 upload/download),
so it must be deployed with the token injected:

```python
await worker.deploy_app(
    artifact_id="bioimage-io/model-finetune",
    version="0.17.0",
    application_id="model-finetune",
    hypha_token=HYPHA_TOKEN,
)
```

### Selecting backends (`MODEL_FINETUNE_BACKENDS`)

The two GPU runtimes are independent and **each reserves a whole GPU**, so
running both backends costs **two GPUs** — even to serve one request — and the
app silently *pends* on a one-GPU worker. Set the `MODEL_FINETUNE_BACKENDS`
environment variable at deploy time to run only the backend you need:

- unset (default) → **both** backends (`microsam` + `cellpose`) → two GPUs;
- `cellpose` → only the Cellpose runtime (cpsam / cpdino / cpdino-vitb) → **one GPU**;
- `microsam` → only the micro-sam runtime (all `vit_*`, and the
  `microsam-interactive` trainer's `vit_*-interactive`) → **one GPU**;
- `none` → **no** built-in runtime → **zero GPUs**. For a worker that trains only with external trainers.

The four rules in full, because three of them are easy to get backwards:

1. **Unset, empty and whitespace-only all mean both.** They do not mean "none".
2. **`none` means no built-in runtime at all** — nothing is composed, no GPU is reserved, and no multi-GB runtime pip env is built. Every built-in model type is then reported `trainable: false` with reason "backend not deployed on this worker", exactly as a singly-disabled backend is. External trainers are unaffected: they run on their own services and book nothing here.
3. **Any value that parses to an empty list — `,` or `,,` — does the same thing as `none`.** This is kept working deliberately, so a deployment that found that spelling before there was a documented one does not break, but it is undocumented and `none` is the value to write.
4. **`none` combined with a runtime name is refused** and fails the deployment with a message. "None, except cellpose" has no meaning, and guessing which half was meant would either compose a runtime the operator believed was off or drop one they named — both silently.

Every runtime you do name must be one of `microsam` or `cellpose` — a value naming anything else fails the deployment, and the message now also offers `none`. Note that these are RUNTIMES, not trainer names: `microsam-interactive` is a trainer that rides on the `microsam` runtime, so naming it here is refused; enable `microsam` and it comes with it.

A disabled backend is dropped from the app's composition graph, so it reserves no
GPU and never builds its (multi-GB) pip env. Its model types are reported
`trainable: false` (reason "backend not deployed on this worker") by
`get_training_capabilities()` and rejected by `infer` / `start_training` with a
clear error. Enabling both backends is a two-GPU deployment by design.

**If you get it wrong, the app now tells you.** Asking for more GPUs than the
cluster has used to be invisible. Measured 2026-11-13 on a one-GPU
`external-cluster` worker with both backends enabled: the unplaceable runtime
stays `UPDATING` with its replica `STARTING`, the application stays `DEPLOYING`,
none of it is a failure state and none of it times out — so `deploy_app` returns
successfully and `get_app_status` reads like a slow first start forever. The
CPU-only entry deployment schedules on any node, so it is alive to say what the
GPU deployments cannot:

- a `⚠ GPU placement: …` **warning in the entry's log**, which
  `get_app_status(application_ids=[...])` already returns under
  `deployments.<entry>.logs`, naming the GPU count, the count required and
  `MODEL_FINETUNE_BACKENDS`;
- a **`placement` block** on `get_training_capabilities()`, carrying
  `{backends_enabled, gpus_required, gpus_in_cluster, gpus_free, sufficient,
  detail, advice}` — so the diagnosis arrives in the same response as the
  `runtime unavailable` symptom.

**`sufficient` answers the total, not the free count, and that is deliberate.**
`gpus_in_cluster` is `ray.cluster_resources()` (what the cluster owns) and
`gpus_free` is `ray.available_resources()` (what is unbooked at that instant).
Whether these runtimes can EVER place here is a fact about the total, so only the
total moves `sufficient`. A cluster that owns enough but has none free right now
reads `sufficient: true` with a `detail` saying the runtimes pend until a device
is released — reported, not alarmed. Keying the verdict to the free count would
make it fire at this app's own placed replicas, which hold whole devices, and at
every elastic cluster in the gap between two jobs.

**Which of the two you can read depends on how bad it is**, and that is worth
knowing before you go looking for the wrong one:

| state | what to read |
|---|---|
| one backend over-subscribed, app serving | either — `get_training_capabilities()` is the convenient one |
| every GPU runtime pending, app stuck `DEPLOYING` | **the log only.** The proxy registers the app's Hypha service only once every sibling deployment is serviceable, so nothing can call the app at all. `get_app_status` still returns the entry's log. |

The entry therefore starts with `initial_replicas: 1` so the line is written
without a caller; `min_replicas` stays `0`, so an idle entry still scales to zero.
On a `single-machine` or `slurm` worker you will not reach this state at all — the
worker's own resource check raises `ValueError: Insufficient resources …` and
refuses the deploy. Only in `external-cluster` mode does it downgrade that to a
warning (in the *worker's* log, assuming Ray autoscaling), and that is the mode
KTH and deNBI run.

`sufficient` is three-valued on purpose: `true` (enough GPUs), `false` (a real
shortfall, and `advice` says what to set), or `null` when it cannot be told from
here — no GPU has reported into the cluster yet, which is the normal state on an
elastic SLURM cluster until the autoscaler provides a GPU node, or Ray's view was
unreadable. It is a diagnostic only: it never refuses a deploy and never raises,
because an over-subscribed cluster still serves every CPU method correctly.

Pass it as a deployment env var — the guaranteed vector, since it must be visible
when the app is introspected (an `application_env_vars` entry, or baked into a
purpose-built worker image):

```python
await worker.deploy_app(
    artifact_id="bioimage-io/model-finetune",
    version="0.17.0",
    application_id="model-finetune",
    hypha_token=HYPHA_TOKEN,
    application_env_vars={"*": {"MODEL_FINETUNE_BACKENDS": "cellpose"}},
)
```

Notes:
- First deploy is slow — with **both** backends the two GPU runtime envs
  pip-install in parallel: the micro-sam env (`micro-sam` + `torch-em`,
  `segment-anything`, `bioimage-cpp`, `onnxruntime`) and the Cellpose env
  (`cellpose==4.2.1.1`, `numpy==1.26.4`, plus `dinov3` for the cpdino backbone).
  Selecting a single backend builds only that one env.
- Requires a GPU replica; SAM ViT encoders are large. `vit_l_lm` (default) needs ~5 GB; `vit_b_lm` is lighter
  in a few GB of VRAM.
- micro-sam is pip-installable (no conda/mamba) — `bioimage-cpp` supplies the
  C++ pieces `python-elf` used to need from conda-forge.

### Serving only: turning training off (`MODEL_FINETUNE_TRAINING`)

A site that should serve models but never train them can say so without losing
any serving. This is a different layer from `MODEL_FINETUNE_BACKENDS`: leaving a
backend out of that list removes its runtime, so it stops serving *and* training.
The training switch keeps every composed runtime up — `infer`,
`compute_embedding`, automatic segmentation and `get_onnx_model` all keep
answering — and refuses only `start_training`.

Two settings can turn it off, and **either one is enough** (off wins):

| where | how | scope |
|---|---|---|
| environment variable | `MODEL_FINETUNE_TRAINING=disabled` in the worker image or container, or `application_env_vars={"*": {"MODEL_FINETUNE_TRAINING": "disabled"}}` on `deploy_app` | every deployment that sees the variable |
| deploy argument | `application_kwargs={"EntryApp": {"training_enabled": False}}` on `deploy_app` | this application only |

`MODEL_FINETUNE_TRAINING` accepts `enabled` (the default when unset or empty) or
`disabled`, and also `true`/`false`, `1`/`0`, `yes`/`no`, `on`/`off`. Any other
value fails the deployment with an error naming the variable, rather than
guessing — a typo on a serve-only site must not quietly allow training.
`training_enabled=True` cannot re-enable training where the environment
disables it.

With training off:

- `start_training` raises `TrainingDisabled` before it touches anything, with a
  message that names the setting that turned it off;
- `get_training_capabilities()` returns `training_enabled: false` and
  `training_disabled_reason`, and reports every model `trainable: false` with
  that reason, so a page can hide its training controls;
- the GPU runtimes refuse `train` themselves when the environment variable
  disables it, so a caller holding a runtime handle cannot bypass the entry.

```python
await worker.deploy_app(
    artifact_id="bioimage-io/model-finetune",
    version="<version>",
    application_id="model-finetune",
    hypha_token=HYPHA_TOKEN,
    application_env_vars={"*": {"MODEL_FINETUNE_TRAINING": "disabled"}},
)
```

### Trainers: the interface, external trainers and the allow-list

Everything that trains is a **trainer**, reached through one interface
(`trainers.py`) with four stages:

| stage | called by | built-ins do |
|---|---|---|
| `prepare_data(session_id, train, val, params)` | `start_training`, after inputs are resolved | lay the pairs out on disk (`training.materialize_pairs`) |
| `train(session_id, model_type, params)` | the run task, under the training slot | fine-tune in a subprocess on the GPU runtime |
| `evaluate(images, model_type, checkpoint, generate_kwargs)` | `infer`, `evaluate_community` | run the checkpoint (`auto_segment`) |
| `export(session_id, request)` | `export_model` | build the BioImage.IO package |

micro-SAM (`microsam`), interactive-only micro-SAM (`microsam-interactive`)
and Cellpose-SAM (`cellpose`) are the **built-in** trainers, registered like any
other. What differs between them is data on each trainer's `TrainerSpec`: the
model types it owns, the `start_training` parameters it honours, where its
checkpoint lands, and the optional features it offers (`embedding` and
`onnx_decoder` for both micro-SAM trainers, `automatic_segmentation` for
`microsam` and `cellpose`, `pool_contribution` for Cellpose).

**micro-SAM trains two ways.** `microsam` (model types `vit_*`) fine-tunes the
prompt head *and* the AIS decoder, so its sessions serve both annotation and
`infer`. `microsam-interactive` (model types `<vit model>-interactive`, e.g.
`vit_b_lm-interactive`) fine-tunes the prompt head only
(`with_segmentation_decoder=False`). That is the right choice when the labels
are good for prompting but not for whole-image instance segmentation. It runs
on the same composed runtime (no extra GPU; `MODEL_FINETUNE_BACKENDS=microsam`
enables both). Its sessions refuse `infer` with
`[refusal:feature_unsupported] [feature:automatic_segmentation]`, whatever
model type the call names, and its export is micro-SAM's SAM-only package
(prompt inputs, no decoder).

⚠ **The fine-tuned prompt head reaches the browser only if you ASK for it.**
`get_onnx_model(session_id=...)` exports that run's fine-tuned prompt decoder;
omitting `session_id` exports the BASE model's, as it always did. So a page that
passes a `session_id` to `compute_embedding` and not to `get_onnx_model` still
decodes fine-tuned embeddings with the base decoder — a mixed-weights pairing,
and the one the two calls' defaults produce, because both default to the base
model and only the embedding half is usually remembered. **Pass the same
`session_id` to both.** Nothing reports the mismatch: there is no signature in
the embedding that the decoder could check, and both halves are valid for the
model type, so the page gets slightly worse masks rather than an error. This
applies to `microsam` sessions too. An interactive session's improvement also
reaches users through its exported package, independently of the browser path —
though at the time of writing, building that package fails inside micro-SAM's
own packaging step (`export_sam_model`) for the automatic and interactive
variants alike, so the browser path is in practice the only one that works. That
failure is separate from this one and is being fixed separately; it is recorded
here because it is the reason passing a `session_id` to both calls matters now
rather than later. Also: `infer(model_id=...)` on an exported interactive
package is NOT refused by the feature check, because the package reports
micro-SAM's own model type (`vit_b_lm`, not `vit_b_lm-interactive`). The
call reaches the runtime, where there is no decoder for it to run.

`get_training_capabilities()` lists every
registered trainer under `trainers`, and every model under `models` with its
`backend` (the trainer name) and `allowlisted`.

**Any other trainer is its own Hypha service, called over RPC**, and is added by
deployment configuration without editing this app. It cannot be a composed
sub-deployment: BioEngine composes one named, concretely annotated `__init__`
parameter per sub-deployment, so the composed set is fixed by this app's source.

**It does not have to be a BioEngine app.** This app resolves a trainer by
service id and never asks how that service came to be registered, so both forms
work and the choice is yours:

| form | how it registers | what `service` is |
|---|---|---|
| a plain script or service | `connect_to_server` + `register_service`, as in the skeleton below | `<workspace>/<the id you passed to register_service>` |
| a BioEngine app | `@bioengine.app`, deployed with an `application_id` | `<workspace>/<application_id>` |

In both cases `service` is `<workspace>/<name>` and never a full service id (see
below). A BioEngine app buys you the worker's deployment lifecycle, autoscaling
and pip environment; a plain service is less to operate and is enough if you
already have somewhere to run it. The skeleton below is the plain-service form.

The trainer service exposes:

| method | required | returns |
|---|---|---|
| `describe()` | yes | `{head_address, gpu?: {available, total_mb, device_name}}` — omit `gpu` if the trainer needs none; see below |
| `prepare_data(session_id, train, val, params)` | yes | a dict that may carry references in `train_images` / `train_labels` / `val_images` / `val_labels` |
| `train(session_id, model_type, params)` | yes | returns as soon as the job has STARTED (anything); raise to refuse it. `status` must know the session by the time `train` returns: the first poll follows at once, and `UNKNOWN` then ends the run |
| `status(session_id)` | yes | see below |
| `stop(session_id)` | no | stops the job; without it, `stop_training` only marks the run stopped here |
| `evaluate(images, model_type, checkpoint, generate_kwargs)` | yes | see below |
| `export(session_id, request, checkpoint)` | yes, and it cannot be declined — see below | `{zip_bytes}` or `{download_url}` of a BioImage.IO package zip |

**`status(session_id)`** returns a dict whose `status` is one of these words:

| `status` | meaning | other keys |
|---|---|---|
| `"TRAINING"` | the job is running | `n_epochs_completed?`, `message?`, `metrics?` |
| `"COMPLETED"` | finished | **`checkpoint` (required, a non-empty string)**: the reference this app later passes back to `evaluate` and `export`; `message?`, `metrics?` |
| `"FAILED"` | the job failed | `message?` |
| `"STOPPED"` | the job was stopped | `message?` |
| `"UNKNOWN"` | the trainer has no job by that id (e.g. its pod was replaced and lost its job table) | — |

**Only `"TRAINING"` keeps a run alive.** For a session it does not know, a
trainer must answer `{"status": "UNKNOWN"}`, never `TRAINING`: the run then
ends `FAILED` with `trainer_lost_run`. Any other answer — `{}`, `None`, a word
not in the table — ends the run `FAILED` with `trainer_status_invalid`, and
`COMPLETED` without a `checkpoint` ends it `FAILED` with
`trainer_no_checkpoint`; nothing is substituted for a missing checkpoint. A
trainer with no `status` method at all is refused before its job is started,
with `trainer_status_invalid` (and if the method disappears mid-run, the run
ends at once with the same code rather than reading as unreachable).

**`evaluate(images, model_type, checkpoint, generate_kwargs)`** receives a list
of images (each a 2D `HxW` or `HxWxC` numpy array), the model type, the
`checkpoint` the run's `COMPLETED` answer gave (or `None` for the base model)
and free-form `generate_kwargs`. It returns one result per image, in order, as a
list of dicts each holding at least `masks`: an `HxW` integer instance label
image of that image's height and width, `0` for background and `1..N` for the
N objects. It may add other keys. This app returns the list to `infer`'s caller
unchanged.

**`checkpoint` is `None` when the caller asked for the un-tuned starting model,
and a trainer that has none should raise.** There is no refusal code for this
and nothing translates the error: `infer` has no `except` around the `evaluate`
call, so whatever the trainer raises reaches the caller as that exception's own
message. Raise something a user can read — naming the trainer and saying it has
no base model — because that text is the entire answer they get. Do not return
an empty list or a zero mask instead: both are indistinguishable from a
successful segmentation that found nothing.

**`export` is genuinely mandatory, and there is no way to decline it.** A
trainer whose output is not a BioImage.IO package still has to answer. Returning
neither `zip_bytes` nor `download_url` is not a decline — the app raises
`RuntimeError: trainer '<name>' returned no package (expected 'zip_bytes' or
'download_url')`, with no refusal code — and raising `NotImplementedError`
propagates to the caller the same way `evaluate` does. So if you cannot build a
BioImage.IO package, raise with a message saying so plainly; the run itself is
unaffected, since `export` is only reached when a user asks to export a
finished run. What this app does with the answer is land it locally and stage it
exactly as it does a built-in's, so `zip_bytes` and a `download_url` it can
fetch are equivalent.

A minimal trainer app, as a skeleton (the job runner is yours):

```python
import ray
from hypha_rpc import connect_to_server

JOBS = {}  # session_id -> status dict; SHARE IT ACROSS REPLICAS — see below

async def describe():
    return {"head_address": ray.get_runtime_context().gcs_address}

async def prepare_data(session_id, train, val, params):
    paths = save_pairs(session_id, train, val)            # yours
    return {"train_images": paths.images, "train_labels": paths.labels}

async def train(session_id, model_type, params):
    JOBS[session_id] = {"status": "TRAINING"}
    start_job(session_id, model_type, params, JOBS)       # yours; returns at once
    return {"started": True}

async def status(session_id):
    return JOBS.get(session_id, {"status": "UNKNOWN"})    # never TRAINING here

async def evaluate(images, model_type, checkpoint, generate_kwargs):
    return [{"masks": segment(img, checkpoint)} for img in images]   # HxW ints

async def export(session_id, request, checkpoint):
    return {"zip_bytes": build_package(checkpoint, request)}

server = await connect_to_server({"server_url": SERVER_URL, "token": TOKEN})
await server.register_service({
    "id": "stardist-trainer",
    "config": {"visibility": "protected"},
    "describe": describe, "prepare_data": prepare_data, "train": train,
    "status": status, "evaluate": evaluate, "export": export,
})
```

Registered with the id `stardist-trainer` in workspace `my-workspace`, it is
found as `my-workspace/stardist-trainer` — the same value whether it was
registered by this script or deployed as a BioEngine app with
`application_id="stardist-trainer"`.

**With more than one replica, the job table above MUST be shared.** This is the
one thing the skeleton gets wrong if you copy it as-is, and it is sharper than
"persist it if jobs outlive the process". Training is start-then-poll, and the
poll is a separate RPC that any replica may answer — so a `status` call can land
on a replica where `train` never ran. That replica finds nothing in its own
`JOBS` and answers `UNKNOWN`, which this app treats as the run having ended
(`FAILED` with `trainer_lost_run`), while the job is still running happily on
the other replica. A process-local dict is therefore only safe at exactly one
replica. Put the table somewhere every replica reads — a Ray actor, Redis, a
shared file, the job scheduler itself — or pin the service to one replica and
accept that a restart loses every in-flight run.

`prepare_data` receives `[image, label]` array pairs this app has already
resolved; `train` receives the run record (`training_params.json`): the
`start_training` parameters, the five data keys (`patch_shape`,
`train_images`, `train_labels`, `val_images`, `val_labels`) from
`prepare_data`'s return, and every OTHER key `prepare_data` returned whose value
is JSON. An extra key never overrides a key the app writes or a parameter
the caller passed, so name yours distinctly (e.g. `stardist_stats`).

**A data key `prepare_data` omits is filled in by the app, not left out.** The
five are not "from the trainer" — they are defaulted, so `train` always receives
all five whatever `prepare_data` returned. `patch_shape` falls back to the
`start_training` parameter of that name, and each of the four image lists falls
back to `[]`. So a `prepare_data` that returns only its own references still
sees `patch_shape: [512, 512]` and `train_images: []` in `train`. That is
deliberate: `train` can read all five without checking for their presence. It
also means an empty `train_images` does not tell you the dataset was empty — it
tells you `prepare_data` chose not to pass the images that way, which is the
normal case for a trainer that saved them itself and returned paths.
`training_params` in the registration below is what the training page offers
for this trainer; it does not filter what is passed, so `train` receives every
`start_training` parameter and should ignore the ones it does not use. Training is **start, then poll**: the app
writes `TRAINING`, calls `train`, then calls `status` every 30 s until it
answers anything but `TRAINING`, recording `COMPLETED` (with `checkpoint` as the
run's `checkpoint_ref`), `FAILED` or `STOPPED`. An external run never takes
this worker's training slot. Each answered poll keeps the run
record live; a trainer that does not answer for 10 minutes lets the run read
`STOPPED` and is then recorded `FAILED`. The job belongs to the trainer, not
to a call, so when this app's replica restarts it re-attaches to every run
still `TRAINING` on an external trainer. `stop_training` calls `stop` if the
trainer offers it.

`head_address` identifies the Ray cluster the trainer runs on. It is only
compared between matching services, so any value that is the same for every
replica on one cluster and differs between clusters works. From inside a
BioEngine app, `ray.get_runtime_context().gcs_address` is that value. With a
single matching service it is not consulted.

**A trainer that needs no GPU: set `min_gpu_memory_mb: 0` and omit `describe()`'s
`gpu` key.** Those are two different places and both matter.
`min_gpu_memory_mb` is the field that makes the model report as trainable — it
is the amount this app compares against whatever GPU the runtime has, so `0`
means "nothing to compare" and nothing can be too small. The `gpu` key is
optional, and leaving it out is what says "no GPU, and that is fine": with
`min_gpu_memory_mb: 0` the app reads an absent `gpu` as a trainer that fits.
Reporting `gpu: {available: false}` explicitly is also accepted and reaches the
same verdict — but it is the longer way to say the same thing, so prefer
omitting the key. Report `gpu` only when the trainer actually has a device and
the figure is worth comparing against.

Register it, and allow it to train, with two variables (on the worker or per
deployment via `application_env_vars`):

```python
application_env_vars={"*": {
    "MODEL_FINETUNE_TRAINERS": json.dumps([{
        "name": "stardist",                       # lowercase identifier
        "service": "my-workspace/stardist-trainer",  # <workspace>/<application_id>
        "model_types": ["stardist-2d"],           # must not overlap another trainer
        "training_params": ["n_epochs", "learning_rate"],   # optional
        "min_gpu_memory_mb": 0,                   # optional
    }]),
    "MODEL_FINETUNE_TRAINER_ALLOWLIST": "microsam,microsam-interactive,cellpose,stardist",
}}
```

- **`service` is never a full service id.** A BioEngine service id carries the
  worker's client id, which on Kubernetes is the pod name, so a stored id goes
  stale whenever the pod is replaced. The service is resolved on every call by
  matching `<workspace>/…:<application_id>`. Several matches are accepted only
  when every one reports the same `head_address`, which is the normal case
  during a rolling replacement. Matches on different Ray clusters, or matches
  that do not all report a head address, are refused rather than risk splitting
  a run. A value containing `:` fails the deployment.
- **The allow-list decides which registered trainers may train**, and so which
  the training page may offer. It names TRAINERS, not runtimes:
  `microsam-interactive` is its own entry, so an allow-list written before that
  trainer existed (e.g. `microsam,cellpose`) leaves it switched off. A name that is not a registered trainer fails the
  deployment (so a typo cannot silently refuse the intended trainer). Unset or
  empty means the built-ins only, so
  registering a trainer does not by itself make it trainable; `*` allows every
  registered trainer. `start_training` on a trainer that is not listed raises
  `TrainerNotAllowed` naming the trainer, and its models read
  `trainable: false, allowlisted: false` in `get_training_capabilities()`.
  Serving is not gated by it, and the training switch above still wins over it.
- A malformed `MODEL_FINETUNE_TRAINERS` fails the deployment at import with an
  error naming the field.
- `start_training`'s `model_type` accepts any registered model type, and refuses
  one that no trainer owns.

**Every refusal carries a stable machine-readable code.** Over Hypha RPC a caller
receives the error as a string, so the code is in the message, first, as
`[refusal:<code>]` (match `\[refusal:([a-z_]+)\]`). `get_training_capabilities()`
reports the same code per model as `reason_code` (null when it `fits`), so a
page can say why a model cannot train without attempting a call. Each model
also lists its trainer's optional `features` (e.g. `embedding`; `ignore_mask`: areas of
an image may stay unlabelled, which the other trainers refuse). The codes are a
published contract and are only ever added to, never renamed:

| code | when |
|---|---|
| `unknown_model_type` | no registered trainer owns the model type |
| `trainer_not_allowlisted` | the trainer is not in `MODEL_FINETUNE_TRAINER_ALLOWLIST` |
| `trainer_not_deployed` | the owning built-in is not composed on this worker (`MODEL_FINETUNE_BACKENDS`) |
| `trainer_unavailable` | the trainer did not answer (e.g. its runtime is still starting) |
| `trainer_unreachable` | an external trainer's service could not be found |
| `trainer_ambiguous` | an external trainer matches services on different Ray clusters, or matches that do not report a head address |
| `trainer_config_invalid` | `MODEL_FINETUNE_TRAINERS` / `..._ALLOWLIST` is malformed (fails the deployment) |
| `feature_unsupported` | the trainer lacks the feature the call needs; the message also carries `[feature:<name>]` (`embedding`, `onnx_decoder`, `automatic_segmentation`, `pool_contribution`, `base_checkpoint_preflight`, `ignore_mask`), so a page can tell which |
| `fixed_tile_size` | the model type accepts only one `train_tile_size` |
| `no_gpu` | the trainer's runtime has no GPU |
| `insufficient_gpu_memory` | the GPU is smaller than the model type needs |
| `store_unwritable` | the runtime cannot write its run store |
| `base_checkpoint_unavailable` | this site cannot obtain the model type's base weights (micro-SAM and Cellpose) |
| `training_disabled` | the training switch is off (`MODEL_FINETUNE_TRAINING` / `training_enabled`) |
| `trainer_lost_run` | an external trainer answered `UNKNOWN` for a running session (recorded on the run, which ends `FAILED`) |
| `trainer_status_invalid` | an external trainer's `status` answer had no valid state word (recorded on the run) |
| `trainer_no_checkpoint` | an external trainer answered `COMPLETED` without a `checkpoint` (recorded on the run) |
| `annotation_only_regions` | a GeoJSON label holds only region features (`properties.kind == "region"`), so there is no object to train on |
| `ignore_mask_missing` | the run was prepared with an ignore mask and the mask for an image could not be read back |
| `ignore_mask_shape_mismatch` | an ignore mask does not match the shape of the label it belongs to |
| `ignore_mask_dtype_invalid` | an ignore mask is neither a boolean array nor an integer array holding only 0 and 1. A float mask, a 255-valued PNG or a label image passed by mistake is refused rather than thresholded, because guessing what it meant decides which pixels are trained |
| `ignore_mask_not_applied` | the trainer was asked to honour an ignore mask and could not confirm it did, so the run is refused rather than reported as masked training that did not happen |

Every code in that last group also carries `[feature:ignore_mask]`, and so does the `feature_unsupported` refusal a backend without the capability gives, so one `[feature:…]` read tells a page that a refusal is about ignored pixels whichever of the five it is.

`trainer_lost_run`, `trainer_status_invalid`, `trainer_no_checkpoint` and `ignore_mask_not_applied` are not raised by `start_training`. They appear in a run's `message` (`get_training_status`), where the same pattern finds them.

### Grayscale images and Cellpose

A Cellpose model takes three channels. In a training a grayscale image is the first one and
the other two are empty, as in Cellpose itself, and since 0.30.95 the app gives an image to a
Cellpose model in the same way: with `infer`, for the metrics of a pool and in an export.
Before, it filled all three channels with the image, another input than the model was
trained on. How much that changes the masks depends on the images: often little, on some
image sets several hundredths of F1. An image with two channels has an empty third one. Color images are as before.

An exported package knows whether its model was trained on grayscale images only
(`trained_on_grayscale`). Then it takes three equal channels for one, because tools fill the
channels of a package that way. Packages exported before 0.30.95 do not; export them again,
or give them the image as the first channel with the other two empty.

### Where Cellpose's starting weights come from

A training reads its starting weights in 32 bits, exactly as they are stored: the published
ones, those of an earlier training and those of a shared model. Before 0.30.94 they were
rounded to 16 bits at each start, so results differ slightly from earlier versions. A run
trained with an earlier version and contributed with this one shows a larger `l2_from_base`,
because that distance then holds the old rounding too. Nothing decides by it.

Before Cellpose looks for `cpsam_v2`, `cpdino` or `cpdino-vitb`, the app puts the file into
its model folder, from Hugging Face, where Cellpose publishes them. Each file is compared
with a sha256 in `cellpose_weights.py` before it gets its name. Hugging Face refuses some
sites (429). There the operator puts the file into the folder by hand, `.cellpose/models`
in the home folder of the app; the app takes it if its size is right.

If a site gets a file nowhere, `get_training_capabilities` lists the model as not trainable
with the code `base_checkpoint_unavailable` and says which address refused, and
`start_training` refuses before it takes a GPU.

### How the weights of a pool travel (`MODEL_FINETUNE_POOL_LINKS`)

A contribution is one file of about 1.2 GB. Hypha can sign a link straight to the object
store behind it, and then its server does not carry the file. Not every site reaches that
store: a firewall can allow the Hypha server and nothing else.

| Value | What happens |
|---|---|
| `auto` (default) | The app tries the store for a few seconds before it moves weights. If the store answers, they go straight there, else through the Hypha server. The log says which way was taken. |
| `direct` | Always straight to the store. If that fails, it is an error. |
| `server` | Always through the Hypha server. |

`auto:<host>` and `direct:<host>` name the only store the links may point to. Set the value
with `application_env_vars={"*": {"MODEL_FINETUNE_POOL_LINKS": "direct"}}`.

- **Before a training whose model is meant for a pool, call `check_pool_links()`.** It tries
  the store from the app and from the replica that trains, in a few seconds, and says which
  way the weights will take and what is in the way.
- Straight to the store or from it a file goes in one piece. Through the Hypha server it
  goes in parts of 20 MiB, both ways, because the server ends a request after 60 to 90
  seconds, with a pause of 3 seconds after each part, so that other calls get their turn. A file
  of 1.2 GB so takes at least 3 minutes more, at any speed of the network.
- It concerns the weights only: contributing, starting a run from a pool, scoring and
  merging. The small index and metadata files always go through the server.
- The replica that moves a file is the one that tries. An answer holds for ten minutes.
- A run that starts from a pool records the way its weights took
  (`pool_provenance.weights_way`).
- A signed link is the access to the file, so none is written down: a run that starts
  from a pool records `pool:<artifact>@<version>`. A link that a caller gives as `init_checkpoint`
  is recorded without its signature.
- The weights of a published model that a run or an `infer` starts from take the same way:
  straight from the store that holds them if it answers, else through the server. Only the
  value `server` changes that; a named host is about the pools.

### On a slow line

A worker ends every call after ten minutes, and the weights are 1.2 GB. An upload by `contribute`
and a merge by `aggregate` go on when their call has ended with a timeout. Call again with the same
arguments: the call waits for the same work and does not start another. A contribution also waits
while another one to the same pool, or a merge of that pool, is at work. Always write the pool in one
way, `<workspace>/<alias>`: the app takes `<alias>` alone for another pool and lets both write at
once. A redeploy of the app does end the work.

### A mailbox for each contributor (`mailboxes`)

An artifact has one open edit, and every contribution rewrites the index of its pool. Two that
arrive at the same moment end each other's edit or lose an entry. Hypha has no lock against it.
So give each contributor an artifact of its own, a mailbox:

1. The contributor calls `contribute` with the mailbox as `pool_artifact_id`. It is a pool of
   one contributor; nobody else writes it.
2. The coordinator calls `aggregate` with the shared pool and `mailboxes=[...]`. The merge
   collects what is new, takes the weights straight from the mailboxes, and writes the pool.
3. A run starts from the shared pool as before (`init_from_pool`).

All contributors can send at the same time, and none needs the right to write the shared pool
or the mailbox of another: reading the pool and writing the own mailbox is enough. The
coordinator's token must be able to read all of them. `aggregate` names the mailboxes without
a contribution yet in `empty_mailboxes`, those with weights that the pool has already in
`same_weights_again`, and refuses if a mailbox cannot be read.

### Who may publish a community checkpoint (`MODEL_FINETUNE_POOL_COORDINATORS`)

> ⚠ **Set this, or `aggregate` refuses every caller.** Unset means *nobody*, not everybody. A worker upgraded past this change with no value configured keeps accepting deposits and stops publishing merges, with a refusal that names this variable. That is deliberate — see below — but it will surprise an operator who has not read this section.

Depositing into a community pool and merging it are different acts. A deposit adds one fine-tune for somebody else to judge; the merge picks which deposits survive, scores them against held-out images **the caller supplies**, and publishes the checkpoint every later contributor builds on. Both used to need only the ability to write the pool artifact — and depositing writes the pool index, so every contributor already had exactly that. Any contributor could therefore publish the next community head and choose the data that justified it.

`aggregate` now refuses a caller the worker cannot establish as a coordinator **of the pool being merged**, before it opens the pool or claims a GPU. The caller's identity comes from Hypha's injected context, so it cannot be supplied by the caller. `contribute` is untouched: depositing needs no entry here.

The value is a comma-separated list of entries:

| entry | meaning |
|---|---|
| `<workspace>/<alias>=<hypha_user_id>` | that user may merge **that pool only**. Repeat the pool to add a second coordinator. |
| `<hypha_user_id>` (no `=`) | that user may merge **every pool this worker serves**. |

> ⚠ **The pool must be written `<workspace>/<alias>`, never a bare alias.** Hypha resolves an artifact id with no `/` against the workspace of the token making the call, so `cell-pool=github|…` names a *different artifact for every caller*: it would admit that coordinator to a same-named pool in every workspace they hold a write token for, which is exactly the cross-pool hole this setting exists to close. An unqualified pool id fails the deployment, and a *call* that names a pool without its workspace is refused as `pool_artifact_id_not_qualified` — which is not a statement about the caller's permissions, so a coordinator who sees it should add the workspace rather than ask for access.

```python
await worker.deploy_app(
    artifact_id="bioimage-io/model-finetune",
    version="<version>",
    application_id="model-finetune",
    hypha_token=HYPHA_TOKEN,
    application_env_vars={
        "*": {
            "MODEL_FINETUNE_POOL_COORDINATORS": (
                "my-workspace/cell-pool=github|49943582,"
                "my-workspace/cell-pool=github|11112222,"
                "my-workspace/tissue-pool=github|70001234"
            )
        }
    },
)
```

**Scope entries per pool unless you mean otherwise.** A bare id is a real configuration for a single-tenant worker whose operator runs every campaign on it. But on a worker serving two campaigns it lets the person trusted to publish campaign A publish campaign B as well — and that person is very likely a *contributor* to B, which is the relationship this setting exists to break. A cross-pool call is refused exactly like any other non-coordinator; the refusal does not say that the caller coordinates something else.

The value is parsed when the replica imports the app, so a malformed entry — a `*` wildcard in either position, a half-written `pool=` / `=user`, or a pool id with no workspace — fails the deployment rather than surfacing at the first merge, hours later.

**Why unset means nobody.** The permissive reading — "unconfigured means unrestricted" — leaves precisely the hole above on every deployment that has not yet been told about the setting, and leaves it silently. A refusal is visible, names the variable, and is undone by one environment variable. A workspace administrator is *not* implicitly a coordinator either: a minted workspace token carries the whole workspace's reach, and the contributors this excludes may well be inside it. An administrator who should merge is listed like anyone else.

**What this does not close.** It governs the path through `aggregate` and nothing else. A contributor's pool token still carries Hypha write permission on the pool artifact — that is what makes depositing possible — so a determined contributor can still write `pool_index.json` and the community prefix directly. Closing that needs a permission boundary in Hypha, which token scope narrowing cannot currently express. What this removes is the supported path.

### How a merge combines contributions (`rule`)

`aggregate(rule=...)` knows two ways:

- **`gated`, the default.** The contributions join a group that grows from merge to merge.
  Each joins only if the average does not lose on the images of split A.
- **`round_average`.** One round of training together: every laboratory starts from the
  same shared model, trains on its own images and contributes, and the next shared model is
  the plain average of exactly these contributions, each with the same weight. There is no
  gate, so a bad contribution counts as much as a good one; splits A and B only measure the
  result. A contribution that was trained from another model, for example one that came too
  late, is left out, stays undecided and is named in `not_this_round` with the model it was
  trained from. If none of the current round has arrived, the merge is refused. Pass
  `min_members` to wait for a certain number. A run that resumes an earlier one counts as
  trained from the model the first of them started from. Every contribution counts once,
  so a laboratory that contributes twice in a round has twice the weight: contribute once.
  A round is averaged as a whole; with more contributions than `max_batch` the merge is
  refused.

The reply, the merge record and the manifest of the shared model name the rule and, for a
round, the model its members were trained from (`trained_from`).

### A replica whose `runtime_env` did not install now names the missing modules in its logs

Each GPU runtime declares a `@bioengine.smoke_test` that imports its own ML stack
once — `torch` + `cellpose` for the Cellpose runtime, `torch` + `micro_sam` +
`segment_anything` + `onnxruntime` + `pooch` for micro-sam. If any of them is
missing the replica is marked **unhealthy** and the reason is in the deployment's
own logs (`get_app_status` → `deployments.<name>.logs`).

The import runs in the background *after* the replica has started serving, so it
does **not** gate traffic: a replica whose env is broken still starts, still reports
`HEALTHY` on its first poll, and still receives calls. What it changes
is visibility, not routing — see the second bullet below for how long a broken
replica keeps receiving calls.

That used to be invisible. Nothing on the health path imports the ML stack: the
framework's `check_health` runs the one-shot `async_init` and retains a CUDA context
through `libcuda.so.1`, which the NVIDIA container runtime injects regardless of what
pip did, and the runtimes declared no health check of their own. So a replica with no
`cellpose` installed reported `HEALTHY` under a `RUNNING` deployment while every call
raised `ModuleNotFoundError`. Measured on the Berzelius worker, 31 Oct 2026.

Two things worth knowing when you see it:

- **pip's own output is not in the app's logs.** A failed or skipped install lands in
  `runtime_env_setup-*.log` on the node, so read that for the cause — the smoke test
  tells you *which* modules are missing, not why.
- **The smoke test does NOT stop broken traffic — it only makes the cause visible.**
  Do not read a failing smoke test as a deployment that has taken itself out of
  rotation; it has not, and it will not.
  - *Per replica, ≈90 s.* The smoke test runs in the background and its failure is
    read on a *later* health poll: `check_health` creates the task and tests
    `.done()` in the same call, so the first poll cannot fail, and Ray Serve
    condemns a replica only after **3 consecutive** failed checks
    (`REPLICA_HEALTH_CHECK_UNHEALTHY_THRESHOLD = 3`). At these deployments'
    `health_check_period_s=30.0` that is poll 1 healthy and polls 2-4 failing — so
    ≈90 s, roughly 3 periods, during which the replica reads `HEALTHY`, the
    deployment reads `RUNNING`, and calls route to it and fail.
  - *Per deployment, indefinitely.* Serve then **replaces** the condemned replica
    and the cycle repeats, because its circuit breaker never trips for a version
    whose replicas start successfully and fail only afterwards. Measured end to end
    on a real `serve.run` over 100 health-check periods — that
    probe ran at `health_check_period_s=1.0`, so ≈100 s in all, **not** 100 × the
    30 s above: **105 calls, 0 failed, 84 of them answered by a replica that
    already knew its own smoke test had failed, across 22 distinct replica pids.**
    Read that as a measurement of *routing*, not of what your callers will see:
    a probe deployment's handler imported nothing, so its calls succeeded. In this app they do
    not — the micro-sam and Cellpose call paths import their own ML stack, so a
    replica in this state raises `ModuleNotFoundError`, which is the very symptom
    this section describes. What carries over is that calls keep arriving at a
    replica whose smoke test has already failed.
  - *So what you get from this fix:* the missing modules are **named in
    `deployments.<name>.logs` on every cycle** instead of the replica reporting
    `HEALTHY` in silence. Debugging a fresh deploy, expect a replica that looks
    healthy for the first minute and a half and a deployment that keeps looking
    `RUNNING` — check the logs, not the status. Changing the behaviour is a
    framework question and is tracked separately, not here.

`ping()` stays shallow on purpose: the entry calls it with a 2 s timeout before every
GPU call, which an import of torch does not fit, and importing a heavy stack on every
poll is its own defect.

### Prebuilt worker image (skip the deploy-time install)

To avoid the slow first-deploy pip build entirely, launch the worker from a
prebuilt image that bakes the app's dependencies — the same pattern as
`model-runner`. Ray's `runtime_env` venv inherits the image's site-packages, so
every pin is already satisfied and the app starts fast.

Published as one general GHCR package, `ghcr.io/aicell-lab/model-finetune`, with
a per-backend tag suffix: `<app-version>-<backend>`, e.g. `0.21.0-cellpose` or
`0.21.0-microsam`. There are **two Dockerfiles**, one per backend, because they
need different numpy/protobuf majors in the base image and one image can bake
only one of each:

- `docker/model-finetune-cellpose.Dockerfile` — `MODEL_FINETUNE_BACKENDS=cellpose`, whole image at `numpy==1.26.4` / `protobuf<5`.
- `docker/model-finetune-microsam.Dockerfile` — `MODEL_FINETUNE_BACKENDS=microsam`, whole image at `numpy>=2` / `protobuf<6` (micro-sam's `python-elf` AIS decoder hard-requires numpy 2).

Build on demand (not in CI):

```bash
scripts/build_model_finetune.sh                     # cellpose → :<ver>-cellpose
BACKEND=microsam scripts/build_model_finetune.sh    # micro-sam → :<ver>-microsam
scripts/build_model_finetune.sh --push              # build + publish (refuses to overwrite a published tag)
```

The tag is the model-finetune app version from `manifest.yaml`; the BioEngine
version each tag is built against is read from `pyproject.toml` and baked in as
`io.bioengine.version`. The micro-sam image runs the bioengine worker itself at
numpy 2.x (vs the standard worker's 1.26.4 pin); that the worker + Ray 2.55 run
correctly at numpy 2.x is the one thing to confirm on a worker-from-image smoke
test before relying on a `-microsam` tag (see that Dockerfile's header).
