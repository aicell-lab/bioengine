# Cell Tracker

Cell tracking over time for smart microscopy, layered on top of any BioEngine
segmentation service.

Published as `bioimage-io/cell-tracker` from version 1.1.0. Versions up to
0.1.1 were published as `bioimage-io/trackmate-tracker`; that artifact stays
in place, so deployments pinned to it keep working.

This app provides **TrackMate-compatible tracking: TrackMate's LAP and Kalman
trackers re-implemented in Python, with the LAP tracker provided by
[laptrack](https://github.com/yfukai/laptrack)**. It does not run TrackMate
(Fiji/Java). Its outputs use TrackMate's feature names, and its XML export
opens in TrackMate.

The app does no segmentation of its own. Each frame's instance label mask
comes from one of four places:

| provider | what it is |
|---|---|
| `model-runner` | any bioimage.io instance-segmentation model, by id, run by the model-runner app |
| `model-finetune` | a built-in, fine-tuned (`session_id`) or exported (`model_id`) model served by the model-finetune app |
| `service` | any other Hypha service method that takes an image and returns a label mask |
| precomputed masks | the caller passes `mask=` (streaming) or `masks=` (batch) |

## Trackers

| `tracker` | TrackMate equivalent | links | gap closing | divisions (split) | merges |
|---|---|---|---|---|---|
| `lap` (default) | LAP tracker | yes | yes | yes (`allow_splitting`) | optional (`allow_merging`) |
| `simple_lap` | Simple LAP tracker | yes | yes | no | no |
| `kalman` | Kalman tracker | yes, with a constant-velocity prediction | yes | no | no |

Distances (`max_link_distance`, `gap_closing_max_distance`,
`splitting_max_distance`, ...) are in **pixels**. `max_frame_gap` is
TrackMate's "Max frame gap": the largest frame difference a link may span, so
2 bridges one missing frame and 1 disables gap closing. Frame numbers the
caller skips count as missing frames. `pixel_size` and `frame_interval` only scale the exported features.

## Streaming: one frame at a time

```python
from hypha_rpc import connect_to_server

server = await connect_to_server({"server_url": "https://hypha.aicell.io", "token": token})
tracker = await server.get_service("bioimage-io/cell-tracker")

s = await tracker.start_session(
    tracker="lap",
    max_link_distance=20,
    max_frame_gap=2,
    segmentation={"type": "model-runner", "model_id": "<bioimage.io model id>"},
)
for t, image in enumerate(microscope.frames()):         # one 2D (Y, X) array per frame
    # Pass frame=: a retried call with the same frame number returns the
    # stored answer (replayed: true) instead of adding the frame twice.
    r = await tracker.add_frame(session_id=s["session_id"], image=image, frame=t)
    # r["label_to_track"]: {"<label in this frame's mask>": track_id}
    # r["mask_labels"]: the mask those labels refer to (an array, or a URL when large)
    # r["timing_ms"]: {"segment", "spots", "link", "total"}

final = await tracker.get_tracks(session_id=s["session_id"], include=["tracks", "segments"])
await tracker.end_session(session_id=s["session_id"], export="trackmate_xml")
```

With precomputed masks, pass `mask=` instead of `image=` and leave
`segmentation` unset. `image=` together with `mask=` adds `MEAN_INTENSITY`.

### Which track ids are final

- **`kalman`**: the ids `add_frame` returns are final (`final: true`).
- **`lap` and `simple_lap`**: the ids `add_frame` returns are **live** ids from
  linking the new frame to tracks whose last spot is at most `max_frame_gap`
  frames earlier. `get_tracks` and `end_session` then solve the whole sequence
  globally, as TrackMate does. That solve can close a gap the live linker did
  not, or attach a daughter cell to its mother, so it can replace a live id.
  It can also break a live link, which splits one live track into two final
  tracks. The final id of a track is the live id of its earliest spot, unless
  an earlier track already holds that id; the later track then gets a new id
  that no live track ever had. Every live id whose spots did not all keep it
  is listed in `id_changes` as `{live_id: [final ids]}`. Final ids are unique
  per track. A controller that needs
  ids that never change should use `tracker="kalman"`. Otherwise it should
  treat ids as provisional until `get_tracks`.

## Batch: a whole 2D+t stack

```python
job = await tracker.submit_stack(
    images=stack,                       # (T, Y, X) array, list of 2D arrays, or a URL to a .npy/.tif stack
    segmentation={"type": "model-finetune", "model_type": "cpsam"},
    tracker="lap", max_link_distance=20, export="trackmate_xml",
)
while (st := await tracker.get_job(job))["state"] in ("queued", "running"):
    await asyncio.sleep(2)
result = st["result"]       # summary, tables, label_to_track per frame, and the export
```

With precomputed masks, pass `masks=` instead. The call returns a job id at
once because a provider is called once per frame and a long stack can take
minutes.

## Outputs

- `label_to_track`: per frame, `{mask label: track id}`.
- `tracks`: one row per track, using TrackMate's track features (`TRACK_ID`,
  `NUMBER_SPOTS`, `NUMBER_GAPS`, `NUMBER_SPLITS`, `TRACK_DURATION`,
  `TRACK_DISPLACEMENT`, `TRACK_MEAN_SPEED`, `CONFINEMENT_RATIO`, ...). A
  dividing cell and its daughters are one track, as in TrackMate.
- `segments`: one row per branch between divisions, with `PARENT_SEGMENT_ID`.
  This is the unit the Cell Tracking Challenge format calls a track.
- `spots` and `edges`: TrackMate's spot and edge features, plus the mask
  label of each spot.
- `export`: `trackmate_xml` (opens in TrackMate), `csv` (four tables) or
  `ctc` (`res_track.txt`).

A table larger than one RPC message comes back as `{"url": ...}` (JSON, valid
for 1 h) instead of inline.

## Segmentation provider options

```python
{"type": "model-runner", "model_id": "...", "kwargs": {...}, "output_key": None}
{"type": "model-finetune", "model_type": "cpsam", "session_id": None, "model_id": None}
{"type": "service", "service_id": "workspace/service", "method": "segment", "kwargs": {...}}
```

Common keys are `service_id` (defaults to `bioimage-io/model-runner` or
`bioimage-io/model-finetune`), `output_key` (which output holds the label
mask, when a model returns several), `threshold` (turns a probability or
binary map into labels by connected components), and `timeout_s` (default
300 s per frame). A model-runner model must return **instance labels**, or
you must set `threshold`. A semantic or probability output without a
threshold is refused, not guessed at.

## Deployment notes

- Sessions live in the memory of one replica, so the app runs exactly one
  replica. Idle sessions are dropped after 6 h, and at most 64 are open at once.
- The app connects to Hypha with the deploy-time `hypha_token`. That is
  needed for `get_upload_url`, uploaded file paths and URL results. Without
  it, everything inline still works.
- CPU only. Tracking a 100-cell frame costs about a millisecond. The
  segmentation provider dominates the per-frame time.

## Validation

The validation scripts are kept outside this bundle. They were run on Cell
Tracking Challenge Fluo-N2DL-HeLa, sequence 01 (92 frames, 8602 cells, the
sequence's silver-truth masks as precomputed masks, `max_link_distance=25`,
`max_frame_gap=2`). These are the results:

| | edges identical to TrackMate 8.1.6 | CTC TRA | TRA of TrackMate 8.1.6 on the same masks |
|---|---|---|---|
| `lap` | 8507 of 8517 (99.88%) | 0.9944 | 0.9944 |
| `kalman` | 8417 of 8429 (99.86%) | 0.9924 | 0.9923 |
| `lap`, frames fed in shuffled order (control) | — | 0.8159 | — |

TrackMate 8.1.6's own XML reader opens this app's XML export of that
sequence (8602 spots, 8514 edges, 84 tracks). Each Track element is one
connected component of the edge graph, and track ids are unique per
component; both are checked independently of the export, by counting
components.

## Credits and licences

- **TrackMate**: Tinevez et al., *Methods* 2017; Ershov et al., *Nature
  Methods* 2022. GPL-3.0. This app re-implements TrackMate's trackers from the
  published algorithms and contains no TrackMate code. TrackMate was used
  only as the reference for validation.
- **laptrack**: Fukai & Kawaguchi, *Bioinformatics* 2023. BSD-3-Clause.
  It provides the LAP tracker (linking, gap closing, splitting, merging) and is
  installed as a dependency.
- The LAP tracking framework is from Jaqaman et al., *Nature Methods* 2008.
- This app: MIT.
