"""Tests of the tracking core on synthetic movies with a known answer.

Each case is built so that a broken linker gives a different, countable
result: crossing cells swap ids, a missing frame breaks a track in two, a
division without splitting leaves a daughter orphaned.
"""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from export import ctc_segments, tables, to_csv, to_ctc, to_trackmate_xml  # noqa: E402
from providers import fit_to_axes, normalize_provider, to_label_mask  # noqa: E402
from tracking import TrackerParams, TrackingSession, solve_lap  # noqa: E402


def disc_mask(shape, centers, r=4, labels=None):
    m = np.zeros(shape, np.int32)
    yy, xx = np.indices(shape)
    for k, (y, x) in enumerate(centers):
        lab = labels[k] if labels is not None else k + 1
        m[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = lab
    return m


def run(masks, **kw):
    s = TrackingSession(TrackerParams(**kw))
    live = [s.add_frame(m) for m in masks]
    return s, live


def tracks_by_first_label(s):
    """{first-frame label: final track id} and the label->track map per frame."""
    return [s.label_to_track(i) for i in range(len(s.frames))]


# ---------------------------------------------------------------- solve_lap


def test_solve_lap_prefers_global_optimum_over_greedy():
    # Greedy would take (0,0) at cost 1 and force (1,1) at cost 100;
    # the optimum is (0,1)+(1,0) at 4+4.
    cost = np.array([[1.0, 4.0], [4.0, 100.0]])
    assert sorted(solve_lap(cost, cutoff=200.0)) == [(0, 1), (1, 0)]


def test_solve_lap_respects_cutoff_and_empty():
    assert solve_lap(np.array([[50.0]]), cutoff=10.0) == []
    assert solve_lap(np.zeros((0, 3)), cutoff=10.0) == []


# ---------------------------------------------------------------- trackers


@pytest.mark.parametrize("tracker", ["lap", "simple_lap", "kalman"])
def test_parallel_movers_keep_their_ids(tracker):
    shape = (64, 96)
    masks = [
        disc_mask(shape, [(16, 10 + 3 * t), (48, 80 - 3 * t)], labels=[7, 3])
        for t in range(12)
    ]
    s, live = run(masks, tracker=tracker, max_link_distance=6)
    maps = tracks_by_first_label(s)
    assert len({m[7] for m in maps}) == 1 and len({m[3] for m in maps}) == 1
    assert maps[0][7] != maps[0][3]
    # live ids already agree with the final ones for this unambiguous movie
    assert all(l["label_to_track"][7] == maps[i][7] for i, l in enumerate(live))


def _crossing_movie():
    # Two cells pass each other head-on on lines 3 px apart at 6 px/frame.
    # Across the crossing each cell is 3 px from the OTHER cell's next
    # position and 6 px from its own, so a linker without a motion model
    # swaps them; a constant-velocity prediction does not.
    shape = (60, 90)
    return [
        disc_mask(shape, [(30, 13 + 6 * t), (33, 67 - 6 * t)], r=1, labels=[1, 2])
        for t in range(10)
    ]


def _keeps_lines(s):
    maps = tracks_by_first_label(s)
    return len({m[1] for m in maps}) == 1 and len({m[2] for m in maps}) == 1


def test_kalman_follows_crossing_cells():
    s, _ = run(_crossing_movie(), tracker="kalman", max_link_distance=8)
    assert _keeps_lines(s)


def test_crossing_control_swaps_without_motion_model():
    # The control that makes the Kalman case above mean something.
    s, _ = run(_crossing_movie(), tracker="simple_lap", max_link_distance=8)
    assert not _keeps_lines(s)


@pytest.mark.parametrize("tracker", ["lap", "simple_lap", "kalman"])
def test_gap_is_closed_within_max_frame_gap(tracker):
    # max_frame_gap is TrackMate's: the largest frame DIFFERENCE a link may
    # span. 3 bridges the two missing frames 4 and 5 (3 -> 6).
    shape = (40, 120)
    masks = []
    for t in range(10):
        centers = [(20, 10 + 5 * t)]
        masks.append(
            disc_mask(shape, centers) if t not in (4, 5) else np.zeros(shape, np.int32)
        )
    s, _ = run(
        masks,
        tracker=tracker,
        max_link_distance=8,
        max_frame_gap=3,
        gap_closing_max_distance=20,
    )
    ids = {s.label_to_track(i)[1] for i in range(10) if i not in (4, 5)}
    assert len(ids) == 1, ids
    _assert_one_id_per_track(s)


@pytest.mark.parametrize("tracker", ["lap", "simple_lap", "kalman"])
def test_gap_one_frame_too_long_is_not_closed(tracker):
    # The same movie with max_frame_gap=2 must NOT bridge 3 -> 6.
    shape = (40, 120)
    masks = [
        (
            disc_mask(shape, [(20, 10 + 5 * t)])
            if t not in (4, 5)
            else np.zeros(shape, np.int32)
        )
        for t in range(10)
    ]
    s, _ = run(
        masks,
        tracker=tracker,
        max_link_distance=8,
        max_frame_gap=2,
        gap_closing_max_distance=20,
    )
    ids = {s.label_to_track(i)[1] for i in range(10) if i not in (4, 5)}
    assert len(ids) == 2, ids


@pytest.mark.parametrize("tracker", ["lap", "kalman"])
def test_skipped_frame_numbers_count_as_gaps(tracker):
    # Frame numbers 0, 1, 3, 4: the jump 1 -> 3 is a gap of 2 frames.
    shape = (40, 120)
    nums = [0, 1, 3, 4]
    masks = [disc_mask(shape, [(20, 10 + 5 * t)]) for t in nums]
    for gap, n_ids in ((2, 1), (1, 2)):
        s = TrackingSession(
            TrackerParams(
                tracker=tracker,
                max_link_distance=8,
                max_frame_gap=gap,
                gap_closing_max_distance=20,
            )
        )
        for t, m in zip(nums, masks):
            s.add_frame(m, frame=t)
        assert len({s.label_to_track(i)[1] for i in range(4)}) == n_ids, (gap, tracker)


def test_kalman_seed_velocity_is_per_frame_across_skipped_frame_numbers():
    # A cell moving 8 px per frame, frame number 1 skipped. The track is
    # seeded across the 2-frame jump 0 -> 2; a seed velocity that is not
    # divided by the frame difference predicts 16 px per frame and misses
    # the cell at frame 3 by 8 px, beyond max_link_distance.
    shape = (40, 120)
    nums = [0, 2, 3, 4, 5]
    s = TrackingSession(
        TrackerParams(
            tracker="kalman",
            max_link_distance=5,
            max_frame_gap=2,
            kalman_initial_search_radius=20,
        )
    )
    for t in nums:
        s.add_frame(disc_mask(shape, [(20, 10 + 8 * t)]), frame=t)
    assert len({s.label_to_track(i)[1] for i in range(len(nums))}) == 1


def test_gap_longer_than_max_frame_gap_is_not_closed():
    shape = (40, 120)
    masks = [
        (
            disc_mask(shape, [(20, 10 + 5 * t)])
            if t not in (3, 4, 5)
            else np.zeros(shape, np.int32)
        )
        for t in range(10)
    ]
    s, _ = run(
        masks,
        tracker="lap",
        max_link_distance=8,
        max_frame_gap=2,
        gap_closing_max_distance=30,
    )
    ids = {s.label_to_track(i)[1] for i in range(10) if i not in (3, 4, 5)}
    assert len(ids) == 2


def _division_movie():
    shape = (60, 60)
    masks = []
    for t in range(10):
        if t < 5:
            masks.append(disc_mask(shape, [(30, 30)], labels=[1]))
        else:
            d = 4 + 2 * (t - 5)
            masks.append(
                disc_mask(shape, [(30, 30 - d), (30, 30 + d)], r=3, labels=[2, 3])
            )
    return masks


def test_lap_detects_division_and_ctc_parent():
    s, live = run(_division_movie(), tracker="lap", max_link_distance=8)
    fin = s.finalize()
    tabs = tables(s)
    assert sum(t["NUMBER_SPLITS"] for t in tabs["tracks"]) == 1
    # mother and both daughters form ONE TrackMate track
    assert (
        len({s.label_to_track(i)[l] for i in range(10) for l in s.label_to_track(i)})
        == 1
    )
    text, _ = to_ctc(s)
    rows = [tuple(map(int, l.split())) for l in text.strip().splitlines()]
    assert len(rows) == 3
    mother = [r for r in rows if r[3] == 0]
    daughters = [r for r in rows if r[3] != 0]
    assert len(mother) == 1 and len(daughters) == 2
    assert all(d[3] == mother[0][0] and d[1] == mother[0][2] + 1 for d in daughters)
    # the live linker could only continue one daughter; the final solve
    # attached the other, so its live id was replaced
    assert fin["id_changes"]


def test_simple_lap_does_not_split():
    s, _ = run(_division_movie(), tracker="simple_lap", max_link_distance=8)
    assert sum(t["NUMBER_SPLITS"] for t in tables(s)["tracks"]) == 0


def test_shuffled_frames_score_worse_than_true_order():
    # Non-vacuous control for the linker itself: shuffling frame order must
    # break tracks of steadily moving cells.
    rng = np.random.default_rng(0)
    shape = (100, 100)
    starts = rng.uniform(15, 85, size=(6, 2))
    masks = [
        disc_mask(shape, [tuple(p + [0, 1.5 * t]) for p in starts], r=3)
        for t in range(10)
    ]
    s, _ = run(masks, tracker="lap", max_link_distance=4)
    order = rng.permutation(10)
    s2, _ = run([masks[i] for i in order], tracker="lap", max_link_distance=4)
    n_true = len(tables(s)["edges"])
    n_shuf = len(tables(s2)["edges"])
    assert n_true == 6 * 9
    assert n_shuf < n_true


# ---------------------------------------------------------------- exports


def test_tables_features_and_units():
    masks = [disc_mask((40, 80), [(20, 10 + 4 * t)]) for t in range(5)]
    s, _ = run(masks, tracker="lap", max_link_distance=6)
    tabs = tables(s, pixel_size=0.5, frame_interval=2.0)
    (track,) = tabs["tracks"]
    assert track["NUMBER_SPOTS"] == 5
    assert track["TRACK_DURATION"] == pytest.approx(8.0)
    assert track["TRACK_DISPLACEMENT"] == pytest.approx(16 * 0.5, rel=1e-6)
    assert track["TRACK_MEAN_SPEED"] == pytest.approx(4 * 0.5 / 2.0, rel=1e-6)
    assert track["CONFINEMENT_RATIO"] == pytest.approx(1.0)
    csvs = to_csv(tabs)
    assert csvs["spots"].splitlines()[0].startswith("ID,name,LABEL_ID,FRAME")
    assert len(csvs["edges"].splitlines()) == 1 + 4


def test_trackmate_xml_is_wellformed_and_complete():
    s, _ = run(_division_movie(), tracker="lap", max_link_distance=8)
    tabs = tables(s)
    xml = to_trackmate_xml(tabs, width=60, height=60, n_frames=10)
    root = ET.fromstring(xml)
    model = root.find("Model")
    assert int(model.find("AllSpots").get("nspots")) == len(tabs["spots"])
    assert len(model.findall("AllSpots/SpotsInFrame/Spot")) == len(tabs["spots"])
    assert len(model.findall("AllTracks/Track/Edge")) == len(tabs["edges"])
    assert len(model.findall("FilteredTracks/TrackID")) == 1


def test_ctc_breaks_label_at_gap():
    frame_of = np.array([0, 1, 3, 4])
    lab, rows = ctc_segments(frame_of, [(0, 1), (1, 2), (2, 3)])
    assert rows == [(1, 0, 1, 0), (2, 3, 4, 1)]
    assert list(lab) == [1, 1, 2, 2]


def test_ctc_masks_relabelled():
    masks = [disc_mask((40, 80), [(20, 10 + 4 * t)], labels=[5]) for t in range(3)]
    s, _ = run(masks, tracker="lap", max_link_distance=6)
    _, rel = to_ctc(s, masks)
    assert [int(r.max()) for r in rel] == [1, 1, 1]


# ---------------------------------------------------------------- inputs


def test_empty_frames_and_out_of_order_frames():
    shape = (30, 30)
    s = TrackingSession(TrackerParams(tracker="lap"))
    r = s.add_frame(np.zeros(shape, np.int32), frame=0)
    assert r["n_spots"] == 0 and r["label_to_track"] == {}
    s.add_frame(disc_mask(shape, [(15, 15)]), frame=1)
    with pytest.raises(ValueError):
        s.add_frame(disc_mask(shape, [(15, 15)]), frame=1)
    assert s.finalize()["edges"] == []


def test_mask_validation():
    with pytest.raises(ValueError):
        TrackingSession(TrackerParams()).add_frame(np.random.rand(10, 10))
    with pytest.raises(ValueError):
        TrackingSession(TrackerParams()).add_frame(np.zeros((2, 10, 10), np.int32))
    with pytest.raises(ValueError):
        TrackerParams(tracker="nearest")


def test_provider_spec_and_output_conversion():
    assert normalize_provider(None) is None
    spec = normalize_provider({"type": "model-runner", "model_id": "x"})
    assert spec["service_id"] == "bioimage-io/model-runner"
    with pytest.raises(ValueError):
        normalize_provider({"type": "model-runner"})
    with pytest.raises(ValueError):
        normalize_provider({"type": "cellpose"})
    assert to_label_mask(np.ones((1, 1, 4, 4), np.uint16)).shape == (4, 4)
    prob = np.zeros((10, 10), np.float32)
    prob[1:3, 1:3] = 0.9
    prob[6:9, 6:9] = 0.8
    assert to_label_mask(prob, threshold=0.5).max() == 2
    with pytest.raises(ValueError):
        to_label_mask(prob)


def test_fit_to_axes_grid_channels_and_fixed():
    img = np.arange(700 * 1100, dtype=np.float32).reshape(700, 1100)
    axes = [
        {"type": "batch"},
        {"type": "channel", "channel_names": ["a", "b", "c"]},
        {"id": "y", "type": "space", "size": {"min": 64, "step": 8}},
        {"id": "x", "type": "space", "size": {"min": 64, "step": 8}},
    ]
    x = fit_to_axes(img, axes)
    assert x.shape == (1, 3, 704, 1104)
    assert np.array_equal(x[0, 2, :700, :1100], img)
    # Cellpose: the first channel only
    x = fit_to_axes(img, axes, first_channel_only=True)
    assert np.array_equal(x[0, 0, :700, :1100], img) and not x[0, 1:].any()
    rgb = np.stack([img] * 3)
    assert fit_to_axes(rgb, axes, first_channel_only=True)[0, 1:].any()
    # a fixed size larger than the image pads; smaller is refused
    fixed = [
        {"type": "batch"},
        {"type": "channel", "channel_names": ["c"]},
        {"id": "y", "size": 1024},
        {"id": "x", "size": 1024},
    ]
    assert fit_to_axes(np.zeros((700, 900)), fixed).shape == (1, 1, 1024, 1024)
    with pytest.raises(ValueError):
        fit_to_axes(np.zeros((700, 1100)), fixed)
    # no channel axis
    assert fit_to_axes(
        np.zeros((70, 70)),
        [
            {"type": "batch"},
            {"id": "y", "size": {"min": 16, "step": 16}},
            {"id": "x", "size": {"min": 16, "step": 16}},
        ],
    ).shape == (1, 80, 80)


@pytest.mark.parametrize("tags,filled", [(["Cellpose"], 1), (["micro-sam"], 3)])
def test_model_runner_gets_a_frame_as_the_models_family_wants_it(tags, filled):
    import asyncio
    from providers import SegmentationClient

    axes = [
        {"type": "batch"},
        {"type": "channel", "channel_names": ["a", "b", "c"]},
        {"id": "y", "size": {"min": 8, "step": 8}},
        {"id": "x", "size": {"min": 8, "step": 8}},
    ]
    sent = []

    class Runner:
        async def get_model_rdf(self, model_id):
            return {"tags": tags, "inputs": [{"id": "in", "axes": axes}]}

        async def infer(self, model_id, inputs, **kw):
            sent.append(inputs)
            return "r"

        async def get_infer_status(self, rid):
            labels = np.ones((1, 1, 16, 16), np.int32)
            return {"state": "completed", "result": {"labels": labels}}

    class Server:
        async def get_service(self, sid):
            return Runner()

    spec = normalize_provider({"type": "model-runner", "model_id": "m"})
    client = SegmentationClient(Server(), None)
    for _ in range(2):  # the second frame uses the kept description
        asyncio.run(client.segment(spec, np.ones((16, 16), np.float32)))
    assert [int(x[0].any(axis=(1, 2)).sum()) for x in sent] == [filled, filled]


# ---------------------------------------------------------------- final ids


def _components(fin, n):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in fin["edges"]:
        parent[find(a)] = find(b)
    return [find(i) for i in range(n)]


def _assert_one_id_per_track(s):
    fin = s.finalize()
    n = len(fin["track"])
    comp = _components(fin, n)
    by_comp, by_id = {}, {}
    for i in range(n):
        by_comp.setdefault(comp[i], set()).add(int(fin["track"][i]))
        by_id.setdefault(int(fin["track"][i]), set()).add(comp[i])
    assert all(len(v) == 1 for v in by_comp.values()), "a track carries several ids"
    shared = {k: v for k, v in by_id.items() if len(v) > 1}
    assert not shared, f"ids shared by separate tracks: {shared}"
    # every spot whose final id differs from its live id is reported
    live = np.concatenate(s.live_ids)
    for i in range(n):
        if fin["track"][i] != live[i]:
            assert int(fin["track"][i]) in fin["id_changes"][int(live[i])]


@pytest.mark.parametrize("tracker", ["lap", "simple_lap", "kalman"])
def test_final_ids_unique_per_track_random_walks(tracker):
    # Random walks with births and deaths. The global solve regularly breaks
    # live links here, which used to give both halves the same final id.
    rng = np.random.default_rng(1)
    shape = (120, 120)
    broke = 0
    for run_i in range(40):
        n0 = int(rng.integers(5, 25))
        pos = rng.uniform(10, 110, size=(n0, 2))
        masks = []
        for t in range(12):
            alive = rng.random(len(pos)) > 0.05
            pos = pos[alive] + rng.normal(0, 3, size=(alive.sum(), 2))
            if rng.random() < 0.4:
                pos = np.vstack([pos, rng.uniform(10, 110, size=(1, 2))])
            pos = np.clip(pos, 5, 115)
            masks.append(disc_mask(shape, [tuple(p) for p in pos], r=2))
        s, _ = run(masks, tracker=tracker, max_link_distance=10)
        _assert_one_id_per_track(s)
        broke += any(len(v) > 1 for v in s.finalize()["id_changes"].values())
    if tracker != "kalman":
        # the case the fix is for must actually occur in this fuzz
        assert broke > 0


def test_final_ids_stable_across_repeated_get_tracks():
    rng = np.random.default_rng(3)
    shape = (120, 120)
    pos = rng.uniform(10, 110, size=(20, 2))
    s = TrackingSession(TrackerParams(tracker="lap", max_link_distance=10))
    for t in range(12):
        pos = pos + rng.normal(0, 3, size=pos.shape)
        s.add_frame(disc_mask(shape, [tuple(p) for p in np.clip(pos, 5, 115)], r=2))
    a = s.finalize()["track"].copy()
    s.final = None
    b = s.finalize()["track"].copy()
    assert np.array_equal(a, b)
