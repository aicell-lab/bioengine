"""Unit tests for the remote-NGFF import path in ``broker.py`` (0.10.0).

``broker.py`` imports ``bioengine`` and ``hypha_rpc``, which only exist inside
a Ray runtime, so it has never had unit tests. The §7 preflight is the piece
of this feature most likely to be quietly wrong -- it is the difference
between "this source is rejected at import with a reason" and "every image
open fails" -- so the two runtime imports are stubbed here and the real
methods are exercised against an in-memory Zarr store.

The stubs replace decorators with identity functions and nothing else. No
Ray, no Hypha, no network.
"""

from __future__ import annotations

import json
import logging
import sys
import types

import pytest
from pydantic.fields import FieldInfo

import broker_core as bc


def _resolving_method(**_kw):
    """Stand-in for ``bioengine.method``.

    The one thing it has to reproduce is default resolution: the parameters
    are declared as pydantic ``Field(...)``, and calling the raw function
    without them would pass a ``FieldInfo`` object straight into the body.
    The real runtime validates against the model first, so a test that did
    not do this would be testing a case production never sees.

    IT ALSO HAS TO STAY TRANSPARENT TO ``inspect.signature``, which is not
    decoration hygiene here but the thing one family of tests rests on
    entirely. The screening capability is an ALLOW-LIST -- only the methods
    that declare a ``screening_token`` accept one -- and the arms that enforce
    it do so by reading the parameter list off the method. This wrapper's own
    parameters are ``(self, *args, **kwargs)``, so before ``functools.wraps``
    was applied here EVERY such assertion was vacuous: measured in the worker
    image, all eleven methods those arms name reported
    ``['self', 'args', 'kwargs']``, which means
    ``"screening_token" not in params`` held for ``get_image_url`` and
    ``get_save_urls`` too -- the two that most certainly do take one. The arm
    would have gone on passing while somebody added a token to a listing
    method, which is the single failure it exists to catch.

    ``functools.wraps`` sets ``__wrapped__``, which ``inspect.signature``
    follows by default. It changes nothing about how a call behaves; it only
    stops the wrapper hiding what it wraps.
    """
    import functools
    import inspect

    def decorate(fn):
        params = inspect.signature(fn).parameters
        defaults = {
            name: p.default.default
            for name, p in params.items()
            if isinstance(p.default, FieldInfo)
        }

        @functools.wraps(fn)
        async def call(self, *args, **kwargs):
            bound = inspect.signature(fn).bind_partial(self, *args, **kwargs)
            for name, value in defaults.items():
                if name not in bound.arguments:
                    kwargs[name] = value
            return await fn(self, *args, **kwargs)

        return call

    return decorate


_ABSENT = object()


def _make_bioengine_stub():
    stub = types.ModuleType("bioengine")
    stub.logger = logging.getLogger("test-broker")
    stub.app = lambda **_kw: (lambda cls: cls)
    stub.method = _resolving_method
    stub.async_init = lambda fn: fn
    stub.health_check = lambda fn: fn
    return stub


def _make_hypha_rpc_stub():
    stub = types.ModuleType("hypha_rpc")

    async def _connect(*_a, **_kw):  # pragma: no cover - never called
        raise AssertionError("tests must not connect to Hypha")

    stub.connect_to_server = _connect
    return stub


def _install_runtime_stubs() -> dict:
    """Install the stubs UNCONDITIONALLY, remembering what each name held before.

    An earlier version installed a stub only when the name was ABSENT, which
    made this file's result depend on what ran before it in the same pytest process.
    If another app's suite had already imported the REAL ``bioengine``, this file
    inserted nothing and then imported ``broker`` against the real package, which does
    not provide the resolving ``method`` decorator these tests rely on -- 23 failures
    and 34 collection errors, against 0 when this suite ran first.

    Installing unconditionally makes the import deterministic. Returning the PREVIOUS
    value per name -- including ``_ABSENT`` -- is what keeps the restore guarantee intact:
    the restore below puts back exactly what was there, so this file still cannot leave
    a fake ``bioengine`` behind for any other suite.
    """
    saved = {}
    for name, factory in (
        ("bioengine", _make_bioengine_stub),
        ("hypha_rpc", _make_hypha_rpc_stub),
    ):
        saved[name] = sys.modules.get(name, _ABSENT)
        sys.modules[name] = factory()
    return saved


_stubbed = _install_runtime_stubs()
import os

os.environ.setdefault("HYPHA_TOKEN", "test-token")

import broker as bk  # noqa: E402  (must follow the stubs)

# ``broker`` holds its own references now, so put ``sys.modules`` back exactly as it
# was. Leaving a fake ``bioengine`` here breaks every other app suite collected into
# the same pytest process -- it imports the stub instead of the real package.
# RESTORE, not delete: a plain ``del`` would evict a real module another suite had
# already imported, which is the same harm in the other direction.
for _name, _prev in _stubbed.items():
    if _prev is _ABSENT:
        del sys.modules[_name]
    else:
        sys.modules[_name] = _prev


# ---------------------------------------------------------------------------
# An in-memory Zarr store behind an httpx-shaped client
# ---------------------------------------------------------------------------

ROOT = "https://store.example/zarr/sample/"
ORIGIN = "https://bioimage.io"


class _Response:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self._body = body
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}

    def json(self):
        if isinstance(self._body, (bytes, str)):
            return json.loads(self._body)
        if self._body is None:
            raise ValueError("no body")
        return self._body


class FakeHttp:
    """Serves a dict of ``{url: (status, body, headers)}``; anything else 404s.

    Records every URL it was asked for, so a test can assert *which* chunk the
    preflight chose rather than only that it succeeded.
    """

    def __init__(self, objects):
        self.objects = objects
        self.requested = []

    async def get(self, url, headers=None):
        self.requested.append(url)
        if url not in self.objects:
            return _Response(404)
        status, body, resp_headers = self.objects[url]
        return _Response(status, body, resp_headers)


CORS_OK = {"Access-Control-Allow-Origin": "*"}


def _zarray(shape, chunks, dtype="|u1", compressor=None, filters=None):
    return {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": list(chunks),
        "dtype": dtype,
        "order": "C",
        "fill_value": 0,
        "compressor": compressor if compressor is not None else {"id": "blosc"},
        "filters": filters,
    }


def _store(
    axes=("c", "y", "x"),
    shapes=((3, 600, 800), (3, 300, 400)),
    dtype="|u1",
    compressor=None,
    chunk_headers=CORS_OK,
    chunk_status=200,
    omero=None,
):
    """A conforming two-level v2 OME-Zarr store, with knobs for each way it
    can fail."""
    zattrs = {
        "multiscales": [
            {
                "version": "0.4",
                "axes": [{"name": a} for a in axes],
                "datasets": [{"path": str(i)} for i in range(len(shapes))],
            }
        ]
    }
    if omero:
        zattrs["omero"] = omero
    objects = {
        ROOT + ".zattrs": (200, zattrs, {}),
        ROOT + ".zgroup": (200, {"zarr_format": 2}, {}),
    }
    for i, shape in enumerate(shapes):
        chunks = [1] * (len(shape) - 2) + [256, 256]
        objects[f"{ROOT}{i}/.zarray"] = (
            200,
            _zarray(shape, chunks, dtype, compressor),
            {},
        )
        key = ".".join(["0"] * len(shape))
        objects[f"{ROOT}{i}/{key}"] = (chunk_status, b"\x00\x00", chunk_headers)
    return objects


def _broker(objects):
    broker = bk.AnnotationBroker()
    broker._http = FakeHttp(objects)
    return broker


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


class TestProbeNgffSource:
    async def test_accepts_a_conforming_v2_store(self):
        broker = _broker(_store())
        probe = await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert (probe["width"], probe["height"]) == (800, 600)
        assert probe["dtype"] == "|u1"
        assert probe["levels"] == 2
        assert probe["channels"] is None
        assert len(probe["content_hint"]) == 16

    async def test_dimensions_come_from_the_axes_not_the_shape_tail(self):
        # yxc, so width/height are NOT shape[-1]/shape[-2].
        broker = _broker(_store(axes=("y", "x", "c"), shapes=((600, 800, 3),)))
        probe = await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert (probe["width"], probe["height"]) == (800, 600)

    async def test_preflight_fetches_the_coarsest_level(self):
        # The point of the preflight is to be cheap; fetching level 0's chunk
        # of a whole-slide image would not be.
        broker = _broker(_store(shapes=((3, 4096, 4096), (3, 512, 512), (3, 64, 64))))
        await broker._probe_ngff_source(ROOT, None, ORIGIN)
        chunks = [
            u
            for u in broker._http.requested
            if "/.z" not in u and not u.endswith("zarr.json")
        ]
        assert chunks == [f"{ROOT}2/0.0.0"]

    async def test_coarsest_is_by_size_not_by_position(self):
        # A store that lists its levels finest-last.
        broker = _broker(_store(shapes=((3, 64, 64), (3, 4096, 4096))))
        await broker._probe_ngff_source(ROOT, None, ORIGIN)
        chunks = [
            u
            for u in broker._http.requested
            if "/.z" not in u and not u.endswith("zarr.json")
        ]
        assert chunks == [f"{ROOT}0/0.0.0"]
        # ...and level 0 by *pyramid* order still sets the dimensions.
        probe = await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert probe["width"] == 64

    async def test_reads_omero_channel_names(self):
        broker = _broker(
            _store(omero={"channels": [{"label": "DAPI"}, {"label": "GFP"}]})
        )
        probe = await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert probe["channels"] == ["DAPI", "GFP"]

    async def test_content_hint_is_stable_and_source_dependent(self):
        a = await _broker(_store())._probe_ngff_source(ROOT, None, ORIGIN)
        b = await _broker(_store())._probe_ngff_source(ROOT, None, ORIGIN)
        c = await _broker(
            _store(omero={"channels": [{"label": "DAPI"}]})
        )._probe_ngff_source(ROOT, None, ORIGIN)
        assert a["content_hint"] == b["content_hint"]
        assert a["content_hint"] != c["content_hint"]

    async def test_rejects_a_group_that_is_not_ome_zarr(self):
        objects = {ROOT + ".zattrs": (200, {"something": "else"}, {})}
        with pytest.raises(bc.NgffSourceError, match="multiscales"):
            await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_a_root_with_no_zarr_metadata_at_all(self):
        with pytest.raises(bc.NgffSourceError, match="No Zarr metadata"):
            await _broker({})._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_a_level_that_is_a_group_rather_than_an_array(self):
        # `.zattrs` present, `.zarray` absent: the path resolves to something,
        # but not to pixels.
        objects = _store()
        del objects[f"{ROOT}1/.zarray"]
        objects[f"{ROOT}1/.zattrs"] = (200, {}, {})
        with pytest.raises(bc.NgffSourceError, match="does not contain"):
            await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_a_level_that_is_not_there_at_all(self):
        objects = _store()
        del objects[f"{ROOT}1/.zarray"]
        with pytest.raises(bc.NgffSourceError, match="No Zarr metadata"):
            await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_an_undecodable_codec_and_names_it(self):
        broker = _broker(_store(compressor={"id": "jpeg2k"}))
        with pytest.raises(bc.NgffSourceError, match="jpeg2k"):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_an_undecodable_filter(self):
        objects = _store()
        objects[f"{ROOT}0/.zarray"] = (
            200,
            _zarray((3, 600, 800), (1, 256, 256), filters=[{"id": "delta"}]),
            {},
        )
        with pytest.raises(bc.NgffSourceError, match="delta"):
            await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_accepts_an_uncompressed_store(self):
        broker = _broker(_store(compressor=False))
        probe = await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert probe["width"] == 800

    async def test_rejects_a_bigint_dtype(self):
        broker = _broker(_store(dtype="<i8"))
        with pytest.raises(bc.NgffSourceError, match="64-bit"):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_a_chunk_that_does_not_allow_our_origin(self):
        broker = _broker(_store(chunk_headers={}))
        with pytest.raises(
            bc.NgffSourceError, match="Access-Control-Allow-Origin: absent"
        ):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_rejects_a_chunk_that_allows_only_another_origin(self):
        broker = _broker(
            _store(
                chunk_headers={"Access-Control-Allow-Origin": "https://evil.example"}
            )
        )
        with pytest.raises(bc.NgffSourceError, match="cross-origin"):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_accepts_an_exact_origin_echo(self):
        broker = _broker(_store(chunk_headers={"Access-Control-Allow-Origin": ORIGIN}))
        assert (await broker._probe_ngff_source(ROOT, None, ORIGIN))["width"] == 800

    async def test_metadata_readable_but_data_not(self):
        broker = _broker(_store(chunk_status=403))
        with pytest.raises(bc.NgffSourceError, match="HTTP 403"):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_a_chunk_that_is_simply_absent_is_reported_as_such(self):
        objects = _store()
        for key in [k for k in objects if k.endswith("0.0.0")]:
            del objects[key]
        with pytest.raises(bc.NgffSourceError, match="HTTP 404"):
            await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)

    async def test_a_transport_failure_names_the_url(self):
        class Boom(FakeHttp):
            async def get(self, url, headers=None):
                raise ConnectionError("dns")

        broker = bk.AnnotationBroker()
        broker._http = Boom({})
        with pytest.raises(bc.NgffSourceError, match="Could not reach"):
            await broker._probe_ngff_source(ROOT, None, ORIGIN)


class TestProbeV3Store:
    def _objects(self, separator="/"):
        group = {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "ome": {
                    "multiscales": [
                        {
                            "axes": [{"name": "y"}, {"name": "x"}],
                            "datasets": [{"path": "0"}],
                        }
                    ]
                }
            },
        }
        array = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [600, 800],
            "data_type": "uint16",
            "chunk_grid": {
                "name": "regular",
                "configuration": {"chunk_shape": [256, 256]},
            },
            "chunk_key_encoding": {
                "name": "default",
                "configuration": {"separator": separator},
            },
            "codecs": [{"name": "bytes"}, {"name": "blosc"}],
            "fill_value": 0,
        }
        key = "c" + separator + separator.join(["0", "0"])
        return {
            ROOT + "zarr.json": (200, group, {}),
            f"{ROOT}0/zarr.json": (200, array, {}),
            f"{ROOT}0/{key}": (200, b"\x00", CORS_OK),
        }

    async def test_accepts_a_v3_store(self):
        probe = await _broker(self._objects())._probe_ngff_source(ROOT, None, ORIGIN)
        assert (probe["width"], probe["height"], probe["dtype"]) == (800, 600, "uint16")

    async def test_v3_chunk_key_uses_the_declared_separator(self):
        broker = _broker(self._objects(separator="."))
        await broker._probe_ngff_source(ROOT, None, ORIGIN)
        assert f"{ROOT}0/c.0.0" in broker._http.requested

    async def test_zarr_json_wins_over_a_stale_zattrs(self):
        objects = self._objects()
        objects[ROOT + ".zattrs"] = (
            200,
            {"multiscales": [{"datasets": [{"path": "old"}]}]},
            {},
        )
        probe = await _broker(objects)._probe_ngff_source(ROOT, None, ORIGIN)
        assert probe["levels"] == 1


# ---------------------------------------------------------------------------
# import_ngff_image
# ---------------------------------------------------------------------------


@pytest.fixture
def importer(tmp_path, monkeypatch):
    """A broker whose artifact I/O is in memory, so the test exercises the
    import logic rather than Hypha."""
    monkeypatch.setattr(bk, "STATE_ROOT", tmp_path)
    broker = _broker(_store())
    state = {
        "meta": {
            "artifact_id": "ws/ds",
            "owner": {"id": "u1"},
            "labels": [],
            "image_dims": {},
        },
        "manifest": None,
        "listing": [],
        "written": [],
        "committed": 0,
    }
    broker._state = state

    def _require_role(_context, _artifact_id, _minimum):
        return state["meta"], {"id": "u1"}, "owner"

    async def _read_json_file(_artifact_id, path, default=None):
        return state["manifest"] if path == bc.IMAGE_MANIFEST_PATH else default

    async def _list_files_safe(_artifact_id, _dir_path):
        return state["listing"]

    async def _list_files_all(_artifact_id, _dir_path, stage=True):
        """``(entries, complete)``, because the image reads are PAGED now.

        A double patched only over `_list_files_safe` stopped intercepting when
        the reads moved to `_list_files_all`, and the calls fell through to the
        real method and the absent `_am` -- 19 tests in this file failed that
        way. ``complete=True`` here on purpose: these tests are about the import
        logic, and the short-read refusals have their own cases, so a double
        that reported an incomplete read would make every one of them refuse for
        a reason none of them is about. A test that wants the short read says so
        by patching this with ``False``.
        """
        return state["listing"], True

    async def _write_json_file(_artifact_id, path, data):
        state["written"].append((path, data))
        if path == bc.IMAGE_MANIFEST_PATH:
            state["manifest"] = json.loads(json.dumps(data))

    async def _ensure_staged(_artifact_id, fn):
        return await fn()

    async def _commit(_artifact_id):
        state["committed"] += 1

    monkeypatch.setattr(broker, "_require_role", _require_role)
    monkeypatch.setattr(broker, "_read_json_file", _read_json_file)
    monkeypatch.setattr(broker, "_list_files_safe", _list_files_safe)
    monkeypatch.setattr(broker, "_list_files_all", _list_files_all)
    monkeypatch.setattr(broker, "_write_json_file", _write_json_file)
    monkeypatch.setattr(broker, "_ensure_staged", _ensure_staged)
    monkeypatch.setattr(broker, "_commit_tolerating_pending_uploads", _commit)
    # write_metadata would otherwise touch the real state dir; tmp_path is
    # already wired above, but the record has to exist for a re-read.
    bc.write_metadata(state["meta"], root=tmp_path)
    return broker


class TestImportNgffImage:
    async def test_writes_a_remote_entry_and_commits(self, importer):
        out = await importer.import_ngff_image("ws/ds", ROOT, context=None)
        assert out["stem"] == "sample"
        assert out["state"] == "remote"
        assert (out["width"], out["height"]) == (800, 600)
        assert out["levels"] == 2
        assert "path" not in out

        stored = bc.parse_image_manifest(importer._state["manifest"])
        assert set(stored) == {"sample"}
        assert stored["sample"]["source"]["store_root"] == ROOT
        # A staged-only write disappears after a restage, so it must commit.
        assert importer._state["committed"] == 1

    async def test_a_bad_plane_is_REFUSED_BY_THE_IMPORT_and_writes_nothing(
        self, importer
    ):
        """Through the real import, because that is the only thing that proves
        the refusal reaches the manifest decision.

        A source-text check that the validator is called was measured GREEN
        against a mutant wrapping the call in `try/except ValueError: pass`:
        with the refusal swallowed, {'z': 1.5} is written and then int()-coerced
        to slice 1, which is the wrong-slice bug. Only driving the import can
        see that, so this asserts BOTH that it raises AND that nothing was
        stored -- a refusal that still commits a manifest is not a refusal.
        """
        # the fixture store is (c, y, x), so 'z' is not one of its axes at all
        with pytest.raises(ValueError) as e:
            await importer.import_ngff_image(
                "ws/ds", ROOT, planes={"z": 0}, context=None
            )
        assert "'z'" in str(e.value) and "does not have" in str(e.value)
        assert importer._state["manifest"] is None, "a refused import wrote a manifest"
        assert importer._state["committed"] == 0, "a refused import committed"

    async def test_a_fractional_plane_is_REFUSED_BY_THE_IMPORT(
        self, importer, monkeypatch
    ):
        """The one the swallowed-refusal mutant let through: int(1.5) is 1, so a
        permissive path records a real slice the caller never asked for.

        On a z-STACK probe, not the fixture's (c, y, x) store. Sent as
        {'c': 1.5} the channel rule refuses it first, so the test passed without
        the whole-number check at all and its name claimed more than it showed.
        """

        async def _zstack_probe(_root, _mp, _origin):
            return {
                "store_root": ROOT,
                "multiscale_path": None,
                "stem": "sample",
                "width": 800,
                "height": 600,
                "dtype": "|u1",
                "channels": None,
                "levels": 1,
                "content_hint": "deadbeef",
                "dataset_paths": ["0"],
                "axis_roles": {"y": 1, "x": 2},
                "level0_shape": [9, 600, 800],
                "axes": ["z", "y", "x"],
            }

        monkeypatch.setattr(importer, "_probe_ngff_source", _zstack_probe)
        with pytest.raises(ValueError) as e:
            await importer.import_ngff_image(
                "ws/ds", ROOT, planes={"z": 1.5}, context=None
            )
        assert importer._state["committed"] == 0
        assert "whole number" in str(e.value), str(e.value)

    async def test_a_plane_on_the_CHANNEL_axis_is_refused_by_the_import(self, importer):
        """The fixture's axes are (c, y, x) with c as the channel, and the reader
        keeps the channel whole, so recording a channel plane would have the
        manifest claim something training does not do."""
        with pytest.raises(ValueError) as e:
            await importer.import_ngff_image(
                "ws/ds", ROOT, planes={"c": 0}, context=None
            )
        assert "channel" in str(e.value).lower()
        assert importer._state["committed"] == 0

    async def test_a_RECORDED_plane_round_trips_to_what_the_READER_consumes(
        self, importer, monkeypatch
    ):
        """Not just into the entry: through `ngff_region_source`, which is the
        one place the stored source becomes the shape a trainer reads.

        Asserting on `entry["source"]["planes"]` alone was measured GREEN
        against a mutant that made `ngff_region_source` return
        `"planes": None` -- the plane would be stored and never delivered.

        The fixture's own store is (c, y, x) and has no z, so only the PROBE is
        replaced here, with a z-stack layout. Rebuilding the broker instead was
        tried and is the wrong shape: it loses the fixture's artifact-I/O stubs,
        and the test then fails on a missing artifact manager rather than on
        anything it means to check.
        """

        async def _zstack_probe(_root, _multiscale_path, _origin):
            return {
                "store_root": ROOT,
                "multiscale_path": None,
                "stem": "sample",
                "width": 800,
                "height": 600,
                "dtype": "|u1",
                "channels": None,
                "levels": 1,
                "content_hint": "deadbeef",
                "dataset_paths": ["0"],
                "axis_roles": {"t": None, "c": None, "z": None, "y": 1, "x": 2},
                "level0_shape": [9, 600, 800],
                "axes": ["z", "y", "x"],
            }

        monkeypatch.setattr(importer, "_probe_ngff_source", _zstack_probe)
        out = await importer.import_ngff_image(
            "ws/ds", ROOT, planes={"z": 4}, context=None
        )
        assert out["state"] == "remote"
        stored = bc.parse_image_manifest(importer._state["manifest"])
        entry = stored[out["stem"]]
        assert entry["source"]["planes"] == {"z": 4}
        ref = bc.ngff_region_source(entry)
        assert ref is not None, "the stored entry yields no reader reference at all"
        assert ref["planes"] == {
            "z": 4
        }, f"the plane does not reach the reader's reference: {ref.get('planes')!r}"

    async def test_the_IMPORT_records_the_axis_names_in_the_layout(self, importer):
        """Through the real import, because that is the only thing that writes a
        layout, and a test that seeds a manifest cannot see this at all.

        Dropping the axis names at this call site was measured GREEN against the
        rest of the suite for exactly that reason: every other layout test hands
        in a manifest entry that already has them. What it costs is the region
        reader's refusal message, which would tell the owner of a z-stack to
        re-import a source they had just imported.
        """
        await importer.import_ngff_image("ws/ds", ROOT, context=None)
        stored = bc.parse_image_manifest(importer._state["manifest"])
        layout = stored["sample"]["source"]["layout"]
        assert layout["axes"] == [
            "c",
            "y",
            "x",
        ], f"the axis names were not recorded at import: {layout!r}"
        # And the rest of the layout, so this test fails on a dropped key rather
        # than on only the one that prompted it.
        assert layout["dataset_paths"] == ["0", "1"]
        assert layout["axis_roles"] == {"y": 1, "x": 2, "c": 0}
        assert layout["level0_shape"] == [3, 600, 800]

    async def test_a_region_reference_built_from_a_REAL_import_is_readable(
        self, importer
    ):
        """The end of the pipe, assembled by nobody's fixture.

        Each half is covered -- the import records a layout, and
        ``ngff_region_source`` turns a layout into a reference -- and the two
        could still disagree about a key name without either test noticing. This
        reads the reference out of what the import actually wrote.
        """
        await importer.import_ngff_image("ws/ds", ROOT, context=None)
        stored = bc.parse_image_manifest(importer._state["manifest"])
        src = bc.ngff_region_source(stored["sample"])
        assert src is not None, "a freshly imported remote stem is not readable"
        assert src["axes"] == ["c", "y", "x"]
        assert src["dataset_paths"] == ["0", "1"]
        assert src["level0_shape"] == [3, 600, 800]
        assert src["axis_roles"] == {"y": 1, "x": 2, "c": 0}

    async def test_derives_the_stem_from_the_store_root(self, importer):
        importer._http.objects = {
            k.replace(ROOT, "https://s3.example/bucket/my-sample.zarr/"): v
            for k, v in importer._http.objects.items()
        }
        out = await importer.import_ngff_image(
            "ws/ds", "https://s3.example/bucket/my-sample.zarr", context=None
        )
        assert out["stem"] == "my-sample"

    async def test_an_explicit_stem_wins(self, importer):
        out = await importer.import_ngff_image(
            "ws/ds", ROOT, stem="chosen", context=None
        )
        assert out["stem"] == "chosen"

    async def test_rejects_a_stem_that_could_be_a_path(self, importer):
        for stem in ("../escape", "a/b", "with space", ".."):
            with pytest.raises(ValueError, match="Invalid image name"):
                await importer.import_ngff_image("ws/ds", ROOT, stem=stem, context=None)

    async def test_rejects_a_collision_with_an_existing_image(self, importer):
        importer._state["listing"] = [{"name": "sample.png", "type": "file"}]
        with pytest.raises(ValueError, match="already an image"):
            await importer.import_ngff_image("ws/ds", ROOT, context=None)

    async def test_a_second_import_keeps_the_first(self, importer):
        await importer.import_ngff_image("ws/ds", ROOT, stem="one", context=None)
        await importer.import_ngff_image("ws/ds", ROOT, stem="two", context=None)
        assert set(bc.parse_image_manifest(importer._state["manifest"])) == {
            "one",
            "two",
        }

    async def test_a_query_string_credential_is_refused_before_any_fetch(
        self, importer
    ):
        with pytest.raises(bc.NgffSourceError, match="query string"):
            await importer.import_ngff_image("ws/ds", ROOT + "?token=abc", context=None)
        assert importer._http.requested == []
        assert importer._state["manifest"] is None

    async def test_a_failed_preflight_writes_nothing(self, importer):
        importer._http.objects = _store(compressor={"id": "jpeg2k"})
        with pytest.raises(bc.NgffSourceError):
            await importer.import_ngff_image("ws/ds", ROOT, context=None)
        assert importer._state["manifest"] is None
        assert importer._state["committed"] == 0


class TestImportARegion:
    """§13 step 6. The entry *is* the patch."""

    REGION = {"x": 100, "y": 50, "width": 256, "height": 128}

    async def test_the_entry_is_sized_to_the_patch(self, importer):
        out = await importer.import_ngff_image(
            "ws/ds", ROOT, region=self.REGION, context=None
        )
        # 800x600 store, 256x128 patch.
        assert (out["width"], out["height"]) == (256, 128)
        assert out["source"]["region"] == self.REGION

    async def test_no_region_is_still_the_whole_store(self, importer):
        out = await importer.import_ngff_image("ws/ds", ROOT, context=None)
        assert (out["width"], out["height"]) == (800, 600)
        assert out["source"]["region"] is None

    async def test_a_whole_store_region_is_indistinguishable_from_none(self, importer):
        whole = await importer.import_ngff_image(
            "ws/ds",
            ROOT,
            stem="a",
            region={"x": 0, "y": 0, "width": 800, "height": 600},
            context=None,
        )
        assert whole["source"]["region"] is None

    async def test_the_far_edge_is_clamped_to_the_store(self, importer):
        out = await importer.import_ngff_image(
            "ws/ds",
            ROOT,
            region={"x": 700, "y": 500, "width": 400, "height": 400},
            context=None,
        )
        assert (out["width"], out["height"]) == (100, 100)

    async def test_a_region_outside_the_store_writes_nothing(self, importer):
        with pytest.raises(ValueError, match="outside"):
            await importer.import_ngff_image(
                "ws/ds",
                ROOT,
                region={"x": 900, "y": 0, "width": 8, "height": 8},
                context=None,
            )
        assert importer._state["manifest"] is None

    async def test_the_region_survives_a_manifest_round_trip(self, importer):
        await importer.import_ngff_image(
            "ws/ds", ROOT, stem="patch", region=self.REGION, context=None
        )
        stored = bc.parse_image_manifest(importer._state["manifest"])
        assert stored["patch"]["source"]["region"] == self.REGION


class TestProbeNgffSourceRpc:
    """The RPC around ``_probe_ngff_source`` (whose own tests are above).

    The dialog needs the slide's extent before it can offer a patch of it,
    and nothing is written to get it."""

    @pytest.fixture
    def prober(self, importer, monkeypatch):
        monkeypatch.setattr(
            importer, "_ctx_user", staticmethod(lambda _c: {"id": "u1", "email": None})
        )
        return importer

    async def test_reports_the_extent_and_writes_nothing(self, prober):
        out = await prober.probe_ngff_source(ROOT, context=None)
        assert (out["width"], out["height"]) == (800, 600)
        assert out["levels"] == 2
        assert out["store_root"] == ROOT
        assert out["stem"] == "sample"
        assert out["max_materialise_bytes"] == bc.MAX_MATERIALISE_BYTES
        assert prober._state["manifest"] is None
        assert prober._state["committed"] == 0

    async def test_it_reports_the_store_layout_for_a_caller_that_reads_pixels(
        self, prober
    ):
        """The probe already parses ``multiscales`` and resolves the axis roles;
        returning them lets model-finetune read one region of this store without
        parsing OME-NGFF a third time.

        Why a third: ``parse_ngff_multiscales`` and ``ngff_axis_roles`` both say
        they mirror ``ngffLayout.ts``, so two implementations already have to
        agree. A copy inside another app drifts, and the copy that drifts is the
        one nobody renders with.
        """
        out = await prober.probe_ngff_source(ROOT, context=None)
        # The fixture store is a v0.4 two-level pyramid, axes (c, y, x),
        # level 0 = (3, 600, 800).
        assert out["dataset_paths"] == ["0", "1"]
        assert out["axes"] == ["c", "y", "x"]
        assert out["axis_roles"] == {"y": 1, "x": 2, "c": 0}
        assert out["level0_shape"] == [3, 600, 800]
        # Still metadata only: no pixel was read into the broker to produce it.
        assert prober._state["manifest"] is None
        assert prober._state["committed"] == 0

    async def test_the_reported_layout_agrees_with_the_reported_extent(self, prober):
        """The tie that stops the new keys drifting from the old ones.

        ``width``/``height`` were already trusted by every existing caller.
        Indexing ``level0_shape`` with ``axis_roles`` has to reproduce them, or
        one of the two is wrong and a crop would be taken from the wrong axis —
        which is exactly the failure that would NOT show up as an error, only as
        a transposed image.
        """
        out = await prober.probe_ngff_source(ROOT, context=None)
        shape, roles = out["level0_shape"], out["axis_roles"]
        assert shape[roles["x"]] == out["width"]
        assert shape[roles["y"]] == out["height"]
        # And the roles must point inside the array they describe.
        assert len(shape) == len(out["axes"])
        assert all(0 <= roles[k] < len(shape) for k in ("y", "x"))

    async def test_the_credential_is_used_but_not_returned(self, prober):
        tokened = "https://ov.example/t/secret-123/zarr/ds1/"
        prober._http.objects = {
            k.replace(ROOT, tokened): v for k, v in _store().items()
        }
        out = await prober.probe_ngff_source(tokened, context=None)
        assert out["store_root"] == "https://ov.example/zarr/ds1/"
        assert all(u.startswith(tokened) for u in prober._http.requested)

    async def test_an_anonymous_caller_cannot_make_the_broker_fetch(self, importer):
        with pytest.raises(PermissionError):
            await importer.probe_ngff_source(
                ROOT, context={"user": {"id": "http-anonymous", "is_anonymous": True}}
            )
        assert importer._http.requested == []


class TestImportKeepsTheCredentialOutOfTheArtifact:
    """§12, decided 2026-09-10. The manifest lives in something ``set_public``
    can expose, so a token in it would leak to anyone with the dataset URL."""

    TOKENED = "https://ov.example/t/secret-123/zarr/ds1/"
    UNTOKENED = "https://ov.example/zarr/ds1/"

    @pytest.fixture
    def tokened(self, importer):
        importer._http.objects = {
            k.replace(ROOT, self.TOKENED): v for k, v in _store().items()
        }
        return importer

    async def test_the_token_is_used_to_fetch_but_not_stored(self, tokened):
        out = await tokened.import_ngff_image(
            "ws/ds", self.TOKENED, stem="s", context=None
        )

        assert all(u.startswith(self.TOKENED) for u in tokened._http.requested)
        blob = json.dumps(tokened._state["manifest"])
        assert "secret-123" not in blob
        assert out["source"]["store_root"] == self.UNTOKENED

    # Both of these now read the STORED record instead of the fixture's in-memory
    # `_state["meta"]`. The import records the credential through `update_metadata`,
    # which re-reads the record and re-applies the change, so that a long import
    # cannot strand itself behind a write refused for being stale. That re-read is
    # the point of the fix, and it means the credential no longer lands in the dict
    # the fixture happens to be holding.
    #
    # The negative case matters more than it looks: `"ngff_credentials" not in
    # <the fake>` would keep passing even if a credential WERE written, because the
    # write now goes somewhere that dict cannot see. Asserting on the fake would be
    # asserting on the harness rather than on the behaviour.
    async def test_the_token_lands_in_broker_metadata(self, tokened):
        await tokened.import_ngff_image("ws/ds", self.TOKENED, stem="s", context=None)
        stored = bc.read_metadata("ws/ds", root=bk.STATE_ROOT) or {}
        assert stored.get("ngff_credentials") == {self.UNTOKENED: "secret-123"}

    async def test_an_untokened_source_records_no_credential(self, importer):
        await importer.import_ngff_image("ws/ds", ROOT, stem="s", context=None)
        stored = bc.read_metadata("ws/ds", root=bk.STATE_ROOT) or {}
        assert "ngff_credentials" not in stored


class TestGetImageUrl:
    @pytest.fixture
    def served(self, importer, monkeypatch):
        async def _get_file(artifact_id=None, file_path=None, stage=None):
            return f"https://signed.example/{file_path}?sig=1"

        importer._am = types.SimpleNamespace(get_file=_get_file)

        async def _image_entry(_artifact_id, stem):
            return importer._state["entries"][stem]

        monkeypatch.setattr(importer, "_image_entry", _image_entry)
        importer._state["entries"] = {}
        return importer

    async def test_a_local_image_keeps_the_pre_0_10_0_shape(self, served):
        served._state["entries"] = {"a": bc.local_image_entry("a.tif")}
        out = await served.get_image_url("ws/ds", "a", context=None)
        assert out["kind"] == "file"
        assert out["read_url"].startswith("https://signed.example/images/a.tif")
        assert out["stem"] == "a"

    async def test_a_remote_image_returns_the_store_root(self, served):
        served._state["entries"] = {
            "r": bc.remote_image_entry("https://x/zarr/ds/", "0", 800, 600)
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out == {
            "stem": "r",
            "kind": "ngff",
            "store_root": "https://x/zarr/ds/",
            "multiscale_path": "0",
            "region": None,
            # Both present and null: this source recorded neither, and the
            # viewer distinguishes "no plane, draw the only slice" from "plane
            # unknown". Asserted as an EXACT dict so a field added to this
            # response without a decision shows up here.
            "planes": None,
            "level0_shape": None,
        }

    async def test_a_patch_carries_its_region_to_the_reader(self, served):
        region = {"x": 10, "y": 20, "width": 512, "height": 384}
        served._state["entries"] = {
            "r": bc.remote_image_entry(
                "https://x/zarr/slide/", None, 512, 384, region=region
            )
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        # Without this the browser would open the whole slide and the viewer
        # would show the wrong pixels at the wrong size, which is exactly the
        # failure a region is supposed to prevent.
        assert out["region"] == region

    async def test_the_credential_is_spliced_in_after_the_role_check(self, served):
        served._state["entries"] = {
            "r": bc.remote_image_entry("https://ov.example/zarr/ds1/", None, 8, 8)
        }
        served._state["meta"]["ngff_credentials"] = {
            "https://ov.example/zarr/ds1/": "secret-123"
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["store_root"] == "https://ov.example/t/secret-123/zarr/ds1/"

    async def test_a_remote_image_whose_credential_is_gone_still_resolves(self, served):
        # Moving a dataset to another deployment loses the token; the source
        # is then unreadable, but that must surface as a failed fetch, not as
        # a broker error that hides the whole image.
        served._state["entries"] = {
            "r": bc.remote_image_entry("https://ov.example/zarr/ds1/", None, 8, 8)
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["store_root"] == "https://ov.example/zarr/ds1/"

    # ── the recorded plane has to reach the browser ──────────────────────

    async def test_a_recorded_PLANE_reaches_the_reader(self, served):
        """CLAUSE 1. The page has no other way to learn it: `get_image_url` is
        the only call the annotate page makes to resolve an image."""
        served._state["entries"] = {
            "r": bc.remote_image_entry(
                "https://x/zarr/stack/",
                "0",
                64,
                64,
                planes={"z": 4},
                layout={
                    "dataset_paths": ["0", "1"],
                    "axis_roles": {"y": 1, "x": 2},
                    "level0_shape": [9, 64, 64],
                    "axes": ["z", "y", "x"],
                },
            )
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["planes"] == {"z": 4}
        assert out["level0_shape"] == [9, 64, 64]

    async def test_a_source_with_NO_plane_returns_null_for_both(self, served):
        """CLAUSE 1, the other half. A 2-D source has no plane to report, and
        null is a different statement from a missing key -- the viewer draws the
        only slice for one and refuses for the other."""
        served._state["entries"] = {
            "r": bc.remote_image_entry("https://x/zarr/flat/", "0", 64, 64)
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["planes"] is None
        assert out["level0_shape"] is None
        assert "planes" in out and "level0_shape" in out, (
            "the keys must be PRESENT and null, not absent: the documented "
            "shape promises them"
        )

    async def test_a_3D_source_carries_BOTH_fields_together(self, served):
        """Both fields travel for a source that records a plane AND a layout.

        ⚠ THIS TEST DOES NOT, AND CANNOT, COVER THE Z-DOWNSAMPLING CASE. An
        earlier version of it was named for that and claimed to, and the claim
        was false in two ways worth recording:

        * its fixture had no z-downsampled level at all. It was identical to
          `test_a_recorded_PLANE_reaches_the_reader`'s but for the store_root;
          the "level 1 has 5 slices" existed only in a comment, so every mutant
          that reddened it reddened that test too and it had ZERO unique kills;
        * its docstring said a y/x-only pyramid would let the assertion pass
          with the fields dropped. That is not true of any pyramid:
          `get_image_url` is a PASS-THROUGH and never sees a level's shape, so
          dropping the fields fails identically everywhere.

        The per-level index is derived by the VIEWER from `level0_shape` plus
        the store's own level shapes. Nothing in this repo reads a level shape,
        so the z-downsampling behaviour is not verifiable on the broker side at
        all -- it belongs to the page, which is where the row's clause 2 puts
        it. This test is therefore scoped to what it really checks: the two
        fields arrive together and unmangled.
        """
        served._state["entries"] = {
            "r": bc.remote_image_entry(
                "https://x/zarr/zstack/",
                "0",
                64,
                64,
                planes={"z": 4},
                layout={
                    "dataset_paths": ["0", "1"],
                    "axis_roles": {"y": 1, "x": 2},
                    "level0_shape": [9, 64, 64],
                    "axes": ["z", "y", "x"],
                },
            )
        }
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["planes"] == {"z": 4}
        assert out["level0_shape"] == [9, 64, 64], (
            "the level-0 extent is what the VIEWER derives a per-level index "
            "from; this asserts it arrives, not that the derivation is right"
        )

    async def test_a_remote_image_whose_layout_is_absent_does_not_raise(self, served):
        """An entry imported before layout was recorded must still resolve. The
        page refuses to DRAW it, which is the safe state; the broker must not
        turn it into an error that hides the image entirely."""
        entry = bc.remote_image_entry("https://x/zarr/old/", "0", 8, 8, planes={"z": 1})
        entry["source"].pop("layout", None)
        served._state["entries"] = {"r": entry}
        out = await served.get_image_url("ws/ds", "r", context=None)
        assert out["planes"] == {"z": 1}
        assert out["level0_shape"] is None

    async def test_an_entry_with_neither_a_file_nor_a_source_raises(self, served):
        served._state["entries"] = {"broken": {"state": "local"}}
        with pytest.raises(FileNotFoundError, match="no file and no readable source"):
            await served.get_image_url("ws/ds", "broken", context=None)


class TestSplitsExcludeRemoteImages:
    @pytest.fixture
    def guard(self, importer, monkeypatch):
        async def _image_manifest(_artifact_id, **_kw):
            return importer._state["entries"]

        monkeypatch.setattr(importer, "_image_manifest", _image_manifest)
        importer._state["entries"] = {
            "local-a": bc.local_image_entry("local-a.tif"),
            "local-b": bc.local_image_entry("local-b.tif"),
            "remote-a": bc.remote_image_entry("https://x/", None, 8, 8),
        }
        return importer

    async def test_local_stems_pass(self, guard):
        await guard._validate_split_stems_are_images("ws/ds", ["local-a", "local-b"])

    async def test_a_remote_stem_is_refused_by_name(self, guard):
        with pytest.raises(ValueError, match="Not materialised.*remote-a"):
            await guard._validate_split_stems_are_images(
                "ws/ds", ["local-a", "remote-a"]
            )

    async def test_an_unknown_stem_still_reports_unknown_not_unmaterialised(
        self, guard
    ):
        with pytest.raises(ValueError, match="Not images of this dataset: ghost"):
            await guard._validate_split_stems_are_images("ws/ds", ["ghost"])


class TestForgetRemoteImage:
    """An import with a typo in the URL has to be undoable. ``remote``
    entries are never pruned by ``sync_image_manifest``, so without this the
    row would be permanent."""

    async def test_drops_the_entry_and_commits(self, importer):
        await importer.import_ngff_image("ws/ds", ROOT, stem="gone", context=None)
        committed_before = importer._state["committed"]

        out = await importer.forget_remote_image("ws/ds", "gone", context=None)

        assert out == {"stem": "gone", "forgotten": True, "images": 0}
        assert bc.parse_image_manifest(importer._state["manifest"]) == {}
        assert importer._state["committed"] == committed_before + 1

    async def test_keeps_every_other_entry(self, importer):
        await importer.import_ngff_image("ws/ds", ROOT, stem="one", context=None)
        await importer.import_ngff_image("ws/ds", ROOT, stem="two", context=None)

        await importer.forget_remote_image("ws/ds", "one", context=None)

        assert set(bc.parse_image_manifest(importer._state["manifest"])) == {"two"}

    async def test_refuses_a_local_image(self, importer):
        importer._state["manifest"] = bc.build_image_manifest(
            {"a": bc.local_image_entry("a.tif")}
        )
        with pytest.raises(ValueError, match="local image"):
            await importer.forget_remote_image("ws/ds", "a", context=None)
        assert set(bc.parse_image_manifest(importer._state["manifest"])) == {"a"}

    async def test_an_unknown_stem_raises(self, importer):
        with pytest.raises(FileNotFoundError, match="not an image"):
            await importer.forget_remote_image("ws/ds", "ghost", context=None)

    async def test_a_local_file_absent_from_the_manifest_is_not_swept_in(
        self, importer
    ):
        # The write-back is stored-minus-one, never a merge, so a file the
        # manifest has not caught up with must not gain an entry here.
        await importer.import_ngff_image("ws/ds", ROOT, stem="remote-one", context=None)
        importer._state["listing"] = [{"name": "late.png", "type": "file"}]

        await importer.forget_remote_image("ws/ds", "remote-one", context=None)

        assert bc.parse_image_manifest(importer._state["manifest"]) == {}


class TestGetTrainingUrlsServesRegions:
    """``get_training_urls`` hands a remote OME-Zarr stem over as a region.

    These are the first tests this function has. It had none before: a grep for
    ``get_training_urls`` across this app's suite matched nothing, and nothing
    asserted the refusal it used to raise — so the 347 passing tests said
    nothing whatever about the path that feeds every training run.
    """

    LAYOUT = {
        "dataset_paths": ["0", "1"],
        "axis_roles": {"y": 1, "x": 2, "c": 0},
        "level0_shape": [3, 600, 800],
        "axes": ["c", "y", "x"],
    }
    REGION = {"x": 16, "y": 32, "width": 64, "height": 48}

    def _remote(self, with_layout=True):
        return bc.remote_image_entry(
            ROOT,
            None,
            self.REGION["width"],
            self.REGION["height"],
            dtype="|u1",
            region=dict(self.REGION),
            layout=dict(self.LAYOUT) if with_layout else None,
        )

    @pytest.fixture
    def trainer(self, importer, monkeypatch):
        """The broker with a split, a manifest and minting stubbed.

        Only what this method reads is faked; the region decision itself runs
        for real, which is the point.
        """
        state = {"manifest": {}, "minted": []}

        async def _read_split_or_raise(_a, _l, _s):
            return {"train": ["remote-stem", "local-stem"], "test": []}

        async def _image_manifest(_a):
            return state["manifest"]

        async def _list_files_safe(_a, dir_path):
            if dir_path.endswith("user-u1"):
                # A pair needs BOTH a png and a geojson at the same timestamp,
                # and the timestamp format is \d{8}-\d{6}; anything else parses
                # to None and the stem is silently not annotated.
                return [
                    {"name": "remote-stem-20261125-080000.png"},
                    {"name": "remote-stem-20261125-080000.geojson"},
                    {"name": "local-stem-20261125-080000.png"},
                    {"name": "local-stem-20261125-080000.geojson"},
                ]
            return [{"name": "user-u1", "type": "directory"}]

        class _Am:
            async def get_file(self, artifact_id=None, file_path=None, stage=None):
                state["minted"].append(file_path)
                return f"https://signed.invalid/{file_path}"

        monkeypatch.setattr(importer, "_read_split_or_raise", _read_split_or_raise)
        monkeypatch.setattr(importer, "_image_manifest", _image_manifest)
        monkeypatch.setattr(importer, "_list_files_safe", _list_files_safe)
        monkeypatch.setattr(importer, "_am", _Am())
        importer._tstate = state
        return importer

    async def test_a_remote_region_stem_comes_back_as_a_region_reference(self, trainer):
        """THE case this change exists for, and the one that used to raise.

        The reference is exactly what the trainer consumes: store root, region
        and the layout, in one mapping.
        """
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        out = await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        rows = {r["stem"]: r for r in out["train"]}

        src = rows["remote-stem"]["image_source"]
        assert src["kind"] == bc.NGFF_SOURCE_KIND
        assert src["region"] == self.REGION
        assert src["dataset_paths"] == ["0", "1"]
        assert src["axis_roles"] == {"y": 1, "x": 2, "c": 0}
        assert src["level0_shape"] == [3, 600, 800]
        # No file exists for it, so no image URL was minted for it.
        assert "image_url" not in rows["remote-stem"]
        assert not any("remote-stem.tif" in m for m in trainer._tstate["minted"])

    async def test_a_materialised_stem_still_gets_a_presigned_url(self, trainer):
        """The regression guard. Every existing caller reads ``image_url``, and a
        region stem must not change what a file stem returns."""
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        out = await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        rows = {r["stem"]: r for r in out["train"]}
        assert rows["local-stem"]["image_url"].endswith("images/local-stem.tif")
        assert "image_source" not in rows["local-stem"]
        # And both pairs got their geojson, region stem included.
        assert all("geojson_url" in r for r in out["train"])

    async def test_a_remote_stem_imported_before_the_layout_is_still_REFUSED(
        self, trainer
    ):
        """An NGFF source with no recorded layout cannot be read: nothing says
        which level is full resolution. Refused by name rather than guessed at —
        guessing "0" is wrong for the stores that call it "s0"."""
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(with_layout=False),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        with pytest.raises(ValueError, match="neither be read as a region"):
            await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)

    async def test_a_stem_with_no_manifest_entry_is_still_refused(self, trainer):
        """Deleted outright, so there is neither a file nor a source."""
        trainer._tstate["manifest"] = {
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        with pytest.raises(ValueError, match="remote-stem"):
            await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)

    async def test_the_refusal_tells_the_owner_to_RE_IMPORT_not_to_annotate(
        self, trainer
    ):
        """The message is the whole value of the refusal, and the first version
        of it gave the wrong instruction.

        Every NGFF stem imported before the layout was recorded lands here. It
        is correctly refused, but telling its owner that "a remote OME-Zarr
        image is trainable as imported" describes exactly the stem in front of
        them and leaves them nothing to do. What fixes it is re-importing the
        source, because that is when the layout is captured.
        """
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(with_layout=False),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        with pytest.raises(ValueError) as err:
            await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        msg = str(err.value)
        assert "re-import" in msg, f"the repair is not stated: {msg}"
        assert "older version" in msg, f"the cause is not named: {msg}"

    async def test_the_axis_NAMES_reach_the_trainer(self, trainer):
        """Not decoration. The reader refuses a z-stack it cannot resolve a
        plane for, and it can only name the axis — or accept a plane for it —
        if it knows the axis is called z. The y/x/c roles alone say which axes
        are spatial and nothing about what the others are."""
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        out = await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        rows = {r["stem"]: r for r in out["train"]}
        assert rows["remote-stem"]["image_source"]["axes"] == ["c", "y", "x"]

    async def test_a_CREDENTIALED_store_reaches_the_trainer_with_its_credential(
        self, trainer
    ):
        """Without this the training path fails at its first chunk GET, on
        exactly the stores the import flow accepted a credential for.

        The credential is deliberately NOT in the artifact (design §12), so a
        reference assembled from the manifest alone cannot open the store. The
        browser path splices it in on the way out of ``get_image_url``; this is
        the same splice on the way out of here, and the second assertion is the
        one that keeps it from becoming a leak: the manifest the artifact holds
        must still be untokened afterwards.
        """
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        trainer._state["meta"]["ngff_credentials"] = {ROOT: "tok-abc"}

        out = await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        src = {r["stem"]: r for r in out["train"]}["remote-stem"]["image_source"]
        assert (
            "/t/tok-abc/" in src["store_root"]
        ), f"the credential did not reach the trainer: {src['store_root']}"
        assert src["store_root"] == bc.apply_store_credential(ROOT, "tok-abc")

        stored = trainer._tstate["manifest"]["remote-stem"]["source"]["store_root"]
        assert "tok-abc" not in stored, (
            "the splice wrote the credential back into the manifest entry, which "
            f"is what is persisted to the artifact: {stored}"
        )

    async def test_an_uncredentialed_store_is_handed_over_unchanged(self, trainer):
        """The control. A splice that rewrote every root would pass the test
        above while breaking every public store."""
        trainer._tstate["manifest"] = {
            "remote-stem": self._remote(),
            "local-stem": {
                "state": bc.IMAGE_STATE_LOCAL,
                "path": "images/local-stem.tif",
            },
        }
        # A credential recorded for a DIFFERENT store must not be applied here.
        trainer._state["meta"]["ngff_credentials"] = {
            "https://other.invalid/zarr/": "tok-xyz"
        }
        out = await trainer.get_training_urls("ws/ds", "lbl", "sp", context=None)
        src = {r["stem"]: r for r in out["train"]}["remote-stem"]["image_source"]
        assert src["store_root"] == ROOT
        assert "/t/" not in src["store_root"]
