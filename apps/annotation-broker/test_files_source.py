"""Tests for the remote image-files source kind (``files``).

An image whose pixels are ordinary PNG, JPEG or TIFF files on a public server,
one file per channel. The broker reads each file's header at import and never
its pixels; the page fetches the files and stacks them as channels.

The runtime stubs and the in-memory artifact come from ``test_broker_ngff``, so
the import here goes through the same manifest write as an OME-Zarr import.
"""

from __future__ import annotations

import struct

import pytest

import broker_core as bc
from test_broker_ngff import bk, importer  # noqa: F401  (fixture)

ORIGIN = "https://bioimage.io"
BASE = "https://files.example/plate/"
CORS_OK = {"Access-Control-Allow-Origin": "*"}


# ---------------------------------------------------------------------------
# Synthetic headers
# ---------------------------------------------------------------------------


def tiff_bytes(
    width=1080,
    height=1080,
    bits=16,
    compression=5,
    samples=1,
    tiled=False,
    ifd_at=8,
    sample_format=1,
    big_endian=False,
    bits_per_sample=None,
    values_at=None,
):
    """A minimal classic TIFF with its first IFD at *ifd_at*, laid out the way
    real encoders do it: BitsPerSample and SampleFormat carry ONE value per
    sample, so for three samples (six bytes) they do not fit the entry and are
    stored at an offset (*values_at*, default just after the IFD). Only the
    header is real; every other byte is zero."""
    bo = ">" if big_endian else "<"
    per_bits = list(bits_per_sample or [bits] * samples)
    tags = [
        (256, [width]),
        (257, [height]),
        (258, per_bits),
        (259, [compression]),
        (277, [samples]),
        (339, [sample_format] * samples),
    ]
    if tiled:
        tags += [(322, [256]), (323, [256])]
    tags.sort()
    n = len(tags)
    ifd_len = 2 + 12 * n + 4
    out_at = values_at if values_at is not None else ifd_at + ifd_len
    entries, blob = b"", b""
    for tag, values in tags:
        packed = struct.pack(bo + "H" * len(values), *values)
        if len(packed) <= 4:
            field = packed + b"\x00" * (4 - len(packed))
        else:
            field = struct.pack(bo + "I", out_at + len(blob))
            blob += packed
        entries += struct.pack(bo + "HHI", tag, 3, len(values)) + field
    head = (b"MM" if big_endian else b"II") + struct.pack(bo + "HI", 42, ifd_at)
    data = bytearray(max(ifd_at + ifd_len, out_at + len(blob)))
    data[: len(head)] = head
    data[ifd_at : ifd_at + ifd_len] = (
        struct.pack(bo + "H", n) + entries + struct.pack(bo + "I", 0)
    )
    data[out_at : out_at + len(blob)] = blob
    return bytes(data)


def png_bytes(width=512, height=256, depth=8, colour=0):
    ihdr = struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr + b"\x00" * 4


def jpeg_bytes(width=640, height=480, samples=3):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(
        ">HBHHB", 8 + 3 * samples, 8, height, width, samples
    )
    sof += b"\x00" * (3 * samples)
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


class _Resp:
    def __init__(self, status, content=b"", headers=None):
        self.status_code = status
        self.content = content
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}


class RangeHttp:
    """Serves whole files by url, honouring a ``Range: bytes=a-b`` header."""

    def __init__(self, files, headers=CORS_OK, honour_range=True):
        self.files = files
        self.resp_headers = headers
        self.honour_range = honour_range
        self.requests = []

    async def get(self, url, headers=None):
        self.requests.append((url, dict(headers or {})))
        if url not in self.files:
            return _Resp(404)
        data = self.files[url]
        rng = (headers or {}).get("Range")
        hdrs = dict(self.resp_headers)
        hdrs["ETag"] = '"%d"' % len(data)
        if rng and self.honour_range:
            a, b = rng.split("=", 1)[1].split("-")
            return _Resp(206, data[int(a) : int(b) + 1], hdrs)
        return _Resp(200, data, hdrs)


def jump_files(n=5, **kw):
    names = ["DNA", "ER", "RNA", "AGP", "Mito"][:n]
    files = [
        {"url": f"{BASE}ch{i + 1}.tiff", "channel": c} for i, c in enumerate(names)
    ]
    data = {f["url"]: tiff_bytes(**kw) for f in files}
    return files, data


# ---------------------------------------------------------------------------
# Pure header parsing
# ---------------------------------------------------------------------------


class TestParseImageHeader:
    def test_tiff_little_endian(self):
        info = bc.parse_image_header(tiff_bytes())
        assert info == {
            "format": "tiff",
            "width": 1080,
            "height": 1080,
            "dtype": "uint16",
            "samples": 1,
            "compression": "lzw",
        }

    def test_tiff_big_endian_float(self):
        info = bc.parse_image_header(
            tiff_bytes(width=7, height=9, bits=32, sample_format=3, big_endian=True)
        )
        assert (info["width"], info["height"], info["dtype"]) == (7, 9, "float32")

    def test_tiff_ifd_beyond_the_buffer_asks_for_more(self):
        data = tiff_bytes(ifd_at=200000)
        with pytest.raises(bc.FileHeaderNeedsMore) as more:
            bc.parse_image_header(data[:65536])
        assert more.value.offset == 200000

    def test_tiled_tiff_is_marked(self):
        assert bc.parse_image_header(tiff_bytes(tiled=True))["tiled"] is True

    def test_png(self):
        info = bc.parse_image_header(png_bytes(depth=16, colour=0))
        assert info == {
            "format": "png",
            "width": 512,
            "height": 256,
            "dtype": "uint16",
            "samples": 1,
        }

    def test_rgb_png_has_three_samples(self):
        assert bc.parse_image_header(png_bytes(colour=2))["samples"] == 3

    def test_jpeg(self):
        info = bc.parse_image_header(jpeg_bytes())
        assert (info["format"], info["width"], info["height"], info["samples"]) == (
            "jpeg",
            640,
            480,
            3,
        )

    def test_other_bytes_are_refused(self):
        with pytest.raises(bc.NgffSourceError, match="Not a PNG, JPEG or TIFF"):
            bc.parse_image_header(b"GIF89a" + b"\x00" * 64)


class TestFileListRules:
    def test_query_string_is_refused(self):
        with pytest.raises(bc.NgffSourceError, match="credential"):
            bc.normalise_file_list([{"url": BASE + "a.tif?X-Amz-Signature=1"}])

    def test_path_token_is_refused(self):
        with pytest.raises(bc.NgffSourceError, match="path-form credential"):
            bc.normalise_file_list([{"url": "https://h/t/secret/a.tif"}])

    def test_http_is_refused(self):
        with pytest.raises(bc.NgffSourceError, match="https"):
            bc.normalise_file_list([{"url": "http://h/a.tif"}])

    def test_several_files_need_distinct_channel_names(self):
        with pytest.raises(bc.NgffSourceError, match="needs a name"):
            bc.normalise_file_list([{"url": BASE + "a"}, {"url": BASE + "b"}])
        with pytest.raises(bc.NgffSourceError, match="twice"):
            bc.normalise_file_list(
                [
                    {"url": BASE + "a", "channel": "DNA"},
                    {"url": BASE + "b", "channel": "DNA"},
                ]
            )

    def test_too_many_files(self):
        files = [{"url": f"{BASE}{i}", "channel": str(i)} for i in range(17)]
        with pytest.raises(bc.NgffSourceError, match="over the 16"):
            bc.normalise_file_list(files)

    def test_display_must_name_listed_channels(self):
        files = bc.normalise_file_list(jump_files()[0])
        assert bc.normalise_display(["DNA", "AGP", "Mito"], files) == [
            "DNA",
            "AGP",
            "Mito",
        ]
        with pytest.raises(bc.NgffSourceError, match="not one of"):
            bc.normalise_display(["Brightfield"], files)
        with pytest.raises(bc.NgffSourceError, match="one to three"):
            bc.normalise_display(["DNA", "ER", "RNA", "AGP"], files)


# ---------------------------------------------------------------------------
# The import, through the real manifest write
# ---------------------------------------------------------------------------


@pytest.fixture
def files_importer(importer):  # noqa: F811
    def use(data, **kw):
        importer._http = RangeHttp(data, **kw)
        return importer

    return use


class TestImportFilesImage:
    async def test_writes_a_files_entry_and_commits(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data)
        out = await broker.import_files_image("ws/ds", files, "A01_s1", context=None)
        assert out["state"] == "remote"
        assert (out["width"], out["height"], out["dtype"]) == (1080, 1080, "uint16")
        assert out["channels"] == ["DNA", "ER", "RNA", "AGP", "Mito"]
        assert "path" not in out
        src = out["source"]
        assert src["kind"] == "files" and src["format"] == "tiff"
        assert [f["url"] for f in src["files"]] == [f["url"] for f in files]
        assert src["compression"] == "lzw" and src["samples_per_file"] == 1
        stored = bc.parse_image_manifest(broker._state["manifest"])
        assert stored["A01_s1"]["source"]["kind"] == "files"
        assert broker._state["committed"] == 1

    async def test_reads_headers_only_and_sends_the_origin(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data)
        await broker.import_files_image("ws/ds", files, "s", context=None)
        for _url, headers in broker._http.requests:
            assert headers["Origin"] == ORIGIN
            a, b = headers["Range"].split("=")[1].split("-")
            assert int(b) - int(a) + 1 <= 65536

    async def test_no_cors_is_refused_and_writes_nothing(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data, headers={})
        with pytest.raises(bc.NgffSourceError, match="cross-origin"):
            await broker.import_files_image("ws/ds", files, "s", context=None)
        assert broker._state["manifest"] is None
        assert broker._state["committed"] == 0

    async def test_a_missing_file_is_refused(self, files_importer):
        files, data = jump_files()
        del data[files[2]["url"]]
        broker = files_importer(data)
        with pytest.raises(bc.NgffSourceError, match="HTTP 404"):
            await broker.import_files_image("ws/ds", files, "s", context=None)
        assert broker._state["manifest"] is None

    async def test_files_of_different_sizes_are_refused(self, files_importer):
        files, data = jump_files()
        data[files[3]["url"]] = tiff_bytes(width=1000)
        broker = files_importer(data)
        with pytest.raises(bc.NgffSourceError, match="width"):
            await broker.import_files_image("ws/ds", files, "s", context=None)

    async def test_an_undecodable_compression_is_refused(self, files_importer):
        files, data = jump_files(compression=34712)  # JPEG 2000
        broker = files_importer(data)
        with pytest.raises(bc.NgffSourceError, match="cannot decode"):
            await broker.import_files_image("ws/ds", files, "s", context=None)

    async def test_a_tiled_tiff_is_refused(self, files_importer):
        files, data = jump_files(n=1, tiled=True)
        broker = files_importer(data)
        with pytest.raises(bc.NgffSourceError, match="tiled TIFF"):
            await broker.import_files_image("ws/ds", files, "s", context=None)

    async def test_an_rgb_file_among_several_is_refused(self, files_importer):
        files = [
            {"url": BASE + "a.png", "channel": "a"},
            {"url": BASE + "b.png", "channel": "b"},
        ]
        data = {
            BASE + "a.png": png_bytes(colour=2),
            BASE + "b.png": png_bytes(colour=2),
        }
        broker = files_importer(data)
        with pytest.raises(bc.NgffSourceError, match="one channel"):
            await broker.import_files_image("ws/ds", files, "s", context=None)

    async def test_one_rgb_file_is_accepted_as_its_own_channels(self, files_importer):
        data = {BASE + "rgb.jpg": jpeg_bytes()}
        broker = files_importer(data)
        out = await broker.import_files_image(
            "ws/ds", [{"url": BASE + "rgb.jpg"}], "rgb", context=None
        )
        assert out["source"]["samples_per_file"] == 3
        assert "channels" not in out

    async def test_a_tiff_whose_directory_is_far_in_takes_a_second_read(
        self, files_importer
    ):
        url = BASE + "late.tif"
        broker = files_importer({url: tiff_bytes(ifd_at=300000)})
        out = await broker.import_files_image(
            "ws/ds", [{"url": url}], "late", context=None
        )
        assert out["width"] == 1080
        assert len(broker._http.requests) == 2

    async def test_a_server_that_ignores_range_still_works(self, files_importer):
        files, data = jump_files(n=2)
        broker = files_importer(data, honour_range=False)
        out = await broker.import_files_image("ws/ds", files, "s", context=None)
        assert out["width"] == 1080

    async def test_a_taken_stem_is_refused(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data)
        await broker.import_files_image("ws/ds", files, "s", context=None)
        with pytest.raises(ValueError, match="already an image"):
            await broker.import_files_image("ws/ds", files, "s", context=None)

    async def test_an_invalid_stem_is_refused(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data)
        with pytest.raises(ValueError, match="Invalid image name"):
            await broker.import_files_image("ws/ds", files, "../x", context=None)

    async def test_display_is_recorded(self, files_importer):
        files, data = jump_files()
        broker = files_importer(data)
        out = await broker.import_files_image(
            "ws/ds", files, "s", display=["DNA", "AGP", "Mito"], context=None
        )
        assert out["source"]["display"] == ["DNA", "AGP", "Mito"]

    async def test_content_hint_follows_the_files(self, files_importer):
        files, data = jump_files()
        a = await files_importer(data).import_files_image(
            "ws/ds", files, "a", context=None
        )
        data[files[0]["url"]] = tiff_bytes() + b"\x00"  # a different ETag
        b = await files_importer(data).import_files_image(
            "ws/ds", files, "b", context=None
        )
        assert a["source"]["content_hint"] != b["source"]["content_hint"]


# ---------------------------------------------------------------------------
# Reading it back
# ---------------------------------------------------------------------------


class TestServingAFilesImage:
    def _entry(self, **kw):
        files = bc.normalise_file_list(jump_files()[0])
        info = bc.parse_image_header(tiff_bytes())
        return bc.files_image_entry(files, info, content_hint="h", **kw)

    async def test_get_image_url_returns_the_exact_shape(
        self, importer, monkeypatch
    ):  # noqa: F811
        entry = self._entry()

        async def _image_entry(_artifact_id, _stem):
            return entry

        monkeypatch.setattr(importer, "_image_entry", _image_entry)
        out = await importer.get_image_url("ws/ds", "A01", context=None)
        assert out == {
            "stem": "A01",
            "kind": "files",
            "format": "tiff",
            "files": [
                {"url": f"{BASE}ch{i + 1}.tiff", "channel": c}
                for i, c in enumerate(["DNA", "ER", "RNA", "AGP", "Mito"])
            ],
            "width": 1080,
            "height": 1080,
            "dtype": "uint16",
            "channels": ["DNA", "ER", "RNA", "AGP", "Mito"],
            "samples_per_file": 1,
            "display": None,
        }

    def test_display_reaches_the_reader(self):
        out = bc.files_image_url("s", self._entry(display=["DNA", "AGP", "Mito"]))
        assert out["display"] == ["DNA", "AGP", "Mito"]

    def test_materialising_is_refused(self):
        with pytest.raises(ValueError, match="nothing to materialise"):
            bc.check_materialisable("s", self._entry())

    def test_training_reason_codes(self):
        assert bc.training_unsupported_reason(self._entry()) == "files_source"
        assert bc.training_unsupported_reason(bc.local_image_entry("a.tif")) is None
        no_layout = bc.remote_image_entry("https://x/zarr/", None, 10, 10)
        assert bc.training_unsupported_reason(no_layout) == "ngff_no_layout"
        with_layout = bc.remote_image_entry(
            "https://x/zarr/",
            None,
            10,
            10,
            layout={
                "dataset_paths": ["0"],
                "axis_roles": {"y": 0, "x": 1, "c": None},
                "level0_shape": [10, 10],
                "axes": ["y", "x"],
            },
        )
        assert bc.training_unsupported_reason(with_layout) is None

    def test_the_training_listing_and_the_flag_agree(self):
        entry = self._entry()
        assert bc.ngff_region_source(entry) is None
        assert bc.training_unsupported_reason(entry) is not None


# ---------------------------------------------------------------------------
# Multi-sample TIFFs, whose per-sample tags are stored out of line
# ---------------------------------------------------------------------------


class TestRgbTiff:
    def test_rgb_values_stored_at_an_offset_are_read_there(self):
        info = bc.parse_image_header(tiff_bytes(bits=8, samples=3, compression=1))
        assert (info["dtype"], info["samples"]) == ("uint8", 3)

    def test_rgb_values_beyond_the_buffer_ask_for_their_bytes(self):
        data = tiff_bytes(bits=8, samples=3, values_at=200000)
        with pytest.raises(bc.FileHeaderNeedsMore) as more:
            bc.parse_image_header(data[:65536])
        assert more.value.offset == 200000 and more.value.length >= 6

    def test_float_rgb_keeps_its_sample_format(self):
        info = bc.parse_image_header(tiff_bytes(bits=32, samples=3, sample_format=3))
        assert info["dtype"] == "float32"

    def test_samples_of_different_depths_are_refused(self):
        with pytest.raises(bc.NgffSourceError, match="different bit depths"):
            bc.parse_image_header(tiff_bytes(samples=3, bits_per_sample=[8, 8, 16]))

    @pytest.mark.parametrize("mode", ["RGB", "L", "I;16"])
    def test_real_pil_output(self, mode, tmp_path):
        Image = pytest.importorskip("PIL.Image")
        path = tmp_path / "x.tif"
        Image.new(mode, (80, 64)).save(path)
        info = bc.parse_image_header(path.read_bytes())
        expected = {"RGB": ("uint8", 3), "L": ("uint8", 1), "I;16": ("uint16", 1)}[mode]
        assert (info["width"], info["height"]) == (80, 64)
        assert (info["dtype"], info["samples"]) == expected

    async def test_one_rgb_tiff_imports_with_its_samples_as_channels(
        self, files_importer
    ):
        # Directory at the end AND the per-sample values elsewhere: three reads.
        url = BASE + "rgb.tif"
        data = tiff_bytes(
            bits=8, samples=3, compression=1, ifd_at=300000, values_at=150000
        )
        broker = files_importer({url: data})
        out = await broker.import_files_image(
            "ws/ds", [{"url": url}], "rgb", context=None
        )
        assert (out["dtype"], out["source"]["samples_per_file"]) == ("uint8", 3)
        assert len(broker._http.requests) == 3
