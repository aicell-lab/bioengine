"""What leaves the computer without anybody asking for it: Ray's reports, and the question
for the region of the computer."""

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import bioengine.worker.worker as worker_module
from bioengine.cli.worker import _passthrough_env
from bioengine.cluster.ray_cluster import RayCluster
from bioengine.worker.__main__ import get_args_by_group, create_parser
from bioengine.worker.worker import BioEngineWorker
from tests import test_incomplete_ray_lists as other_lists

NOWHERE = {"region": None, "country_name": None, "latitude": None, "longitude": None}


@pytest.mark.parametrize("of_the_site, reports", [(None, "0"), ("1", "1"), ("0", "0")])
def test_ray_sends_no_reports_unless_the_site_wants_them(
    monkeypatch, of_the_site, reports
):
    monkeypatch.setenv("RAY_RUNTIME_ENV_PIP_CACHE_SIZE_GB", "30")
    for name in ("RAY_USAGE_STATS_ENABLED", "RAY_USAGE_STATS_REPORT_URL"):
        monkeypatch.setenv(name, "x")  # Put back at the end.
        monkeypatch.delenv(name)
    if of_the_site is not None:
        monkeypatch.setenv("RAY_USAGE_STATS_ENABLED", of_the_site)
    with tempfile.TemporaryDirectory(dir="/tmp") as short:  # Ray needs a short path.
        RayCluster(mode="single-machine", ray_temp_dir=short, head_num_cpus=1)
    assert os.environ["RAY_USAGE_STATS_ENABLED"] == reports
    from ray._common.usage import usage_lib

    assert usage_lib.usage_stats_enabled() == (reports == "1")
    # Switched off, Ray sends one empty report all the same.
    leaves = usage_lib._usage_stats_report_url() == "https://usage-stats.ray.io/"
    assert leaves == (reports == "1")


@pytest.mark.parametrize("flags, asks", [([], True), (["--no-location-lookup"], False)])
def test_the_option(flags, asks):
    groups = get_args_by_group(create_parser(), ["--mode", "single-machine", *flags])
    assert groups["Core Options"]["location_lookup"] is asks


@pytest.mark.asyncio
@pytest.mark.parametrize("asks", [True, False])
async def test_the_worker_asks_for_the_region_only_if_it_may(monkeypatch, asks):
    lookup = AsyncMock(return_value={"country_name": "Sweden", "latitude": 1.0})
    monkeypatch.setattr(worker_module, "fetch_geolocation", lookup)
    worker = SimpleNamespace(
        location_lookup=asks, geo_location=dict(NOWHERE), logger=MagicMock()
    )
    await BioEngineWorker._fetch_geo_location(worker)
    assert lookup.await_count == asks
    assert worker.geo_location["country_name"] == ("Sweden" if asks else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("asks", [True, False])
async def test_the_head_is_asked_until_it_knows_and_only_if_it_may(asks):
    answers = [{"country_name": None}, {"country_name": "Sweden"}]
    remote = AsyncMock(side_effect=answers)
    cluster = SimpleNamespace(
        location_lookup=asks,
        head_geo_location=None,
        proxy_actor_handle=SimpleNamespace(
            get_geo_location=SimpleNamespace(remote=remote)
        ),
        logger=MagicMock(),
    )
    for _ in range(4):
        await RayCluster._look_up_head_location(cluster, 10)
    assert remote.await_count == (2 if asks else 0)


@pytest.mark.parametrize("asks", [True, False])
def test_the_cluster_is_told(tmp_path, monkeypatch, asks):
    class Told(Exception):
        pass

    def cluster(**config):
        raise Told(config["location_lookup"])

    monkeypatch.setattr(worker_module, "RayCluster", cluster)
    with pytest.raises(Told) as told:
        BioEngineWorker(
            mode="external-cluster",
            token="x",
            workspace_dir=tmp_path,
            location_lookup=asks,
        )
    assert told.value.args == (asks,)


@pytest.mark.parametrize("of_the_site", [None, "1"])
def test_our_launcher_hands_on_what_the_site_says(monkeypatch, of_the_site):
    monkeypatch.delenv("RAY_USAGE_STATS_ENABLED", raising=False)
    if of_the_site:
        monkeypatch.setenv("RAY_USAGE_STATS_ENABLED", of_the_site)
    given = _passthrough_env("token", None)
    assert given.get("RAY_USAGE_STATS_ENABLED") == of_the_site


@pytest.mark.asyncio
async def test_each_round_of_the_monitor_looks_for_the_head():
    cluster = other_lists._cluster()
    cluster._look_up_head_location = AsyncMock()
    await cluster.monitor_cluster()
    assert cluster._look_up_head_location.await_count == 1
