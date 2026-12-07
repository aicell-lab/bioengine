"""The GPU-churn brake's config switch, from the CLI flag down to the worker.

``test_slurm_gpu_churn_backoff.py`` proves that the brake, when disarmed,
changes no submit decision. That is only worth anything if the switch is
reachable and actually off on a site that did not ask for it, so this file
follows the value through every hand-off it makes:

    --enable-gpu-churn-brake  ->  "Ray Autoscaler Options"
                              ->  RayCluster(enable_gpu_churn_brake=...)
                              ->  ray_cluster_config["slurm"]
                              ->  SlurmWorkers(**that dict)

Each of those is a separate chance for the value to be dropped or renamed, and
a dropped value fails SILENTLY in the safe direction here -- the brake simply
stays off -- which is exactly the kind of fault no behavioural test notices.
"""

import inspect
import shutil
import sys
import tempfile

import pytest

from bioengine.cluster.ray_cluster import RayCluster
from bioengine.cluster.slurm_workers import SlurmWorkers
from bioengine.worker.__main__ import create_parser, get_args_by_group

AUTOSCALER_GROUP = "Ray Autoscaler Options"
SWITCH = "enable_gpu_churn_brake"


@pytest.fixture
def short_tmp_dir():
    """A temp dir short enough for the plasma store's 107-byte path limit.

    pytest's own ``tmp_path`` encodes the test name and the xdist worker id,
    which already overruns that limit on this repo's suite: ``RayCluster``
    refuses before it assembles any config, and that refusal has nothing to
    do with what these cases are about.
    """
    path = tempfile.mkdtemp(prefix="bgcb")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _autoscaler_options(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["bioengine-worker", *argv])
    return get_args_by_group(create_parser())[AUTOSCALER_GROUP]


def test_the_cli_flag_exists_and_is_off_unless_asked_for(monkeypatch):
    """No flag means no brake. This is the state every site is expected to run.

    ``get_args_by_group`` drops keys whose value is ``None``, so a flag declared
    with ``default=None`` would vanish from the group entirely and the switch
    would never be mentioned to ``RayCluster`` at all. ``store_true`` defaults
    to ``False``, so the key is present and explicitly off -- asserted here,
    because "absent" and "off" would behave identically today and stop doing so
    the moment anything downstream grows a different default.
    """
    options = _autoscaler_options(monkeypatch, ["--mode", "slurm"])

    assert SWITCH in options, (
        f"{SWITCH!r} is not in {AUTOSCALER_GROUP!r}: "
        f"{sorted(options)}. The flag is declared somewhere the autoscaler "
        "config is not built from, so nothing downstream can ever see it"
    )
    assert (
        options[SWITCH] is False
    ), f"the GPU-churn brake is ARMED without anyone asking: {options[SWITCH]!r}"


def test_the_cli_flag_arms_the_brake_when_a_site_asks(monkeypatch):
    """The opposite arm. Without this, the test above passes on a dead flag."""
    options = _autoscaler_options(
        monkeypatch, ["--mode", "slurm", "--enable-gpu-churn-brake"]
    )

    assert options[SWITCH] is True, (
        "--enable-gpu-churn-brake did not arm the brake, so the flag is parsed "
        "and then discarded"
    )


@pytest.mark.parametrize("armed", [False, True])
def test_the_switch_reaches_the_slurm_worker_config(monkeypatch, short_tmp_dir, armed):
    """``RayCluster`` must pass the value on, not merely accept it.

    SLURM availability is faked: this is about the config hand-off, and a test
    that needed a scheduler would simply not run anywhere it matters.
    """
    monkeypatch.setattr(RayCluster, "_check_slurm_available", lambda self: None)

    cluster = RayCluster(
        mode="slurm",
        worker_workspace_dir=short_tmp_dir,
        ray_temp_dir=f"{short_tmp_dir}/ray",
        enable_gpu_churn_brake=armed,
    )

    slurm_config = cluster.ray_cluster_config["slurm"]
    assert SWITCH in slurm_config, (
        f"RayCluster accepted {SWITCH!r} and then dropped it: "
        f"{sorted(slurm_config)}"
    )
    assert slurm_config[SWITCH] is armed, (
        f"asked for {armed!r}, the SLURM worker will be built with "
        f"{slurm_config[SWITCH]!r}"
    )


def test_the_slurm_worker_accepts_every_key_the_cluster_sends_it(
    monkeypatch, short_tmp_dir
):
    """``SlurmWorkers(ray_cluster=self, **config["slurm"])`` -- so a renamed
    parameter is a ``TypeError`` at the first scale-up, not at import.

    Checked for the whole dict rather than for the switch alone: the switch is
    simply the newest key, and the failure mode is shared by all of them.
    """
    monkeypatch.setattr(RayCluster, "_check_slurm_available", lambda self: None)
    cluster = RayCluster(
        mode="slurm",
        worker_workspace_dir=short_tmp_dir,
        ray_temp_dir=f"{short_tmp_dir}/ray",
    )

    accepted = set(inspect.signature(SlurmWorkers.__init__).parameters)
    sent = set(cluster.ray_cluster_config["slurm"])
    unknown = sent - accepted

    assert not unknown, (
        "RayCluster sends SlurmWorkers keys it does not accept, so the first "
        f"scale-up raises TypeError: {sorted(unknown)}"
    )
    assert SWITCH in accepted, (
        f"SlurmWorkers has no {SWITCH!r} parameter, so the brake cannot be "
        "switched off from configuration at all"
    )
