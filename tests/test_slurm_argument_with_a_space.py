"""An extra SLURM argument reaches sbatch as one argument, whatever its value holds."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from bioengine.cluster.slurm_workers import SlurmWorkers


def _as_sbatch_reads(line):
    """The arguments of one ``#SBATCH`` line, split as sbatch does it.

    Checked against sbatch 25.05 with ``--test-only -vv``: quotes group, a
    backslash takes the next character as it is, also inside single quotes, and
    ``#`` outside quotes starts a comment.
    """
    text = line[len("#SBATCH ") :]
    args, word, quote, i = [], None, "", 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            i += 1
            word = (word or "") + text[i]
        elif quote:
            if c == quote:
                quote = ""
            else:
                word += c
        elif c in "'\"":
            quote, word = c, word or ""
        elif c == "#":
            break
        elif c.isspace():
            if word is not None:
                args.append(word)
            word = None
        else:
            word = (word or "") + c
        i += 1
    return args if word is None else [*args, word]


def _directives(tmp_path, *further_slurm_args):
    workers = SlurmWorkers(
        ray_cluster=SimpleNamespace(address="10.0.0.1:6379"),
        worker_workspace_dir=str(tmp_path),
        image="worker.sif",
    )
    script = workers._create_sbatch_script(
        num_gpus=1,
        num_cpus=4,
        mem_in_gb_per_cpu=8,
        time_limit="1:00:00",
        further_slurm_args=list(further_slurm_args),
    )
    lines = [
        l for l in Path(script).read_text().splitlines() if l.startswith("#SBATCH ")
    ]
    Path(script).unlink()
    return lines[-len(further_slurm_args) :]


@pytest.mark.parametrize(
    "arg",
    [
        "--comment=a b",
        "--comment=it's here",
        '--comment=say "yes" now',
        "--comment=part #1",
        "--comment=C:\\data",
        '--comment=it\'s \\ all #1 "at once"',
    ],
)
def test_a_value_reaches_sbatch_as_one_argument(tmp_path, arg):
    line, last = _directives(tmp_path, arg, "--partition=gpu")
    assert _as_sbatch_reads(line) == [arg]
    assert last == "#SBATCH --partition=gpu"


def test_an_ordinary_argument_is_written_as_before(tmp_path):
    ordinary = [
        "--partition=gpu",
        "--gres=gpu:1",
        "--constraint=thin|fat",
        "--nodelist=node[001-004]",
        "-A",
    ]
    assert _directives(tmp_path, *ordinary) == [f"#SBATCH {a}" for a in ordinary]
