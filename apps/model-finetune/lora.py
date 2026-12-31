"""LoRA for Cellpose-SAM: small added weights are trained instead of all weights.

The setting is ONE and it is fixed. It was compared with training all weights on 14 image
sets with 3 annotated images and on 11 with 1 and with 10, about 500 steps each: the same
accuracy on average, less certain with 10 images; half the GPU memory in the training
itself; and 22 MB instead of 1.2 GB for what was learned. At three
times this learning rate two of three trainings on one set ended with a model that finds
nothing, so no other rate can be asked for.

Both linear layers of the attention in every block get ``W x + B (A x)``: A begins random,
B at zero, so the training begins with the untouched model. The output layers
(``encoder.neck`` and ``out``) are trained in full. Everything else is frozen.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict

import torch
from torch import nn

from training import LORA_FILE, LORA_RANK

RANK = LORA_RANK
#: The file with only what was learned, beside the checkpoint of the session.
SMALL_FILE = LORA_FILE
#: Written into it, so that a reader knows what to add it to.
FORMAT = "cellpose-sam-lora-1"


def start_of(params: Dict[str, Any], path: str) -> Dict[str, Any]:
    """What the small weights have to be added to: the checksum of the file the run began
    from, and a name for it. Added to any other weights they give another model, and no
    error says so."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            digest.update(part)
    if params.get("resume_session_id"):
        name = f"the training {params['resume_session_id']}"
    elif params.get("pool_provenance"):
        came = params["pool_provenance"]
        name = f"{came.get('pool_artifact_id')} {came.get('community_version')}"
    elif params.get("checkpoint_path"):
        name = "a checkpoint that was given to the training"
    else:
        name = "Cellpose-SAM (cpsam_v2)"
    return {"name": name, "sha256": digest.hexdigest()}


class Added(nn.Module):
    """A linear layer with the small weights beside it."""

    def __init__(self, linear: nn.Linear, rank: int, generator: torch.Generator):
        super().__init__()
        self.linear = linear
        a = torch.empty(rank, linear.in_features)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.A = nn.Parameter(a.to(linear.weight))
        self.B = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.A.to(x.dtype).T) @ self.B.to(x.dtype).T

    @torch.no_grad()
    def merged(self) -> torch.Tensor:
        return self.linear.weight + (self.B @ self.A).to(self.linear.weight)


def _attention(net: Any):
    for i, block in enumerate(net.encoder.blocks):
        for name in ("qkv", "proj"):
            yield f"encoder.blocks.{i}.attn.{name}", block.attn, name


def add_to(net: Any, seed: int = 0) -> int:
    """Freezes *net* except for the output layers and adds the small weights. Returns how
    many numbers are trained."""
    for p in net.parameters():
        p.requires_grad_(False)
    for part in (net.encoder.neck, net.out):
        for p in part.parameters():
            p.requires_grad_(True)
    # The graded trainings began from these numbers.
    generator = torch.Generator().manual_seed(1000 + int(seed or 0))
    for _, attention, name in list(_attention(net)):
        layer = Added(getattr(attention, name), RANK, generator)
        setattr(attention, name, layer)
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def ordinary_state(net: Any) -> Dict[str, torch.Tensor]:
    """The weights as an ordinary Cellpose file holds them: the small ones are added in,
    and every name is as before, in the order as before."""
    layers = {
        path: getattr(attention, name) for path, attention, name in _attention(net)
    }
    state = {}
    for key, value in net.state_dict().items():
        path, _, last = key.rpartition(".")
        if path in layers:  # A and B
            continue
        layer = path.removesuffix(".linear")
        if layer != path and layer in layers:
            key = f"{layer}.{last}"
            if last == "weight":
                value = layers[layer].merged()
        state[key] = value
    return state


def small_state(net: Any) -> Dict[str, torch.Tensor]:
    """Only what was learned."""
    state = {
        name: p.detach().cpu().clone()
        for name, p in net.named_parameters()
        if p.requires_grad
    }
    state["diam_labels"] = net.diam_labels.detach().cpu().clone()
    return state


def save_both(net: Any, small_path: str, start: Dict[str, Any]) -> None:
    """Makes ``net.save_model(path)``, which Cellpose's training calls at its end, write an
    ordinary Cellpose file there and the small one to *small_path*."""

    def save_model(path: str) -> None:
        torch.save(ordinary_state(net), path)
        torch.save(
            dict(
                format=FORMAT, rank=RANK, trained_from=start, weights=small_state(net)
            ),
            small_path,
        )

    net.save_model = save_model


@torch.no_grad()
def take_in(net: Any) -> None:
    """The small weights become part of the ordinary layers, in place. *net* is a plain
    Cellpose net again and gives the results of the saved file."""
    for _, attention, name in list(_attention(net)):
        layer = getattr(attention, name)
        layer.linear.weight.copy_(layer.merged())
        setattr(attention, name, layer.linear)
    net.__dict__.pop("save_model", None)
