"""PlantSeg's 3D cell segmentation: boundary map with a 3D U-Net, then cells from it.

The network, its normalisation, the patch-wise prediction, the augmentation and the
loss are PlantSeg's own code, installed by pip from a pinned commit. The watershed and
the clustering come from python-elf, which PlantSeg uses too. The conda release of
PlantSeg pairs elf with nifty and vigra, which pip cannot install; the elf release
pinned here runs on bioimage-cpp instead.

Only files BELOW ``plantseg.functionals.prediction`` are imported. The packages
themselves import PlantSeg's desktop viewer.

Volumes are ``(Z, Y, X)``. Heavy imports stay inside the functions, so the module can be
read by a process that has none of them.
"""

import hashlib
import itertools
import math
import os
import random
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Shape = Tuple[int, int, int]

_ZOO = "https://hypha.aicell.io/bioimage-io/artifacts/"

#: The published PlantSeg networks offered as starting points, and the same network
#: with random weights. Each is the same file in the BioImage.IO model zoo and on Zenodo,
#: which refuses some requests from clusters. ``resolution`` is the voxel size (um, ZYX) each was trained at.
MODELS: Dict[str, Dict[str, Any]] = {
    "plantseg-confocal-3d": {
        "urls": (
            _ZOO + "passionate-t-rex/files/"
            "unet3d-arabidopsis-ovules-confocal-ds2x.pytorch",
            "https://zenodo.org/record/7805434/files/"
            "unet3d-arabidopsis-ovules-confocal-ds2x.pytorch",
        ),
        "sha256": "0f11cbd0608d12ef161892586408c6ec1a074f1f27ea6afef9d1ceece3dd3c1f",
        "resolution": (0.235, 0.150, 0.150),
        "trained_on": "confocal images of Arabidopsis ovules",
    },
    "plantseg-lightsheet-3d": {
        "urls": (
            _ZOO + "thoughtful-turtle/files/"
            "unet3d-lateral-root-lightsheet-ds1x.pytorch",
            "https://zenodo.org/record/7765026/files/"
            "unet3d-lateral-root-lightsheet-ds1x.pytorch",
        ),
        "sha256": "b8acbc7a6125bc5fc9109ca5126511e04d78dfebf6f983a8bf7f591ccdcb18a0",
        "resolution": (0.25, 0.1625, 0.1625),
        "trained_on": "light-sheet images of Arabidopsis lateral root primordia",
    },
    "plantseg-scratch-3d": {
        "urls": (),
        "sha256": None,
        "resolution": None,
        "trained_on": None,
    },
}

#: PlantSeg's recommended patch, and the halo its predictions are cropped by.
PATCH: Shape = (80, 160, 160)
HALO: Shape = (8, 16, 16)
#: Three poolings: every side of a patch has to be a multiple of this.
PATCH_MULTIPLE = 8
#: PlantSeg's reader refuses a patch below this.
MIN_PATCH: Shape = (8, 64, 64)
F_MAPS = (32, 64, 128, 256)
CLUSTERING = ("gasp", "multicut", "mutex_ws")


class NotAVolume(ValueError):
    """The array is not a single-channel 3D volume, or its labels do not fit it."""


def as_volume(array: Any, what: str = "volume") -> np.ndarray:
    """*array* as ``(Z, Y, X)``. Refuses what it would have to guess about: a colour
    image also has three axes."""
    a = np.asarray(array)
    while a.ndim > 3 and 1 in (a.shape[0], a.shape[-1]):
        a = a[0] if a.shape[0] == 1 else a[..., 0]
    if a.ndim != 3:
        raise NotAVolume(
            f"{what} has shape {a.shape}; expected one channel with axes (Z, Y, X)"
        )
    if any(side < least for side, least in zip(a.shape, MIN_PATCH)):
        raise NotAVolume(
            f"{what} has shape {a.shape}; it needs at least {MIN_PATCH} voxels (Z, Y, "
            "X). A 2D image or a colour image is not a volume"
        )
    return a


def fit_patch(shape: Sequence[int], patch: Sequence[int] = PATCH) -> Shape:
    """The largest patch, up to *patch*, that fits in *shape* and the network's
    poolings."""
    out = []
    for side, wanted, least in zip(shape, patch, MIN_PATCH):
        n = min(int(side), int(wanted)) // PATCH_MULTIPLE * PATCH_MULTIPLE
        if n < least:
            raise NotAVolume(
                f"a patch of {tuple(patch)} in a volume of shape {tuple(shape)} is "
                f"smaller than {MIN_PATCH}, the least PlantSeg accepts"
            )
        out.append(n)
    return tuple(out)


def published_weights(model_type: str, folder: Optional[Path] = None) -> Optional[str]:
    """The file with PlantSeg's published weights for *model_type*, downloaded once and
    checked against the pinned sha256. None for the network with random weights."""
    import httpx

    spec = MODELS[model_type]
    if not spec["urls"]:
        return None
    folder = folder or Path.home() / ".bioengine" / "plantseg_weights"
    path = folder / f"{model_type}.pytorch"

    def good(file: Path) -> bool:
        return hashlib.sha256(file.read_bytes()).hexdigest() == spec["sha256"]

    if path.is_file() and good(path):
        return str(path)
    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    problems = []
    urls = []
    for url in spec["urls"]:
        # The zoo's server points straight to its store when asked to, and then does not
        # carry the file itself. Not every site reaches that store.
        urls += [f"{url}?use_proxy=false", url] if url.startswith(_ZOO) else [url]
    try:
        for url in urls:
            host = url.split("/")[2]
            try:
                with httpx.stream(
                    "GET",
                    url,
                    follow_redirects=True,
                    timeout=120.0,
                    # Else the server packs the file, for nothing.
                    headers={"Accept-Encoding": "identity"},
                ) as response:
                    response.raise_for_status()
                    with open(partial, "wb") as f:
                        for chunk in response.iter_bytes(1 << 20):
                            f.write(chunk)
            except httpx.HTTPError as e:
                # Not the text of the error: it can hold a signed link to the store.
                answer = getattr(e, "response", None)
                problems.append(
                    f"{host}: "
                    + (
                        f"HTTP {answer.status_code}"
                        if answer is not None
                        else type(e).__name__
                    )
                )
                continue
            if good(partial):
                partial.replace(path)
                return str(path)
            problems.append(f"{host}: the file does not have the expected checksum")
    finally:
        partial.unlink(missing_ok=True)
    raise RuntimeError(
        f"the published weights of {model_type} could not be fetched: "
        + "; ".join(problems)
    )


#: PlantSeg trains on patches of which more than this share is labelled (not 0).
MIN_LABELLED = 0.1


def _starts(side: int, patch: int) -> range:
    """Where PlantSeg's reader puts patches along one side: every half patch, and one
    at the end."""
    starts = list(range(0, side - patch + 1, patch // 2))
    if starts[-1] + patch < side:
        starts.append(side - patch)
    return starts


def count_patches(label: np.ndarray, patch: Sequence[int]) -> Tuple[int, int]:
    """``(used, all)`` patches of a volume: PlantSeg leaves out a patch with too little
    in it."""
    # Patch by patch: a table of sums would need many times the memory of the volume.
    least = MIN_LABELLED * float(np.prod(patch))
    corners = list(
        itertools.product(*(_starts(s, p) for s, p in zip(label.shape, patch)))
    )
    used = sum(
        np.count_nonzero(label[tuple(slice(c, c + p) for c, p in zip(at, patch))])
        > least
        for at in corners
    )
    return int(used), len(corners)


#: Peak GPU memory of a training step at batch 1, in MB, by patch. Measured.
_MEMORY_MB = {
    (32, 64, 64): 656,
    (48, 96, 96): 1726,
    (64, 128, 128): 3988,
    (80, 160, 160): 7672,
}


def training_memory_mb(patch: Optional[Sequence[int]], batch_size: int = 1) -> int:
    """GPU memory a card needs to train with *patch*, 600 MB for the driver included.
    Between the measured patches it goes with their number of voxels."""
    voxels = float(np.prod(patch or PATCH)) * batch_size
    known = sorted((float(np.prod(p)), mb) for p, mb in _MEMORY_MB.items())
    if voxels > known[-1][0]:
        need = known[-1][1] * voxels / known[-1][0]
    else:
        need = float(np.interp(voxels, *zip(*known)))
    return int(math.ceil(need)) + 600


def largest_patch(total_mb: int) -> Optional[Shape]:
    """The largest measured patch a card of *total_mb* can train with."""
    fits = [p for p in _MEMORY_MB if training_memory_mb(p) <= total_mb]
    return max(fits, key=lambda p: np.prod(p)) if fits else None


def _plantseg() -> types.SimpleNamespace:
    """PlantSeg's modules, without the packages that import its desktop viewer."""
    import plantseg

    for name in ("plantseg.functionals", "plantseg.functionals.prediction"):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(Path(plantseg.__path__[0], *name.split(".")[1:]))]
            sys.modules[name] = package
    from plantseg.functionals.prediction.utils.array_dataset import ArrayDataset
    from plantseg.functionals.prediction.utils.array_predictor import ArrayPredictor
    from plantseg.functionals.prediction.utils.slice_builder import SliceBuilder
    from plantseg.functionals.training import augs
    from plantseg.functionals.training.h5dataset import HDF5Dataset
    from plantseg.functionals.training.losses import DiceLoss
    from plantseg.functionals.training.model import UNet3D

    return types.SimpleNamespace(
        ArrayDataset=ArrayDataset,
        ArrayPredictor=ArrayPredictor,
        SliceBuilder=SliceBuilder,
        augs=augs,
        HDF5Dataset=HDF5Dataset,
        DiceLoss=DiceLoss,
        UNet3D=UNet3D,
    )


def build_network(weights: Any = None):
    """PlantSeg's 3D U-Net, with the weights in the file *weights* or random ones."""
    import torch

    net = _plantseg().UNet3D(
        in_channels=1, out_channels=1, f_maps=list(F_MAPS), final_sigmoid=True
    )
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("model_state_dict", state))
    return net


def predict_boundaries(
    net, volume: Any, device: str = "cpu", patch: Sequence[int] = PATCH
) -> np.ndarray:
    """The boundary probability of every voxel, as PlantSeg computes it."""
    ps = _plantseg()
    raw = as_volume(volume).astype("float32")
    patch = fit_patch(raw.shape, patch)
    halo = tuple(h if p < s else 0 for h, p, s in zip(HALO, patch, raw.shape))
    stride = [max(int(p * 0.75), 1) for p in patch]  # PlantSeg's overlap
    data = ps.ArrayDataset(
        raw,
        ps.SliceBuilder(raw, None, patch_shape=patch, stride_shape=stride),
        ps.augs.get_test_augmentations(raw),
        halo_shape=halo,
        multichannel=False,
        verbose_logging=False,
    )
    predictor = ps.ArrayPredictor(
        model=net,
        in_channels=1,
        out_channels=1,
        device=device,
        patch=patch,
        patch_halo=halo,
        single_batch_mode=True,
        headless=False,
        verbose_logging=False,
        disable_tqdm=True,
    )
    return np.squeeze(np.asarray(predictor(data)), axis=0).astype("float32")


def _seeds(distance: np.ndarray) -> np.ndarray:
    """Labelled local maxima of *distance*, each compared with its SIX face neighbours.

    elf compares with all 26 since it moved to bioimage-cpp. It then finds about half
    as many seeds in 3D as the elf in PlantSeg's release, which uses vigra's rule.
    """
    import bioimage_cpp as bic
    from scipy.ndimage import generate_binary_structure, label, maximum_filter

    faces = generate_binary_structure(3, 1)
    top = distance >= maximum_filter(distance, footprint=faces, mode="nearest")
    plateaus, n = label(top, structure=faces)
    # A plateau counts only when no voxel beside it is as high.
    beside = maximum_filter(
        np.where(top, -np.inf, distance), footprint=faces, mode="nearest"
    )
    keep = np.ones(n + 1, bool)
    keep[np.unique(plateaus[top & (beside >= distance)])] = False
    keep[0] = False
    return bic.segmentation.label(
        keep[plateaus].astype("uint8"), background=0, connectivity=1
    )


def superpixels(boundaries: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """PlantSeg's 3D distance-transform watershed with its default settings."""
    import bioimage_cpp as bic
    from elf.segmentation.watershed import watershed

    p = boundaries.astype("float32")
    distance = bic.distance.distance_transform((p <= threshold).astype("uint8"))
    distance = bic.filters.gaussian_smoothing(distance.astype("float32"), 1.0)
    height = bic.filters.gaussian_smoothing(p, 2.0)
    return watershed(height, _seeds(distance), size_filter=100)[0].astype("uint64")


def segment(
    boundaries: np.ndarray,
    method: str = "gasp",
    beta: float = 0.5,
    min_size: int = 100,
    threshold: float = 0.5,
) -> np.ndarray:
    """Cells from a boundary map, with PlantSeg's clustering *method*. A higher *beta*
    splits more. Every voxel belongs to a cell: PlantSeg has no background class."""
    from elf.segmentation import (
        GaspFromAffinities,
        compute_boundary_mean_and_length,
        compute_rag,
    )
    from elf.segmentation.features import project_node_labels_to_pixels
    from elf.segmentation.multicut import (
        multicut_kernighan_lin,
        transform_probabilities_to_costs,
    )
    from elf.segmentation.watershed import apply_size_filter

    if method not in CLUSTERING:
        raise ValueError(f"method must be one of {CLUSTERING}, got {method!r}")
    p = boundaries.astype("float32")
    regions = superpixels(p, threshold)
    if len(np.unique(regions)) < 2:
        return regions.astype("uint32")
    if method == "multicut":
        regions = regions.astype("uint32")
        rag = compute_rag(regions)
        mean, size = compute_boundary_mean_and_length(rag, regions, p).T[:2]
        costs = transform_probabilities_to_costs(mean, edge_sizes=size, beta=beta)
        nodes = multicut_kernighan_lin(rag, costs)
        cells = project_node_labels_to_pixels(rag, regions, nodes)
    else:
        gasp = GaspFromAffinities(
            [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
            superpixel_generator=lambda *_, **__: regions,
            run_GASP_kwargs={
                "linkage_criteria": (
                    "average" if method == "gasp" else "mutex_watershed"
                ),
                "add_cannot_link_constraints": False,
                "use_efficient_implementations": False,
            },
            n_threads=4,
            beta_bias=beta,
        )
        cells, _ = gasp(1 - np.stack([p] * 3))
    # elf reads label 0 as "to be filled" when it filters by size.
    cells = np.unique(cells, return_inverse=True)[1].reshape(p.shape) + 1
    if min_size > 0:
        cells, _ = apply_size_filter(cells.astype("uint32"), p, min_size)
    return cells.astype("uint32")


def _varied(seed: int):
    """PlantSeg's augmenter with every random choice tied to *seed*. As it comes, it
    draws its noise from the clock, so no training could be repeated."""
    augs = _plantseg().augs

    class Seeded(augs.Augmenter):
        def __init__(self):
            self.seed = seed

        def raw_transform(self, stats):
            transform = super().raw_transform(stats)
            for i, step in enumerate(transform.transforms):
                if type(step).__name__.startswith("Additive"):
                    step.random_state = np.random.RandomState(seed + i)
            return transform

    return Seeded()


class _Unchanged:
    """PlantSeg's augmenter for a check set: no random change, so that two checks of
    the same weights give the same number."""

    def raw_transform(self, stats):
        a = _plantseg().augs
        return a.Compose(
            [a.Standardize(stats["mean"], stats["std"]), a.ToTensor(expand_dims=True)]
        )

    def label_transform(self):
        a = _plantseg().augs
        return a.Compose([a.StandardLabelToBoundary(), a.ToTensor(expand_dims=False)])


def _hdf5(path: Any) -> str:
    """*path* as the HDF5 file PlantSeg's reader needs; an ``.npz`` is converted once,
    beside itself."""
    path = Path(path)
    if path.suffix != ".npz":
        return str(path)
    import h5py

    out = path.with_suffix(".h5")
    if not out.exists():
        partial = path.with_suffix(".h5.partial")
        with np.load(path) as data, h5py.File(partial, "w") as f:
            f.create_dataset("raw", data=data["raw"])
            f.create_dataset("label", data=data["label"])
            if "brightness" in data:
                f.attrs["brightness"] = data["brightness"]
        partial.replace(out)
    return str(out)


def _scaled_as_stated(augmenter, path: str):
    """*augmenter*, scaling the brightness by the mean and deviation stated in the file.
    PlantSeg takes those of the training volume itself, which for a box cut from a
    larger volume are not those a segmentation of the larger volume uses."""
    import h5py

    with h5py.File(path, "r") as f:
        stated = f.attrs.get("brightness")
    if stated is None:
        return augmenter
    own = augmenter.raw_transform
    mean, std = (float(x) for x in stated)
    augmenter.raw_transform = lambda stats: own({**stats, "mean": mean, "std": std})
    return augmenter


def _patches(
    files: Sequence[Any], patch: Shape, augment: bool, seed: int = 0
) -> List[Any]:
    ps = _plantseg()
    reader = ps.HDF5Dataset.__init__.__globals__
    rule = reader["FilterSliceBuilder"]

    def exact(*args, **kwargs):
        # PlantSeg lets one in a hundred of the left-out patches through, by chance.
        return rule(*args, threshold=MIN_LABELLED, slack_acceptance=0.0, **kwargs)

    reader["FilterSliceBuilder"] = exact
    try:
        return [
            # Each volume its own sequence of changes.
            ps.HDF5Dataset(
                f,
                _scaled_as_stated(
                    _varied(1000 * seed + i) if augment else _Unchanged(), f
                ),
                patch,
            )
            for i, f in enumerate(map(_hdf5, files))
        ]
    finally:
        reader["FilterSliceBuilder"] = rule


def train(
    net,
    train_files: Sequence[Any],
    val_files: Sequence[Any],
    checkpoint: Path,
    n_epochs: int,
    iterations_per_epoch: Optional[int] = None,
    learning_rate: float = 1e-4,
    patch: Sequence[int] = PATCH,
    batch_size: int = 1,
    device: str = "cuda",
    seed: int = 0,
    on_epoch: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train *net* on HDF5 or ``.npz`` files with ``raw`` and ``label``, PlantSeg's recipe: Dice
    loss on the boundaries of the labels, Adam, its augmentation.

    An epoch is one pass over the patches unless *iterations_per_epoch* says
    otherwise. After each one the network is checked on *val_files*, always on the same
    patches. *checkpoint* gets the weights with the lowest loss there; without
    *val_files*, the last ones. The weights at the start count as well: a run that only
    makes the network worse says so with ``best_epoch`` 0.
    """
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    if n_epochs < 1:
        raise ValueError("n_epochs must be at least 1")
    ps = _plantseg()
    torch.manual_seed(seed)
    random.seed(seed)  # PlantSeg's blur draws from here
    # No worker processes: each would start every epoch from the same random state.
    data = ConcatDataset(_patches(train_files, tuple(patch), augment=True, seed=seed))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    checks = (
        DataLoader(ConcatDataset(_patches(val_files, tuple(patch), augment=False)))
        if val_files
        else None
    )
    steps = iterations_per_epoch or len(loader)
    net = net.to(device)
    loss_of = ps.DiceLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-5)

    def save() -> None:
        partial = checkpoint.with_name(checkpoint.name + ".partial")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, partial)
        partial.replace(checkpoint)

    def check() -> Optional[float]:
        if checks is None:
            return None
        # In training mode, on purpose: the loss applies the sigmoid itself. In
        # evaluation mode the network has applied it already, and the loss of a
        # network that improves can then rise. Nothing else depends on the mode.
        with torch.no_grad():
            losses = [
                float(loss_of(net(raw.to(device)), target.to(device)))
                for raw, target in checks
            ]
        return float(np.mean(losses))

    def batches():
        while True:
            yield from loader

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    net.train()
    start = best = check()
    best_epoch = 0
    save()
    history: List[Dict[str, Any]] = []
    source = batches()
    for epoch in range(1, n_epochs + 1):
        losses = []
        for _ in range(steps):
            raw, target = next(source)
            loss = loss_of(net(raw.to(device)), target.to(device))
            losses.append(float(loss))
            if not math.isfinite(losses[-1]):
                raise RuntimeError(
                    f"the training loss is {losses[-1]} in epoch {epoch}"
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val = check()
        history.append(
            {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val}
        )
        if val is None or val < best:
            best, best_epoch = val, epoch
            save()
        if on_epoch is not None:
            on_epoch(history[-1])
    return {
        "history": history,
        "start_val_loss": start,
        "best_epoch": best_epoch,
        "best_val_loss": best,
        "n_patches": len(data),
        "n_check_patches": len(checks.dataset) if checks else 0,
        "iterations_per_epoch": steps,
    }
