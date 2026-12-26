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

import math
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Shape = Tuple[int, int, int]

#: The published PlantSeg networks offered as starting points, and the same network
#: with random weights. ``resolution`` is the voxel size (um, ZYX) each was trained at.
MODELS: Dict[str, Dict[str, Any]] = {
    "plantseg-confocal-3d": {
        "url": "https://zenodo.org/record/7805434/files/"
        "unet3d-arabidopsis-ovules-confocal-ds2x.pytorch",
        "sha256": "0f11cbd0608d12ef161892586408c6ec1a074f1f27ea6afef9d1ceece3dd3c1f",
        "resolution": (0.235, 0.150, 0.150),
        "trained_on": "confocal images of Arabidopsis ovules",
    },
    "plantseg-lightsheet-3d": {
        "url": "https://zenodo.org/record/7765026/files/"
        "unet3d-lateral-root-lightsheet-ds1x.pytorch",
        "sha256": "b8acbc7a6125bc5fc9109ca5126511e04d78dfebf6f983a8bf7f591ccdcb18a0",
        "resolution": (0.25, 0.1625, 0.1625),
        "trained_on": "light-sheet images of Arabidopsis lateral root primordia",
    },
    "plantseg-scratch-3d": {
        "url": None,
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
    if min(a.shape) < PATCH_MULTIPLE:
        raise NotAVolume(
            f"{what} has shape {a.shape}; every side needs at least "
            f"{PATCH_MULTIPLE} voxels. A 2D image or a colour image is not a volume"
        )
    return a


def fit_patch(shape: Sequence[int], patch: Sequence[int] = PATCH) -> Shape:
    """The largest patch, up to *patch*, that fits in *shape* and the network's
    poolings."""
    out = []
    for side, wanted in zip(shape, patch):
        n = min(int(side), int(wanted)) // PATCH_MULTIPLE * PATCH_MULTIPLE
        if n < PATCH_MULTIPLE:
            raise NotAVolume(f"a volume of shape {tuple(shape)} is too small to use")
        out.append(n)
    return tuple(out)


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


def _patches(files: Sequence[Any], patch: Shape, augment: bool) -> List[Any]:
    ps = _plantseg()
    return [
        ps.HDF5Dataset(str(f), ps.augs.Augmenter() if augment else _Unchanged(), patch)
        for f in files
    ]


def train(
    net,
    train_files: Sequence[Any],
    val_files: Sequence[Any],
    checkpoint: Path,
    n_iterations: int,
    learning_rate: float = 1e-4,
    patch: Sequence[int] = PATCH,
    batch_size: int = 1,
    device: str = "cuda",
    seed: int = 0,
    check_every: int = 100,
    on_check: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train *net* on HDF5 files with ``raw`` and ``label``, PlantSeg's recipe: Dice
    loss on the boundaries of the labels, Adam, its augmentation.

    *checkpoint* gets the weights with the lowest loss on *val_files*; without those,
    the last ones. The weights at the start count as well: a run that only makes the
    network worse says so with ``best_iteration`` 0.
    """
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    if n_iterations < 1:
        raise ValueError("n_iterations must be at least 1")
    ps = _plantseg()
    torch.manual_seed(seed)
    ps.augs.GLOBAL_RANDOM_STATE = np.random.RandomState(seed)
    np.random.seed(seed)
    # No worker processes: each would start every epoch from the same random state.
    data = ConcatDataset(_patches(train_files, tuple(patch), augment=True))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True)
    checks = (
        DataLoader(ConcatDataset(_patches(val_files, tuple(patch), augment=False)))
        if val_files
        else None
    )
    net = net.to(device)
    loss_of = ps.DiceLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-5)

    def save() -> None:
        partial = checkpoint.with_suffix(".partial")
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, partial)
        partial.replace(checkpoint)

    def check() -> Optional[float]:
        if checks is None:
            return None
        # In training mode the network returns logits, which the loss expects.
        with torch.no_grad():
            losses = [
                float(loss_of(net(raw.to(device)), target.to(device)))
                for raw, target in checks
            ]
        return float(np.mean(losses))

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    net.train()
    best, best_iteration = check(), 0
    history: List[Dict[str, Any]] = [
        {"iteration": 0, "train_loss": None, "val_loss": best}
    ]
    save()
    done, since = 0, []
    while done < n_iterations:
        for raw, target in loader:
            loss = loss_of(net(raw.to(device)), target.to(device))
            if not math.isfinite(float(loss)):
                raise RuntimeError(f"the loss is {float(loss)} at iteration {done + 1}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            done += 1
            since.append(float(loss))
            if done % check_every == 0 or done == n_iterations:
                val = check()
                history.append(
                    {
                        "iteration": done,
                        "train_loss": float(np.mean(since)),
                        "val_loss": val,
                    }
                )
                since = []
                if val is None or val < best:
                    best, best_iteration = val, done
                    save()
                if on_check is not None:
                    on_check(history[-1])
            if done == n_iterations:
                break
    return {
        "history": history,
        "best_iteration": best_iteration,
        "best_val_loss": best,
        "n_patches": len(data),
    }
