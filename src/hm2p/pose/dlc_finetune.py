"""Settings and hooks for fine-tuning the SuperAnimal network with location refinement.

The network predicts one heatmap per keypoint on a grid of 4 x 4 image pixels.
Without location refinement a keypoint can only be placed at the centre of a grid
cell, so positions are multiples of 4 px (about 3 mm in these videos). Location
refinement adds a second output, the offset of the keypoint from the cell centre,
as in DeeperCut (Insafutdinov et al. 2016. "DeeperCut: A Deeper, Stronger, and
Faster Multi-Person Pose Estimation Model." ECCV 2016.
doi:10.1007/978-3-319-46466-4_3) and DeepLabCut (Mathis et al. 2018. "DeepLabCut:
markerless pose estimation of user-defined body parts with deep learning." Nature
Neuroscience 21:1281-1289. doi:10.1038/s41593-018-0209-y).

The SuperAnimal weights (Ye et al. 2024. "SuperAnimal pretrained pose estimation
models for behavioral analysis." Nature Communications 15:5165.
doi:10.1038/s41467-024-48792-2) hold no weights for that second output, and
DeepLabCut (https://github.com/DeepLabCut/DeepLabCut, read at 3.0.0 and 3.0.3)
loads the weights of the head strictly. :func:`install_hooks` therefore makes the
refinement layer keep its random starting weights when the snapshot has none.

The network is trained without memory replay, that is without adding the SuperAnimal
network's own predictions for keypoints that were not labelled by hand. Replay was
asked for until December 2026 but had no effect: DeepLabCut merges predictions only
where they come with a bounding box, which this network type does not give.

A second hook adds brightness and contrast jitter, which DeepLabCut's PyTorch
engine does not offer: infrared light and the lights of the room change the
brightness of the image within a recording.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

LOCREF_STD = 7.2801
"""Scale of the offsets in px, DeepLabCut's default."""

LOCREF_WEIGHT = 0.05
"""Weight of the offset loss against the heatmap loss, DeepLabCut's default."""

LOCREF_KEY = "locref_head."

BRIGHTNESS_CONTRAST: dict[str, float] = {
    "brightness_limit": 0.15,
    "contrast_limit": 0.10,
    "p": 0.5,
}
"""Jitter of the training images: up to 15 % brightness, 10 % contrast, in half of them."""


def enable_location_refinement(pcfg: MutableMapping[str, Any]) -> None:
    """Switch on location refinement in every head of a ``pytorch_config`` (in place).

    The refinement layer copies the shape of the heatmap layer (kernel and stride),
    with two outputs (x and y) per heatmap.

    Args:
        pcfg: Content of ``pytorch_config.yaml``.

    Raises:
        ValueError: If a head has no heatmap layer.
    """
    for name, head in pcfg["model"]["heads"].items():
        heatmap = head.get("heatmap_config")
        if not heatmap:
            raise ValueError(f"head {name!r} has no heatmap_config")
        channels = list(heatmap["channels"])
        locref: dict[str, Any] = {
            "channels": [*channels[:-1], 2 * channels[-1]],
            "kernel_size": list(heatmap["kernel_size"]),
            "strides": list(heatmap["strides"]),
        }
        if final := heatmap.get("final_conv"):
            locref["channels"] = channels
            locref["final_conv"] = {
                "out_channels": 2 * final["out_channels"],
                "kernel_size": final["kernel_size"],
            }
        head["locref_config"] = locref
        head["predictor"]["location_refinement"] = True
        head["predictor"]["locref_std"] = LOCREF_STD
        head["target_generator"]["generate_locref"] = True
        head["target_generator"]["locref_std"] = LOCREF_STD
        head["criterion"]["locref"] = {"type": "WeightedHuberCriterion", "weight": LOCREF_WEIGHT}


def set_learning_rate(
    pcfg: MutableMapping[str, Any], lr: float, milestones: tuple[int, int] = (160, 190)
) -> None:
    """Set the learning rate and its two tenfold drops in a ``pytorch_config`` (in place).

    DeepLabCut reads ``runner.optimizer`` and ``runner.scheduler``. Values under
    ``train_settings`` are ignored: until December 2026 the rate was set there, and
    the network was trained with the default of 1e-5 instead of the 5e-5 asked for.

    Args:
        pcfg: Content of ``pytorch_config.yaml``.
        lr: Learning rate up to the first milestone.
        milestones: Epochs at which the rate drops to a tenth and a hundredth.

    Raises:
        ValueError: If the rate is not positive or the milestones do not increase.
    """
    if lr <= 0:
        raise ValueError(f"learning rate must be positive, got {lr}")
    if not 0 < milestones[0] < milestones[1]:
        raise ValueError(f"milestones must increase, got {milestones}")
    runner = pcfg["runner"]
    runner["optimizer"].setdefault("params", {})["lr"] = lr
    runner["scheduler"] = {
        "type": "LRListScheduler",
        "params": {"lr_list": [[lr / 10], [lr / 100]], "milestones": list(milestones)},
    }


def with_missing_locref(state: Mapping[str, Any], own: Mapping[str, Any]) -> dict[str, Any]:
    """Fill in the refinement weights that a snapshot does not have.

    Args:
        state: Weights of the head in the snapshot.
        own: Current weights of the head.

    Returns:
        ``state``, with the refinement weights of ``own`` where ``state`` has none.
        Any other missing weight is left missing, so strict loading still fails.
    """
    filled = dict(state)
    if not any(k.startswith(LOCREF_KEY) for k in state):
        filled.update({k: v for k, v in own.items() if k.startswith(LOCREF_KEY)})
    return filled


def insert_before_normalise(transforms: list[Any], new: Any) -> None:
    """Insert an image transform before the normalisation step, else at the end (in place)."""
    names = [type(t).__name__ for t in transforms]
    transforms.insert(names.index("Normalize") if "Normalize" in names else len(names), new)


def _wrap_load_state_dict(original: Callable[..., Any]) -> Callable[..., Any]:
    """Let the head load a snapshot that has no refinement weights."""

    def wrapped(self: Any, state_dict: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        return original(self, with_missing_locref(state_dict, self.state_dict()), *args, **kwargs)

    return wrapped


def _wrap_build_transforms(
    original: Callable[..., Any], jitter: Callable[..., Any]
) -> Callable[..., Any]:
    """Add brightness and contrast jitter to the training images.

    DeepLabCut calls the function for the training and for the test images. The two
    are told apart by the affine transform, which only the training images have. The
    jitter cannot be given in ``pytorch_config.yaml``: DeepLabCut 3.0.3 rejects keys
    it does not know.
    """

    def wrapped(augmentations: Mapping[str, Any]) -> Any:
        composed = original(augmentations)
        if augmentations.get("affine"):
            insert_before_normalise(composed.transforms, jitter(**BRIGHTNESS_CONTRAST))
        return composed

    return wrapped


def install_hooks() -> None:
    """Apply the two changes to the installed DeepLabCut in this process.

    Calling it a second time changes nothing.
    """
    import albumentations
    from deeplabcut.pose_estimation_pytorch.apis import training
    from deeplabcut.pose_estimation_pytorch.models.heads.simple_head import HeatmapHead

    if getattr(training, "_hm2p_hooks", False):
        return
    HeatmapHead.load_state_dict = _wrap_load_state_dict(HeatmapHead.load_state_dict)
    training.build_transforms = _wrap_build_transforms(
        training.build_transforms, albumentations.RandomBrightnessContrast
    )
    training._hm2p_hooks = True
