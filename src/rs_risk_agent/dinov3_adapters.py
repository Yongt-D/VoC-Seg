"""Adapter factory for frozen building segmentation models from the DINOv3 project.

All filesystem locations (`dinov3_root`, `config_path`, `weights_path`) are injected
via config/runtime `input_spec` rather than hardcoded, keeping the core package portable.
Outputs strictly real 2D float32 foreground probability maps in [0, 1].
"""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import yaml

from .contracts import SpatialMeta


def _make_no_pretrain(cls: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(cls.__init__)
    if "pretrained" in sig.parameters:
        kwargs["pretrained"] = False
    return cls(**kwargs)


class _OfflineTorchvisionGuard:
    """Temporarily disable torchvision pretrained weight downloads during model construction."""

    _NAMES = ("resnet18", "resnet34", "resnet50", "vgg16", "vgg16_bn")

    def __enter__(self) -> "_OfflineTorchvisionGuard":
        import torchvision.models as tvm

        self._orig: Dict[str, Any] = {}
        for name in self._NAMES:
            if hasattr(tvm, name):
                orig = getattr(tvm, name)
                self._orig[name] = orig

                def _make_wrap(fn: Any) -> Any:
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        kwargs.pop("pretrained", None)
                        kwargs["weights"] = None
                        return fn(*args, **kwargs)

                    return _wrapped

                setattr(tvm, name, _make_wrap(orig))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import torchvision.models as tvm

        for name, orig in self._orig.items():
            setattr(tvm, name, orig)


class FrozenDINOv3Callable:
    """Frozen inference callable returning real 2D float32 foreground probability maps."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str,
        norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.mean = np.asarray(norm_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(norm_std, dtype=np.float32).reshape(3, 1, 1)

    def eval(self) -> "FrozenDINOv3Callable":
        self.model.eval()
        return self

    def __call__(self, image_data: np.ndarray, spatial_meta: SpatialMeta) -> np.ndarray:
        arr = image_data
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=0)
        elif arr.ndim == 3 and arr.shape[0] not in {1, 3} and arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        if arr.shape[0] > 3:
            arr = arr[:3]
        x = arr.astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        tensor = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(tensor)
            logits = out["logits"] if isinstance(out, dict) else out
            if logits.shape[1] == 1:
                prob = torch.sigmoid(logits)[0, 0]
            else:
                prob = torch.softmax(logits, dim=1)[0, 1]
        return prob.detach().cpu().numpy().astype(np.float32)


def load_dinov3_building_model(
    weights_path: Optional[str],
    device: str,
    input_spec: Dict[str, Any],
) -> FrozenDINOv3Callable:
    """Factory compatible with `TorchSegmentationAdapter(entrypoint='rs_risk_agent.dinov3_adapters:load_dinov3_building_model')`."""
    if not weights_path:
        raise ValueError("weights_path is required for load_dinov3_building_model.")
    dinov3_root = input_spec.get("dinov3_root")
    if not dinov3_root:
        raise ValueError("input_spec.dinov3_root must be configured.")
    dinov3_root_path = Path(dinov3_root).resolve()
    if str(dinov3_root_path) not in sys.path:
        sys.path.insert(0, str(dinov3_root_path))

    arch = str(input_spec.get("model_arch", "")).lower()
    cfg_path = input_spec.get("config_path")
    model_cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) if cfg_path else {}

    norm_mean = tuple(model_cfg.get("data", {}).get("norm_mean", [0.485, 0.456, 0.406]))
    norm_std = tuple(model_cfg.get("data", {}).get("norm_std", [0.229, 0.224, 0.225]))

    try:
        ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(weights_path, map_location="cpu")

    if arch == "halora_fpn_ema":
        from model_halora_fpn import build_halora_fpn

        prev_cwd = os.getcwd()
        try:
            os.chdir(str(dinov3_root_path))
            model = build_halora_fpn(
                model_size=model_cfg["model"]["size"],
                repo_dir=model_cfg["dinov3"]["repo_dir"],
                weights_path=model_cfg["dinov3"]["weights_path"],
                num_classes=model_cfg["model"]["num_classes"],
                fpn_channels=model_cfg["model"]["fpn_channels"],
                use_halora=model_cfg["model"]["use_halora"],
                lora_rank=model_cfg["halora"]["lora_rank"],
                halora_alpha=model_cfg["halora"]["alpha"],
                halora_dropout=model_cfg["halora"]["dropout"],
                freeze_backbone=False,
            )
        finally:
            os.chdir(prev_cwd)

        use_ema = bool(input_spec.get("use_ema", True))
        if use_ema and "ema_state_dict" in ck:
            ema_sd = ck["ema_state_dict"].get("ema_model_state_dict", ck["ema_state_dict"])
            res = model.load_state_dict(ema_sd, strict=False)
        else:
            res = model.load_state_dict(ck["model_state_dict"], strict=False)
        non_dino_missing = [k for k in res.missing_keys if not k.startswith("dinov3.")]
        if non_dino_missing:
            raise RuntimeError(f"HALoRA checkpoint missing non-backbone keys: {non_dino_missing[:5]}")
        return FrozenDINOv3Callable(model, device=device, norm_mean=norm_mean, norm_std=norm_std)

    with _OfflineTorchvisionGuard():
        if arch == "segnet":
            from baselines.segnet import SegNetVGG16

            model = _make_no_pretrain(SegNetVGG16, in_channels=3, out_channels=1)
        elif arch == "meta_segnet":
            from baselines.few_shot_methods import MetaSegNet

            model = _make_no_pretrain(MetaSegNet, backbone="resnet18", feature_dim=256)
        elif arch == "panet":
            from baselines.panet import PANet

            model = _make_no_pretrain(
                PANet, in_channels=3, out_channels=1, backbone="resnet18", num_prototypes=5, feature_dim=256
            )
        elif arch == "bam":
            from baselines.bam import BAM

            model = _make_no_pretrain(BAM, in_channels=3, out_channels=1, backbone="resnet18", feature_dim=256)
        elif arch == "fcn":
            from baselines.fcn import FCN

            backbone = str(input_spec.get("backbone", "resnet50"))
            model = _make_no_pretrain(FCN, in_channels=3, out_channels=1, backbone=backbone)
        elif arch == "pspnet":
            from baselines.pspnet import PSPNet

            backbone = str(input_spec.get("backbone", "resnet50"))
            model = _make_no_pretrain(PSPNet, in_channels=3, out_channels=1, backbone=backbone)
        elif arch == "deeplabv3plus":
            from baselines.deeplabv3plus import DeepLabV3Plus

            backbone = str(input_spec.get("backbone", "resnet50"))
            model = _make_no_pretrain(DeepLabV3Plus, in_channels=3, out_channels=1, backbone=backbone)
        elif arch == "swin":
            from baselines.swin_transformer import SwinTransformerSegmentation

            model = _make_no_pretrain(SwinTransformerSegmentation, in_chans=3, num_classes=1, img_size=512)
        elif arch == "transunet":
            from baselines.transunet import TransUNet

            model = _make_no_pretrain(
                TransUNet,
                in_channels=3,
                out_channels=1,
                img_size=512,
                patch_size=16,
                embed_dim=768,
                depth=12,
                num_heads=12,
            )
        elif arch == "vit":
            from baselines.vit import ViTSegmentation

            model = _make_no_pretrain(
                ViTSegmentation,
                in_channels=3,
                out_channels=1,
                patch_size=16,
                embed_dim=768,
                depth=12,
                n_heads=12,
            )
        elif arch == "sam_building":
            from baselines.sam_building_seg import SAMBuildingSegmentation

            model = _make_no_pretrain(SAMBuildingSegmentation, model_type="vit_b", img_size=512)
        else:
            raise ValueError(f"Unsupported DINOv3 building model_arch '{arch}'.")

    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    if any(k.startswith("model.") for k in sd.keys()) and not any(
        k.startswith("model.") for k in model.state_dict().keys()
    ):
        sd = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch for '{arch}': missing={len(res.missing_keys)}, "
            f"unexpected={len(res.unexpected_keys)}"
        )
    return FrozenDINOv3Callable(model, device=device, norm_mean=norm_mean, norm_std=norm_std)
