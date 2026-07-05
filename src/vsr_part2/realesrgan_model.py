from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url

from vsr_part1.io_utils import list_images, load_frame, save_frame


DEFAULT_REALESRGAN_X4PLUS_CKPT = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


def default_init_weights(module: nn.Module, scale: float = 1.0) -> None:
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in", nonlinearity="leaky_relu")
            layer.weight.data *= scale
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)
        elif isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, a=0, mode="fan_in", nonlinearity="leaky_relu")
            layer.weight.data *= scale
            if layer.bias is not None:
                nn.init.constant_(layer.bias, 0)


def make_layer(block: type[nn.Module], num_blocks: int, **kwargs) -> nn.Sequential:
    return nn.Sequential(*(block(**kwargs) for _ in range(num_blocks)))


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + num_grow_ch * 2, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + num_grow_ch * 3, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + num_grow_ch * 4, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        default_init_weights(self, scale=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x + x5 * 0.2


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat=num_feat, num_grow_ch=num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return x + out * 0.2


class RRDBNet(nn.Module):
    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
        scale: int = 4,
    ) -> None:
        super().__init__()
        if scale != 4:
            raise ValueError(f"This in-repo runtime currently supports only x4 models, got scale={scale}.")

        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        trunk = self.conv_body(self.body(feat))
        feat = feat + trunk

        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_hr(feat))
        return self.conv_last(feat)


def _normalize_state_dict(raw_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized_state_dict: dict[str, torch.Tensor] = {}
    for key, value in raw_state_dict.items():
        normalized_key = key
        for prefix in ("module.", "net_g.", "generator."):
            if normalized_key.startswith(prefix):
                normalized_key = normalized_key[len(prefix) :]
        normalized_state_dict[normalized_key] = value
    return normalized_state_dict


def _select_state_dict(checkpoint_obj: dict[str, object] | torch.Tensor) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_obj, dict):
        for key in ("params_ema", "params", "state_dict"):
            maybe_state = checkpoint_obj.get(key)
            if isinstance(maybe_state, dict):
                return _normalize_state_dict(maybe_state)
        if checkpoint_obj and all(torch.is_tensor(value) for value in checkpoint_obj.values()):
            return _normalize_state_dict(checkpoint_obj)  # type: ignore[arg-type]
    raise ValueError("Unsupported Real-ESRGAN checkpoint format.")


def _load_checkpoint(checkpoint: str | Path | None) -> dict[str, torch.Tensor]:
    if checkpoint is None:
        checkpoint_obj = load_state_dict_from_url(DEFAULT_REALESRGAN_X4PLUS_CKPT, map_location="cpu")
    else:
        checkpoint_path = str(checkpoint)
        if checkpoint_path.startswith(("http://", "https://")):
            checkpoint_obj = load_state_dict_from_url(checkpoint_path, map_location="cpu")
        else:
            checkpoint_obj = torch.load(checkpoint_path, map_location="cpu")
    return _select_state_dict(checkpoint_obj)


def load_realesrgan_model(
    checkpoint: str | Path | None = None,
    device: str = "cuda",
    use_half: bool | None = None,
) -> RRDBNet:
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    state_dict = _load_checkpoint(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    should_use_half = use_half
    if should_use_half is None:
        should_use_half = device.startswith("cuda") and torch.cuda.is_available()
    if should_use_half:
        model.half()

    model.eval()
    return model


def frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frame.astype("float32") / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()


def tensor_to_frame(output: torch.Tensor) -> np.ndarray:
    return (
        output.squeeze(0)
        .detach()
        .cpu()
        .float()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .byte()
        .numpy()
    )


class RealESRGANInferencer:
    def __init__(
        self,
        device: str = "cuda",
        checkpoint: str | Path | None = None,
        use_half: bool | None = None,
    ) -> None:
        self.device = device
        self.use_half = use_half if use_half is not None else device.startswith("cuda") and torch.cuda.is_available()
        self.model = load_realesrgan_model(checkpoint=checkpoint, device=device, use_half=self.use_half)

    @torch.inference_mode()
    def infer(
        self,
        video: str | Path,
        result_out_dir: str | Path,
        start_idx: int = 0,
        filename_tmpl: str = "{:08d}.png",
        max_seq_len: int | None = None,
        window_size: int = 0,
    ) -> None:
        if window_size not in (0, None):
            raise ValueError("Real-ESRGAN is frame-wise here; window_size must be 0.")
        _ = max_seq_len

        output_dir = Path(result_out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for offset, image_path in enumerate(list_images(video), start=start_idx):
            input_tensor = frame_to_tensor(load_frame(image_path)).to(self.device)
            if self.use_half:
                input_tensor = input_tensor.half()
            output_tensor = self.model(input_tensor)
            save_frame(tensor_to_frame(output_tensor), output_dir / filename_tmpl.format(offset))
