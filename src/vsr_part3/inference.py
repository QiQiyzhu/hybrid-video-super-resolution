from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from vsr_part1.io_utils import ensure_dir, find_sequence_dirs, list_images, load_frame, save_frame
from .model import LearnableTemporalFusionNet, MotionCompensatedFusionNet, warp_with_flow


def _to_tensor(frame: np.ndarray) -> torch.Tensor:
    contiguous = np.ascontiguousarray(frame.transpose(2, 0, 1))
    return torch.from_numpy(contiguous).float() / 255.0


def _tensor_to_uint8(frame: torch.Tensor) -> np.ndarray:
    array = frame.detach().cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 0)
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def _common_sequence_dirs(base_root: Path, gen_root: Path) -> list[Path]:
    base_sequences = {"." if path == base_root else path.relative_to(base_root).as_posix() for path in find_sequence_dirs(base_root)}
    gen_sequences = {"." if path == gen_root else path.relative_to(gen_root).as_posix() for path in find_sequence_dirs(gen_root)}
    common = sorted(base_sequences & gen_sequences)
    if not common:
        raise FileNotFoundError("No common sequence directories were found between base_root and gen_root.")
    return [Path(".") if item == "." else Path(item) for item in common]


def load_fusion_model(checkpoint_path: str | Path, device: torch.device | str) -> LearnableTemporalFusionNet:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_type = checkpoint.get("model_type", "learnable_temporal_fusion")
    config = dict(checkpoint.get("model_config", {}))
    input_proj_weight = checkpoint["model_state_dict"].get("input_proj.0.weight")
    if input_proj_weight is not None and "use_detail_delta_features" not in config:
        in_channels = int(input_proj_weight.shape[1])
        if in_channels in {17, 19}:
            config["use_detail_delta_features"] = True
        elif in_channels in {14, 16}:
            config["use_detail_delta_features"] = False
        else:
            raise ValueError(f"Unsupported fusion checkpoint input channel count: {in_channels}")
    if model_type == "motion_compensated_fusion":
        model = MotionCompensatedFusionNet(**config)
    else:
        model = LearnableTemporalFusionNet(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _save_alpha_frame(alpha_tensor: torch.Tensor, output_path: Path) -> None:
    alpha_frame = np.repeat(_tensor_to_uint8(alpha_tensor.repeat(3, 1, 1))[:, :, :1], 3, axis=2)
    save_frame(alpha_frame, output_path)


def _run_learnable_fusion_sequence_streaming(
    model: LearnableTemporalFusionNet,
    matched: list[tuple[str, Path, Path]],
    save_dir: Path,
    alpha_save_dir: Path | None,
    torch_device: torch.device,
    fused_delta_scale: float,
) -> int:
    first_base = _to_tensor(load_frame(matched[0][1])).unsqueeze(0).to(torch_device)
    _, _, height, width = first_base.shape
    hidden = first_base.new_zeros(1, model.hidden_channels, height, width)
    prev_output = first_base

    with torch.inference_mode():
        for name, base_path, gen_path in matched:
            current_base = _to_tensor(load_frame(base_path)).unsqueeze(0).to(torch_device)
            current_gen = _to_tensor(load_frame(gen_path)).unsqueeze(0).to(torch_device)
            diff = torch.abs(current_gen - current_base)
            detail_delta = model._high_frequency(current_gen) - model._high_frequency(current_base)

            if model.use_dual_reference_features:
                base_edge = model._edge_strength(current_base)
                gen_edge = model._edge_strength(current_gen)
                base_texture = model._texture_complexity(current_base)
                gen_texture = model._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if model.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([base_edge, gen_edge, base_texture, gen_texture, prev_output])
            else:
                edge = model._edge_strength(current_base)
                texture = model._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if model.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([edge, texture, prev_output])

            features = model.input_proj(torch.cat(feature_parts, dim=1))
            features = model.body(features)
            hidden = model.gru(features, hidden)
            state = model.post(hidden)

            alpha_logits = model.alpha_head(state)
            alpha = torch.sigmoid(alpha_logits).pow(model.blend_power)
            residual = torch.tanh(model.residual_head(state)) * model.residual_scale
            if model.residual_gate_head is not None:
                residual = residual * torch.sigmoid(model.residual_gate_head(state))
            else:
                residual = residual * alpha

            candidate_delta = current_gen - current_base
            if model.fusion_mode == "detail_residual":
                candidate_delta = detail_delta

            fused = torch.clamp(current_base + alpha * candidate_delta + residual, 0.0, 1.0)
            if fused_delta_scale != 1.0:
                fused = torch.clamp(current_base + fused_delta_scale * (fused - current_base), 0.0, 1.0)

            prev_output = fused
            save_frame(_tensor_to_uint8(fused[0]), save_dir / name)
            if alpha_save_dir is not None:
                _save_alpha_frame(alpha[0], alpha_save_dir / name)

    return len(matched)


def _run_motion_compensated_sequence_streaming(
    model: MotionCompensatedFusionNet,
    matched: list[tuple[str, Path, Path]],
    save_dir: Path,
    alpha_save_dir: Path | None,
    torch_device: torch.device,
    fused_delta_scale: float,
) -> int:
    first_base = _to_tensor(load_frame(matched[0][1])).unsqueeze(0).to(torch_device)
    _, _, height, width = first_base.shape
    hidden = first_base.new_zeros(1, model.hidden_channels, height, width)
    prev_output = first_base
    prev_base = first_base

    with torch.inference_mode():
        for frame_idx, (name, base_path, gen_path) in enumerate(matched):
            current_base = _to_tensor(load_frame(base_path)).unsqueeze(0).to(torch_device)
            current_gen = _to_tensor(load_frame(gen_path)).unsqueeze(0).to(torch_device)

            if frame_idx == 0:
                warped_hidden = hidden
                warped_prev_output = prev_output
            else:
                flow = model.estimate_flow(prev_base, current_base)
                warped_hidden = warp_with_flow(hidden, flow)
                warped_prev_output = warp_with_flow(prev_output, flow)

            diff = torch.abs(current_gen - current_base)
            detail_delta = model._high_frequency(current_gen) - model._high_frequency(current_base)

            if model.use_dual_reference_features:
                base_edge = model._edge_strength(current_base)
                gen_edge = model._edge_strength(current_gen)
                base_texture = model._texture_complexity(current_base)
                gen_texture = model._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if model.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([base_edge, gen_edge, base_texture, gen_texture, warped_prev_output])
            else:
                edge = model._edge_strength(current_base)
                texture = model._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if model.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([edge, texture, warped_prev_output])

            features = model.input_proj(torch.cat(feature_parts, dim=1))
            features = model.body(features)
            hidden = model.gru(features, warped_hidden)
            state = model.post(hidden)

            alpha_logits = model.alpha_head(state)
            alpha = torch.sigmoid(alpha_logits).pow(model.blend_power)
            residual = torch.tanh(model.residual_head(state)) * model.residual_scale
            if model.residual_gate_head is not None:
                residual = residual * torch.sigmoid(model.residual_gate_head(state))
            else:
                residual = residual * alpha

            candidate_delta = current_gen - current_base
            if model.fusion_mode == "detail_residual":
                candidate_delta = detail_delta

            fused = torch.clamp(current_base + alpha * candidate_delta + residual, 0.0, 1.0)
            if fused_delta_scale != 1.0:
                fused = torch.clamp(current_base + fused_delta_scale * (fused - current_base), 0.0, 1.0)

            prev_output = fused
            prev_base = current_base
            save_frame(_tensor_to_uint8(fused[0]), save_dir / name)
            if alpha_save_dir is not None:
                _save_alpha_frame(alpha[0], alpha_save_dir / name)

    return len(matched)


def run_fusion_dataset_inference(
    base_root: str | Path,
    gen_root: str | Path,
    output_root: str | Path,
    checkpoint_path: str | Path,
    device: str = "cuda",
    fused_delta_scale: float = 1.0,
    save_alpha: bool = False,
    alpha_root: str | Path | None = None,
    max_sequences: int | None = None,
) -> dict[str, Any]:
    base_root = Path(base_root)
    gen_root = Path(gen_root)
    output_root = ensure_dir(output_root)
    if save_alpha:
        resolved_alpha_root = Path(alpha_root) if alpha_root is not None else output_root.parent / f"{output_root.name}_alpha"
        alpha_dir_root = ensure_dir(resolved_alpha_root)
    else:
        alpha_dir_root = None

    torch_device = torch.device(device)
    model = load_fusion_model(checkpoint_path, torch_device)
    relative_dirs = _common_sequence_dirs(base_root, gen_root)
    if max_sequences is not None:
        relative_dirs = relative_dirs[:max_sequences]

    sequence_summaries: list[dict[str, Any]] = []
    for index, relative in enumerate(relative_dirs, start=1):
        base_dir = base_root if relative == Path(".") else base_root / relative
        gen_dir = gen_root if relative == Path(".") else gen_root / relative
        base_paths = list_images(base_dir)
        gen_paths = list_images(gen_dir)
        gen_by_name = {path.name: path for path in gen_paths}
        matched = [(path.name, path, gen_by_name[path.name]) for path in base_paths if path.name in gen_by_name]
        if not matched:
            continue

        save_dir = output_root if relative == Path(".") else ensure_dir(output_root / relative)
        alpha_save_dir = None
        if alpha_dir_root is not None:
            alpha_save_dir = alpha_dir_root if relative == Path(".") else ensure_dir(alpha_dir_root / relative)

        if isinstance(model, MotionCompensatedFusionNet):
            num_frames = _run_motion_compensated_sequence_streaming(
                model=model,
                matched=matched,
                save_dir=save_dir,
                alpha_save_dir=alpha_save_dir,
                torch_device=torch_device,
                fused_delta_scale=fused_delta_scale,
            )
        else:
            num_frames = _run_learnable_fusion_sequence_streaming(
                model=model,
                matched=matched,
                save_dir=save_dir,
                alpha_save_dir=alpha_save_dir,
                torch_device=torch_device,
                fused_delta_scale=fused_delta_scale,
            )

        sequence_summaries.append(
            {
                "sequence": "." if relative == Path(".") else relative.as_posix(),
                "num_frames": num_frames,
                "output_dir": str(save_dir),
            }
        )
        if index % 25 == 0:
            print(f"processed {index}/{len(relative_dirs)} sequences", flush=True)

    return {
        "checkpoint_path": str(checkpoint_path),
        "device": str(torch_device),
        "fused_delta_scale": fused_delta_scale,
        "num_sequences": len(sequence_summaries),
        "save_alpha": save_alpha,
        "sequences": sequence_summaries,
    }


def write_video(frame_dir: Path, out_path: Path, fps: float) -> bool:
    frames = sorted(frame_dir.glob("*.png"))
    if not frames:
        return False

    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise FileNotFoundError(f"Cannot read image: {frames[0]}")
    height, width = first.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {out_path}")

    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"Cannot read image: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()
    return True


def export_dataset_videos(frame_root: str | Path, video_root: str | Path, fps: float) -> int:
    frame_root = Path(frame_root)
    video_root = Path(video_root)
    if not frame_root.is_dir():
        return 0

    count = 0
    for frame_dir in sorted(path for path in frame_root.rglob("*") if path.is_dir() and any(path.glob("*.png"))):
        relative = frame_dir.relative_to(frame_root)
        if relative.parent == Path("."):
            out_path = video_root / f"{relative.name}.mp4"
        else:
            out_path = video_root / relative.parent / f"{relative.name}.mp4"
        count += int(write_video(frame_dir, out_path, fps=fps))
    return count


def save_summary(summary: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
