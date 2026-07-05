from __future__ import annotations

import importlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vsr_part1.io_utils import ensure_dir, find_sequence_dirs, find_sequence_dirs_from_list, list_images


_FRAME_NAME_PATTERN = re.compile(r"^(?P<prefix>.*?)(?P<index>\d+)(?P<suffix>\.[^.]+)$")


@dataclass(frozen=True)
class ModelRuntimeSpec:
    aliases: frozenset[str]
    module_path: str
    class_name: str
    default_window_size: int
    init_kwargs: dict[str, Any]


_MODEL_SPECS = (
    ModelRuntimeSpec(
        aliases=frozenset({"basicvsr", "basicvsr_vimeo90k_bi"}),
        module_path="vsr_part2.basicvsr_model",
        class_name="BasicVSRInferencer",
        default_window_size=0,
        init_kwargs={},
    ),
    ModelRuntimeSpec(
        aliases=frozenset({"basicvsr++", "basicvsrpp", "basicvsr_plusplus", "basicvsrplusplus", "basicvsr-pp"}),
        module_path="vsr_part2.basicvsrpp_model",
        class_name="BasicVSRPlusPlusInferencer",
        default_window_size=0,
        init_kwargs={},
    ),
    ModelRuntimeSpec(
        aliases=frozenset({"realesrgan", "real-esrgan", "realesrgan_x4plus", "realesrgan-x4plus"}),
        module_path="vsr_part2.realesrgan_model",
        class_name="RealESRGANInferencer",
        default_window_size=0,
        init_kwargs={},
    ),
    ModelRuntimeSpec(
        aliases=frozenset({"hat", "hat_x4", "hat_classical", "hat_classical_x4"}),
        module_path="vsr_part2.hat_model",
        class_name="HATInferencer",
        default_window_size=0,
        init_kwargs={"variant": "hat"},
    ),
    ModelRuntimeSpec(
        aliases=frozenset({"hat_s", "hat-s", "hat_small"}),
        module_path="vsr_part2.hat_model",
        class_name="HATInferencer",
        default_window_size=0,
        init_kwargs={"variant": "hat_s"},
    ),
    ModelRuntimeSpec(
        aliases=frozenset({"hat_l", "hat-l", "hat_large"}),
        module_path="vsr_part2.hat_model",
        class_name="HATInferencer",
        default_window_size=0,
        init_kwargs={"variant": "hat_l"},
    ),
)


def infer_filename_template(image_paths: list[Path]) -> tuple[str, int]:
    if not image_paths:
        raise ValueError("At least one frame path is required to infer a filename template.")

    matches = []
    for path in image_paths:
        match = _FRAME_NAME_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(
                "Could not infer filename template automatically. "
                f"Frame name does not end with digits: {path.name}"
            )
        matches.append(match)

    prefixes = {match.group("prefix") for match in matches}
    suffixes = {match.group("suffix") for match in matches}
    widths = {len(match.group("index")) for match in matches}
    if len(prefixes) != 1 or len(suffixes) != 1 or len(widths) != 1:
        raise ValueError(
            "Could not infer filename template automatically because frame names do not share "
            "the same prefix, suffix, and numeric width."
        )

    indices = [int(match.group("index")) for match in matches]
    if sorted(indices) != list(range(min(indices), max(indices) + 1)):
        raise ValueError(
            "Could not infer filename template automatically because frame indices are not contiguous."
        )

    prefix = next(iter(prefixes))
    suffix = next(iter(suffixes))
    width = next(iter(widths))
    template = f"{prefix}{{:0{width}d}}{suffix}"
    return template, min(indices)


def _resolve_model_spec(model_name: str) -> ModelRuntimeSpec:
    normalized_model_name = model_name.lower()
    for spec in _MODEL_SPECS:
        if normalized_model_name in spec.aliases:
            return spec
    raise ValueError(
        "Supported in-repo Part 2 models are: basicvsr, basicvsr_vimeo90k_bi, "
        "basicvsr++, basicvsrpp, basicvsr_plusplus, basicvsr-pp, "
        "realesrgan, real-esrgan, realesrgan_x4plus, realesrgan-x4plus, "
        "hat, hat_x4, hat_classical, hat_classical_x4, hat_s, hat-s, hat_small, hat_l, hat-l, hat_large."
    )


def _load_inferencer_class(spec: ModelRuntimeSpec):
    module = importlib.import_module(spec.module_path)
    return getattr(module, spec.class_name)


def create_vsr_inferencer(
    model_name: str,
    device: str,
    model_config: str | None = None,
    model_ckpt: str | None = None,
):
    if model_config is not None:
        raise ValueError("Custom config files are not used by the in-repo Part 2 runtimes.")
    spec = _resolve_model_spec(model_name)
    inferencer_class = _load_inferencer_class(spec)
    return inferencer_class(device=device, checkpoint=model_ckpt, **spec.init_kwargs)


def create_basicvsr_inferencer(
    model_name: str,
    device: str,
    model_config: str | None = None,
    model_ckpt: str | None = None,
):
    return create_vsr_inferencer(
        model_name=model_name,
        device=device,
        model_config=model_config,
        model_ckpt=model_ckpt,
    )


def run_vsr_dataset_inference(
    input_root: str | Path,
    output_root: str | Path,
    model_name: str,
    device: str,
    model_config: str | None = None,
    model_ckpt: str | None = None,
    filename_tmpl: str = "auto",
    start_idx: int | None = None,
    sequence_list_file: str | Path | None = None,
    max_sequences: int | None = None,
    max_seq_len: int = 100,
    window_size: int = 0,
) -> dict[str, Any]:
    input_root = Path(input_root)
    output_root = ensure_dir(output_root)
    resolved_window_size = window_size
    model_spec = _resolve_model_spec(model_name)
    if resolved_window_size == 0 and model_spec.default_window_size != 0:
        resolved_window_size = model_spec.default_window_size

    if sequence_list_file is not None:
        sequence_dirs = find_sequence_dirs_from_list(input_root, sequence_list_file)
    else:
        sequence_dirs = find_sequence_dirs(input_root)
    if max_sequences is not None:
        sequence_dirs = sequence_dirs[:max_sequences]

    inferencer = create_vsr_inferencer(
        model_name=model_name,
        device=device,
        model_config=model_config,
        model_ckpt=model_ckpt,
    )

    summary_sequences: list[dict[str, Any]] = []
    for sequence_dir in sequence_dirs:
        image_paths = list_images(sequence_dir)
        resolved_template = filename_tmpl
        resolved_start_idx = start_idx
        if filename_tmpl == "auto":
            resolved_template, auto_start_idx = infer_filename_template(image_paths)
            if resolved_start_idx is None:
                resolved_start_idx = auto_start_idx
        elif resolved_start_idx is None:
            raise ValueError("When --filename-tmpl is provided explicitly, --start-idx must also be set.")

        relative = sequence_dir.relative_to(input_root)
        save_dir = output_root if relative == Path(".") else output_root / relative
        save_dir.mkdir(parents=True, exist_ok=True)

        inferencer.infer(
            video=str(sequence_dir),
            result_out_dir=str(save_dir),
            start_idx=resolved_start_idx,
            filename_tmpl=resolved_template,
            max_seq_len=max_seq_len,
            window_size=resolved_window_size,
        )

        summary_sequences.append(
            {
                "sequence": "." if relative == Path(".") else relative.as_posix(),
                "num_frames": len(image_paths),
                "filename_tmpl": resolved_template,
                "start_idx": resolved_start_idx,
                "output_dir": str(save_dir),
            }
        )

    return {
        "model_name": model_name,
        "device": device,
        "model_config": model_config,
        "model_ckpt": model_ckpt,
        "sequence_list_file": str(sequence_list_file) if sequence_list_file is not None else None,
        "num_sequences": len(summary_sequences),
        "max_seq_len": max_seq_len,
        "window_size": resolved_window_size,
        "sequences": summary_sequences,
    }


def run_basicvsr_dataset_inference(
    input_root: str | Path,
    output_root: str | Path,
    model_name: str,
    device: str,
    model_config: str | None = None,
    model_ckpt: str | None = None,
    filename_tmpl: str = "auto",
    start_idx: int | None = None,
    sequence_list_file: str | Path | None = None,
    max_sequences: int | None = None,
    max_seq_len: int = 100,
    window_size: int = 0,
) -> dict[str, Any]:
    return run_vsr_dataset_inference(
        input_root=input_root,
        output_root=output_root,
        model_name=model_name,
        device=device,
        model_config=model_config,
        model_ckpt=model_ckpt,
        filename_tmpl=filename_tmpl,
        start_idx=start_idx,
        sequence_list_file=sequence_list_file,
        max_sequences=max_sequences,
        max_seq_len=max_seq_len,
        window_size=window_size,
    )


def save_summary(summary: dict[str, Any], output_path: str | Path) -> None:
    Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
