from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ConvGRUCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int) -> None:
        super().__init__()
        merged_channels = input_channels + hidden_channels
        self.reset_gate = nn.Conv2d(merged_channels, hidden_channels, 3, padding=1)
        self.update_gate = nn.Conv2d(merged_channels, hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(merged_channels, hidden_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        merged = torch.cat([x, hidden], dim=1)
        reset = torch.sigmoid(self.reset_gate(merged))
        update = torch.sigmoid(self.update_gate(merged))
        candidate_input = torch.cat([x, reset * hidden], dim=1)
        candidate = torch.tanh(self.candidate(candidate_input))
        return (1.0 - update) * hidden + update * candidate


def flow_to_sampling_grid(flow: torch.Tensor) -> torch.Tensor:
    if flow.ndim != 4 or flow.size(1) != 2:
        raise ValueError(f"Expected flow with shape [B, 2, H, W], got {tuple(flow.shape)}")

    batch, _, height, width = flow.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=flow.dtype),
        torch.arange(width, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    xs = xs.unsqueeze(0).expand(batch, -1, -1)
    ys = ys.unsqueeze(0).expand(batch, -1, -1)

    sample_x = xs + flow[:, 0]
    sample_y = ys + flow[:, 1]

    if width > 1:
        sample_x = 2.0 * sample_x / (width - 1) - 1.0
    else:
        sample_x = torch.zeros_like(sample_x)
    if height > 1:
        sample_y = 2.0 * sample_y / (height - 1) - 1.0
    else:
        sample_y = torch.zeros_like(sample_y)

    return torch.stack((sample_x, sample_y), dim=-1)


def warp_with_flow(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"Expected x with shape [B, C, H, W], got {tuple(x.shape)}")
    grid = flow_to_sampling_grid(flow)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def warp_sequence_with_flow(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    if x.ndim != 5 or flow.ndim != 5:
        raise ValueError(
            f"Expected x and flow with shapes [B, T, C, H, W] and [B, T, 2, H, W], got {tuple(x.shape)} and {tuple(flow.shape)}"
        )
    batch, num_frames, channels, height, width = x.shape
    warped = warp_with_flow(
        x.reshape(batch * num_frames, channels, height, width),
        flow.reshape(batch * num_frames, 2, height, width),
    )
    return warped.view(batch, num_frames, channels, height, width)


class LearnableTemporalFusionNet(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        residual_scale: float = 0.02,
        alpha_bias: float = -4.0,
        blend_power: float = 2.0,
        fusion_mode: str = "full_blend",
        use_dual_reference_features: bool = False,
        gated_residual: bool = False,
        use_detail_delta_features: bool = False,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"full_blend", "detail_residual"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        self.hidden_channels = hidden_channels
        self.num_blocks = num_blocks
        self.residual_scale = residual_scale
        self.blend_power = blend_power
        self.fusion_mode = fusion_mode
        self.use_dual_reference_features = use_dual_reference_features
        self.gated_residual = gated_residual
        self.use_detail_delta_features = use_detail_delta_features

        input_channels = 14
        if use_dual_reference_features:
            input_channels += 2
        if use_detail_delta_features:
            input_channels += 3
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.body = nn.Sequential(*[ResidualBlock(hidden_channels) for _ in range(num_blocks)])
        self.gru = ConvGRUCell(hidden_channels, hidden_channels)
        self.post = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.alpha_head = nn.Conv2d(hidden_channels, 1, 3, padding=1)
        self.residual_head = nn.Conv2d(hidden_channels, 3, 3, padding=1)
        self.residual_gate_head = nn.Conv2d(hidden_channels, 1, 3, padding=1) if gated_residual else None

        sobel_x = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], dtype=torch.float32)
        sobel_y = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], dtype=torch.float32)
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        blur = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 16.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("blur_kernel", blur.view(1, 1, 3, 3), persistent=False)

        nn.init.constant_(self.alpha_head.bias, alpha_bias)
        nn.init.zeros_(self.residual_head.bias)
        if self.residual_gate_head is not None:
            nn.init.constant_(self.residual_gate_head.bias, -2.0)

    @staticmethod
    def _rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
        weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return torch.sum(x * weights, dim=1, keepdim=True)

    def _edge_strength(self, image: torch.Tensor) -> torch.Tensor:
        gray = self._rgb_to_gray(image)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        return torch.sqrt(gx.square() + gy.square() + 1e-6)

    def _texture_complexity(self, image: torch.Tensor) -> torch.Tensor:
        gray = self._rgb_to_gray(image)
        return torch.abs(F.conv2d(gray, self.laplacian, padding=1))

    def _high_frequency(self, image: torch.Tensor) -> torch.Tensor:
        channels = image.shape[1]
        kernel = self.blur_kernel.repeat(channels, 1, 1, 1)
        padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
        low = F.conv2d(padded, kernel, groups=channels)
        return image - low

    def forward(self, base: torch.Tensor, gen: torch.Tensor) -> dict[str, torch.Tensor]:
        if base.ndim != 5 or gen.ndim != 5:
            raise ValueError("Expected base and gen tensors with shape [B, T, C, H, W].")
        if base.shape != gen.shape:
            raise ValueError(f"Shape mismatch: {base.shape} vs {gen.shape}")

        batch, num_frames, _, height, width = base.shape
        hidden = base.new_zeros(batch, self.hidden_channels, height, width)
        prev_output = base[:, 0]
        fused_frames: list[torch.Tensor] = []
        alpha_maps: list[torch.Tensor] = []
        alpha_probs: list[torch.Tensor] = []
        alpha_logits_list: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []
        residual_gates: list[torch.Tensor] = []

        for frame_idx in range(num_frames):
            current_base = base[:, frame_idx]
            current_gen = gen[:, frame_idx]
            diff = torch.abs(current_gen - current_base)
            detail_delta = self._high_frequency(current_gen) - self._high_frequency(current_base)

            if self.use_dual_reference_features:
                base_edge = self._edge_strength(current_base)
                gen_edge = self._edge_strength(current_gen)
                base_texture = self._texture_complexity(current_base)
                gen_texture = self._texture_complexity(current_gen)
                feature_parts = [
                    current_base,
                    current_gen,
                    diff,
                ]
                if self.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([base_edge, gen_edge, base_texture, gen_texture, prev_output])
                features = torch.cat(feature_parts, dim=1)
            else:
                edge = self._edge_strength(current_base)
                texture = self._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if self.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([edge, texture, prev_output])
                features = torch.cat(feature_parts, dim=1)
            features = self.input_proj(features)
            features = self.body(features)
            hidden = self.gru(features, hidden)
            state = self.post(hidden)

            alpha_logits = self.alpha_head(state)
            alpha_prob = torch.sigmoid(alpha_logits)
            alpha = alpha_prob.pow(self.blend_power)
            residual = torch.tanh(self.residual_head(state)) * self.residual_scale
            if self.residual_gate_head is not None:
                residual_gate = torch.sigmoid(self.residual_gate_head(state))
                residual = residual * residual_gate
            else:
                residual_gate = alpha
                residual = residual * alpha

            candidate_delta = current_gen - current_base
            if self.fusion_mode == "detail_residual":
                candidate_delta = detail_delta

            fused = torch.clamp(current_base + alpha * candidate_delta + residual, 0.0, 1.0)

            prev_output = fused
            fused_frames.append(fused)
            alpha_maps.append(alpha)
            alpha_probs.append(alpha_prob)
            alpha_logits_list.append(alpha_logits)
            residuals.append(residual)
            residual_gates.append(residual_gate)

        return {
            "fused": torch.stack(fused_frames, dim=1),
            "alpha": torch.stack(alpha_maps, dim=1),
            "alpha_prob": torch.stack(alpha_probs, dim=1),
            "alpha_logits": torch.stack(alpha_logits_list, dim=1),
            "residual": torch.stack(residuals, dim=1),
            "residual_gate": torch.stack(residual_gates, dim=1),
        }


class MotionCompensatedFusionNet(LearnableTemporalFusionNet):
    def __init__(
        self,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        residual_scale: float = 0.01,
        alpha_bias: float = -5.0,
        blend_power: float = 2.0,
        fusion_mode: str = "detail_residual",
        use_dual_reference_features: bool = True,
        gated_residual: bool = True,
        use_detail_delta_features: bool = True,
        flow_hidden_channels: int = 32,
        max_flow: float = 24.0,
    ) -> None:
        super().__init__(
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            residual_scale=residual_scale,
            alpha_bias=alpha_bias,
            blend_power=blend_power,
            fusion_mode=fusion_mode,
            use_dual_reference_features=use_dual_reference_features,
            gated_residual=gated_residual,
            use_detail_delta_features=use_detail_delta_features,
        )
        self.flow_hidden_channels = flow_hidden_channels
        self.max_flow = max_flow
        self.flow_net = nn.Sequential(
            nn.Conv2d(6, flow_hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(flow_hidden_channels, flow_hidden_channels, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(flow_hidden_channels, 2, 3, padding=1),
        )

    def estimate_flow(self, prev_base: torch.Tensor, current_base: torch.Tensor) -> torch.Tensor:
        flow_logits = self.flow_net(torch.cat([prev_base, current_base], dim=1))
        return torch.tanh(flow_logits) * self.max_flow

    def forward(self, base: torch.Tensor, gen: torch.Tensor) -> dict[str, torch.Tensor]:
        if base.ndim != 5 or gen.ndim != 5:
            raise ValueError("Expected base and gen tensors with shape [B, T, C, H, W].")
        if base.shape != gen.shape:
            raise ValueError(f"Shape mismatch: {base.shape} vs {gen.shape}")

        batch, num_frames, _, height, width = base.shape
        hidden = base.new_zeros(batch, self.hidden_channels, height, width)
        prev_output = base[:, 0]
        prev_base = base[:, 0]
        zero_flow = base.new_zeros(batch, 2, height, width)

        fused_frames: list[torch.Tensor] = []
        alpha_maps: list[torch.Tensor] = []
        alpha_probs: list[torch.Tensor] = []
        alpha_logits_list: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []
        residual_gates: list[torch.Tensor] = []
        flow_fields: list[torch.Tensor] = []
        warped_prev_outputs: list[torch.Tensor] = []

        for frame_idx in range(num_frames):
            current_base = base[:, frame_idx]
            current_gen = gen[:, frame_idx]

            if frame_idx == 0:
                flow = zero_flow
                warped_hidden = hidden
                warped_prev_output = prev_output
            else:
                flow = self.estimate_flow(prev_base, current_base)
                warped_hidden = warp_with_flow(hidden, flow)
                warped_prev_output = warp_with_flow(prev_output, flow)

            diff = torch.abs(current_gen - current_base)
            detail_delta = self._high_frequency(current_gen) - self._high_frequency(current_base)

            if self.use_dual_reference_features:
                base_edge = self._edge_strength(current_base)
                gen_edge = self._edge_strength(current_gen)
                base_texture = self._texture_complexity(current_base)
                gen_texture = self._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if self.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([base_edge, gen_edge, base_texture, gen_texture, warped_prev_output])
                features = torch.cat(feature_parts, dim=1)
            else:
                edge = self._edge_strength(current_base)
                texture = self._texture_complexity(current_gen)
                feature_parts = [current_base, current_gen, diff]
                if self.use_detail_delta_features:
                    feature_parts.append(detail_delta)
                feature_parts.extend([edge, texture, warped_prev_output])
                features = torch.cat(feature_parts, dim=1)

            features = self.input_proj(features)
            features = self.body(features)
            hidden = self.gru(features, warped_hidden)
            state = self.post(hidden)

            alpha_logits = self.alpha_head(state)
            alpha_prob = torch.sigmoid(alpha_logits)
            alpha = alpha_prob.pow(self.blend_power)
            residual = torch.tanh(self.residual_head(state)) * self.residual_scale
            if self.residual_gate_head is not None:
                residual_gate = torch.sigmoid(self.residual_gate_head(state))
                residual = residual * residual_gate
            else:
                residual_gate = alpha
                residual = residual * alpha

            candidate_delta = current_gen - current_base
            if self.fusion_mode == "detail_residual":
                candidate_delta = detail_delta

            fused = torch.clamp(current_base + alpha * candidate_delta + residual, 0.0, 1.0)

            prev_output = fused
            prev_base = current_base
            fused_frames.append(fused)
            alpha_maps.append(alpha)
            alpha_probs.append(alpha_prob)
            alpha_logits_list.append(alpha_logits)
            residuals.append(residual)
            residual_gates.append(residual_gate)
            flow_fields.append(flow)
            warped_prev_outputs.append(warped_prev_output)

        return {
            "fused": torch.stack(fused_frames, dim=1),
            "alpha": torch.stack(alpha_maps, dim=1),
            "alpha_prob": torch.stack(alpha_probs, dim=1),
            "alpha_logits": torch.stack(alpha_logits_list, dim=1),
            "residual": torch.stack(residuals, dim=1),
            "residual_gate": torch.stack(residual_gates, dim=1),
            "flow": torch.stack(flow_fields, dim=1),
            "warped_prev_output": torch.stack(warped_prev_outputs, dim=1),
        }
