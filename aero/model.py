from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Snake(nn.Module):
    """Snake activation with official-style exponential alpha init."""

    def __init__(self, channels: int, dims: int, axis: str = "channel") -> None:
        super().__init__()  # Initialize the module.
        if axis == "frequency":  # Official DConv uses frequency-wise Snake.
            shape = (1, 1, 1, channels)  # Broadcast over batch, hidden, and time.
        else:  # Other uses keep channel-wise Snake.
            shape = (1, channels) + (1,) * (dims - 2)  # Build channel broadcast shape.
        alpha = torch.empty(shape)  # Allocate alpha values.
        alpha.exponential_(0.1)  # Match official random alpha init.
        self.alpha = nn.Parameter(alpha)  # Register trainable alpha.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.clamp_min(1e-6)  # Avoid division by zero.
        return x + torch.sin(alpha * x).pow(2) / alpha  # Apply Snake.


class LayerScale(nn.Module):
    """Small learnable residual scale."""

    def __init__(self, channels: int, init: float, dims: int) -> None:
        super().__init__()  # Initialize the module.
        shape = (1, channels) + (1,) * (dims - 2)  # Build broadcast shape.
        self.scale = nn.Parameter(torch.full(shape, init))  # Store scale.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale  # Scale residual branch.


class ScaledEmbedding(nn.Module):
    """Embedding layer with official-style output scaling."""

    def __init__(self, num_embeddings: int, embedding_dim: int, scale: float = 10.0) -> None:
        super().__init__()  # Initialize the module.
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)  # Store learned table.
        self.embedding.weight.data /= scale  # Keep initial effective scale stable.
        self.scale = scale  # Store output scale.

    def forward(self, indexes: torch.Tensor) -> torch.Tensor:
        return self.embedding(indexes) * self.scale  # Return scaled embeddings.


class FrameNorm1d(nn.Module):
    """Normalize each time frame without using future frames."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()  # Initialize the module.
        self.eps = eps  # Store the small value used to avoid division by zero.
        self.weight = nn.Parameter(torch.ones(1, channels, 1))  # Learn one scale per channel.
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))  # Learn one bias per channel.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)  # Average channels inside each time frame only.
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)  # Compute per-frame channel variance.
        y = (x - mean) * torch.rsqrt(var + self.eps)  # Normalize without reducing over time.
        return y * self.weight + self.bias  # Apply the learnable scale and bias.


class FrameNorm2d(nn.Module):
    """Normalize [B, C, F, T] features per time frame."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()  # Initialize the module.
        self.eps = eps  # Store the small value used to avoid division by zero.
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))  # Learn one scale per channel.
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))  # Learn one bias per channel.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2), keepdim=True)  # Average channel/frequency inside each time frame.
        var = (x - mean).pow(2).mean(dim=(1, 2), keepdim=True)  # Avoid any time-axis reduction.
        y = (x - mean) * torch.rsqrt(var + self.eps)  # Normalize each frame independently.
        return y * self.weight + self.bias  # Apply the learnable scale and bias.


class CausalConv1d(nn.Module):
    """1-D convolution that pads only the past side of time."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()  # Initialize the module.
        self.left = dilation * (kernel_size - 1)  # Count how many past frames the kernel needs.
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)  # Store raw conv.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left > 0:  # A kernel wider than one frame needs past padding.
            x = F.pad(x, (self.left, 0))  # Add zeros before the sequence, never after it.
        return self.conv(x)  # Convolve using current and past frames only.

    def forward_step(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")  # Fail clearly.
        if self.left == 0:  # A 1-frame kernel does not need a history buffer.
            return self.conv(x), None  # Return the current output and no state.
        if state is None:  # The first frame has no real history.
            state = x.new_zeros(x.shape[0], x.shape[1], self.left)  # Fill missing past with zeros.
        context = torch.cat([state, x], dim=-1)  # Append the current frame after buffered past frames.
        y = self.conv(context)  # Run the same raw convolution as full-clip forward.
        next_state = context[..., -self.left :]  # Keep only frames needed by the next step.
        return y, next_state  # Return one output frame and the updated buffer.


class CausalConv2d(nn.Module):
    """2-D convolution with causal padding on time and symmetric padding on frequency."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int]) -> None:
        super().__init__()  # Initialize the module.
        if isinstance(kernel_size, int):  # Accept the same shorthand as nn.Conv2d.
            kernel_size = (kernel_size, kernel_size)  # Expand it to [frequency, time].
        self.freq_pad = kernel_size[0] // 2  # Frequency padding is allowed because it is not time.
        self.time_left = kernel_size[1] - 1  # Time padding must be placed only on the past side.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)  # Store raw conv.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.time_left, 0, self.freq_pad, self.freq_pad))  # Pad past time and frequency.
        return self.conv(x)  # Convolve without adding future frames.

    def forward_step(self, x: torch.Tensor, state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")  # Fail clearly.
        if self.time_left == 0:  # A time kernel of one needs no temporal state.
            padded = F.pad(x, (0, 0, self.freq_pad, self.freq_pad))  # Pad only frequency.
            return self.conv(padded), None  # Return output and no state.
        if state is None:  # The first frame has no real temporal history.
            shape = (x.shape[0], x.shape[1], x.shape[2], self.time_left)  # Match [B, C, F, T].
            state = x.new_zeros(shape)  # Fill missing past with zeros.
        context = torch.cat([state, x], dim=-1)  # Append current frame after buffered past frames.
        padded = F.pad(context, (0, 0, self.freq_pad, self.freq_pad))  # Pad frequency exactly like full forward.
        y = self.conv(padded)  # Run the same raw convolution as full-clip forward.
        next_state = context[..., -self.time_left :]  # Keep only frames needed by the next step.
        return y, next_state  # Return one output frame and the updated buffer.


def _frame_norm2d(channels: int, enabled: bool, _groups: int) -> nn.Module:
    if enabled:  # Keep the existing config switch.
        return FrameNorm2d(channels)  # Normalize each time frame independently.
    return nn.Identity()  # Keep layer as identity when normalization is disabled.


class FTB(nn.Module):
    """Frequency Transformer Block with causal temporal mixing."""

    def __init__(self, input_dim: int, in_channel: int, r_channel: int = 5) -> None:
        super().__init__()  # Initialize the module.
        self.input_dim = input_dim  # Store expected frequency bins.
        self.conv2d = nn.Conv2d(in_channel, r_channel, kernel_size=1)  # Reduce channels.
        self.norm2d = FrameNorm2d(r_channel)  # Normalize without using other time frames.
        self.conv1d = CausalConv1d(r_channel * input_dim, in_channel, kernel_size=9)  # Mix current/past frames only.
        self.norm1d = FrameNorm1d(in_channel)  # Normalize each temporal gate frame independently.
        self.linear = nn.Linear(input_dim, input_dim, bias=False)  # Mix frequency bins.
        self.out = nn.Conv2d(in_channel * 2, in_channel, kernel_size=1)  # Fuse features.
        self.out_norm = FrameNorm2d(in_channel)  # Normalize fused output per time frame.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape  # Read feature shape.
        if f != self.input_dim:  # Ensure fixed frequency size.
            raise ValueError(f"Expected frequency dim {self.input_dim}, got {f}")  # Fail clearly.
        y = F.relu(self.norm2d(self.conv2d(x)))  # Build reduced feature map.
        y = y.reshape(b, -1, t)  # Collapse channel and frequency.
        y = F.relu(self.norm1d(self.conv1d(y)))  # Build causal temporal gate.
        y = y.reshape(b, c, 1, t)  # Broadcast gate over frequency.
        y = x * y  # Apply elementwise gate.
        y = self.linear(y.transpose(2, 3)).transpose(2, 3)  # Mix frequency bins.
        y = torch.cat([x, y], dim=1)  # Concatenate original and transformed features.
        return F.relu(self.out_norm(self.out(y)))  # Fuse to original width.

    def forward_step(self, x: torch.Tensor, state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        b, c, f, t = x.shape  # Read feature shape.
        if t != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {t}")  # Fail clearly.
        if f != self.input_dim:  # Ensure fixed frequency size.
            raise ValueError(f"Expected frequency dim {self.input_dim}, got {f}")  # Fail clearly.
        state = state or {}  # Use an empty state on the first frame.
        y = F.relu(self.norm2d(self.conv2d(x)))  # Build reduced feature map for the current frame.
        y = y.reshape(b, -1, t)  # Collapse channel and frequency.
        y, conv_state = self.conv1d.forward_step(y, state.get("conv1d"))  # Run causal temporal gate one frame.
        y = F.relu(self.norm1d(y))  # Normalize the gate without using time context.
        y = y.reshape(b, c, 1, t)  # Broadcast gate over frequency.
        y = x * y  # Apply elementwise gate.
        y = self.linear(y.transpose(2, 3)).transpose(2, 3)  # Mix frequency bins.
        y = torch.cat([x, y], dim=1)  # Concatenate original and transformed features.
        out = F.relu(self.out_norm(self.out(y)))  # Fuse to original width.
        return out, {"conv1d": conv_state}  # Return output frame and updated gate buffer.


class CausalLSTMBlock(nn.Module):
    """Unidirectional LSTM block used inside causal DConv layers."""

    def __init__(self, channels: int) -> None:
        super().__init__()  # Initialize the module.
        self.lstm = nn.LSTM(channels, channels, num_layers=2, batch_first=True)  # Run only left-to-right recurrence.
        self.proj = nn.Linear(channels, channels)  # Project unidirectional output.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)  # Convert [B, C, T] to [B, T, C].
        y, _ = self.lstm(y)  # Run causal recurrent modeling.
        y = self.proj(y).transpose(1, 2)  # Restore [B, C, T].
        return x + y  # Add recurrent residual.

    def forward_step(self, x: torch.Tensor, state=None) -> tuple[torch.Tensor, object]:
        if x.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")  # Fail clearly.
        y = x.transpose(1, 2)  # Convert [B, C, 1] to [B, 1, C].
        y, next_state = self.lstm(y, state)  # Run one recurrent step with buffered hidden state.
        y = self.proj(y).transpose(1, 2)  # Restore [B, C, 1].
        return x + y, next_state  # Return residual output and updated hidden state.


class CausalMambaBlock(nn.Module):
    """Residual causal Mamba block with explicit incremental state handling."""

    def __init__(self, channels: int, d_state: int, d_conv: int, expand: int) -> None:
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise RuntimeError(
                "Mamba layers require the optional 'mamba-ssm' package. "
                "Install it in the CUDA training environment with "
                "`pip install mamba-ssm --no-build-isolation`."
            ) from exc
        self.norm = nn.RMSNorm(channels)
        self.mamba = Mamba(d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x.transpose(1, 2))  # Convert [B,C,T] to the Mamba [B,T,C] layout.
        y = self.mamba(y)  # Run the full causal sequence with the fused training path.
        return x + y.transpose(1, 2)  # Restore [B,C,T] and keep a residual path.

    def forward_step(
        self,
        x: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.shape[-1] != 1:
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")
        y = self.norm(x.transpose(1, 2))  # Convert [B,C,1] to [B,1,C].
        if state is None:
            if not hasattr(self.mamba, "allocate_inference_cache"):
                raise RuntimeError("Installed mamba-ssm does not expose allocate_inference_cache().")
            conv_state, ssm_state = self.mamba.allocate_inference_cache(
                batch_size=y.shape[0],
                max_seqlen=1,
            )
        else:
            conv_state = state["conv_state"]
            ssm_state = state["ssm_state"]
        if not hasattr(self.mamba, "step"):
            raise RuntimeError("Installed mamba-ssm does not expose the incremental step() API.")
        y, conv_state, ssm_state = self.mamba.step(y, conv_state, ssm_state)
        out = x + y.transpose(1, 2)
        return out, {"conv_state": conv_state, "ssm_state": ssm_state}


class LocalState(nn.Module):
    """LocalState attention with an explicit future-frame mask."""

    def __init__(self, channels: int, heads: int = 4, nfreqs: int = 0, ndecay: int = 4) -> None:
        super().__init__()  # Initialize the module.
        if channels % heads != 0:  # Heads must split channels evenly.
            raise ValueError(f"channels={channels} must be divisible by heads={heads}")  # Fail clearly.
        self.heads = heads  # Store head count.
        self.head_dim = channels // heads  # Store per-head width.
        self.nfreqs = nfreqs  # Store optional frequency bias count.
        self.ndecay = ndecay  # Store decay bias count.
        self.content = nn.Conv1d(channels, channels, kernel_size=1)  # Project values.
        self.query = nn.Conv1d(channels, channels, kernel_size=1)  # Project queries.
        self.key = nn.Conv1d(channels, channels, kernel_size=1)  # Project keys.
        self.query_freqs = nn.Conv1d(channels, heads * nfreqs, kernel_size=1) if nfreqs > 0 else None  # Optional frequency query.
        self.query_decay = nn.Conv1d(channels, heads * ndecay, kernel_size=1) if ndecay > 0 else None  # Optional decay query.
        if self.query_decay is not None:  # Match official decay init.
            self.query_decay.weight.data.mul_(0.01)  # Keep initial decay weights small.
            self.query_decay.bias.data.fill_(-2.0)  # Bias decay query negative.
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)  # Project merged output.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape  # Read sequence shape.
        indexes = torch.arange(t, device=x.device)  # Build time indexes.
        delta = indexes[:, None] - indexes[None, :]  # Positive values mean key time is in the future.
        delta_f = delta.float()  # Convert distances to float.
        queries = self.query(x).view(b, self.heads, self.head_dim, t)  # Build queries.
        keys = self.key(x).view(b, self.heads, self.head_dim, t)  # Build keys.
        dots = torch.einsum("bhct,bhcs->bhts", keys, queries)  # Compute content logits.
        dots = dots / (self.head_dim**0.5)  # Scale content logits.
        if self.query_freqs is not None:  # Add optional frequency bias.
            periods = torch.arange(1, self.nfreqs + 1, device=x.device, dtype=x.dtype)  # Build periods.
            freq_kernel = torch.cos(2 * torch.pi * delta_f.to(x.dtype).unsqueeze(0) / periods[:, None, None])  # Build cosine kernels.
            freq_q = self.query_freqs(x).view(b, self.heads, self.nfreqs, t) / (self.nfreqs**0.5)  # Build frequency query.
            dots = dots + torch.einsum("fts,bhfs->bhts", freq_kernel, freq_q)  # Add frequency logits.
        if self.query_decay is not None:  # Add learned decay bias.
            decays = torch.arange(1, self.ndecay + 1, device=x.device, dtype=x.dtype)  # Build decay slopes.
            decay_q = self.query_decay(x).view(b, self.heads, self.ndecay, t)  # Build decay query.
            decay_q = torch.sigmoid(decay_q) / 2  # Bound decay query.
            decay_kernel = -decays.view(-1, 1, 1) * delta_f.abs().to(x.dtype) / (self.ndecay**0.5)  # Build decay kernels.
            dots = dots + torch.einsum("fts,bhfs->bhts", decay_kernel, decay_q)  # Add decay logits.
        future = delta > 0  # Mark key frames that occur after each query frame.
        dots = dots.masked_fill(future.view(1, 1, t, t), torch.finfo(dots.dtype).min)  # Hide future keys.
        weights = dots.softmax(dim=2)  # Normalize over key/time index.
        content = self.content(x).view(b, self.heads, self.head_dim, t)  # Build content values.
        result = torch.einsum("bhts,bhct->bhcs", weights, content)  # Aggregate values.
        result = result.reshape(b, c, t)  # Merge heads.
        return x + self.proj(result)  # Add projected attention residual.

    def forward_step(self, x: torch.Tensor, state: dict[str, torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, c, t = x.shape  # Read sequence shape.
        if t != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {t}")  # Fail clearly.
        query = self.query(x).view(b, self.heads, self.head_dim, 1)  # Build current query.
        key = self.key(x).view(b, self.heads, self.head_dim, 1)  # Build current key.
        value = self.content(x).view(b, self.heads, self.head_dim, 1)  # Build current value.
        if state is None:  # The first frame has no cached attention memory.
            keys = key  # Start the key buffer with the current frame.
            values = value  # Start the value buffer with the current frame.
        else:  # Later frames reuse all past keys and values.
            keys = torch.cat([state["keys"], key], dim=-1)  # Append current key after past keys.
            values = torch.cat([state["values"], value], dim=-1)  # Append current value after past values.
        key_count = keys.shape[-1]  # Count past frames plus the current frame.
        delta = torch.arange(1 - key_count, 1, device=x.device)  # Build key-current distances.
        delta_f = delta.float().view(1, key_count, 1)  # Match full forward's float distance tensor.
        dots = torch.einsum("bhct,bhcs->bhts", keys, query)  # Compute content logits.
        dots = dots / (self.head_dim**0.5)  # Scale content logits.
        if self.query_freqs is not None:  # Add optional frequency bias.
            periods = torch.arange(1, self.nfreqs + 1, device=x.device, dtype=x.dtype)  # Build periods.
            freq_kernel = torch.cos(2 * torch.pi * delta_f.to(x.dtype).unsqueeze(0) / periods[:, None, None])  # Build cosine kernels.
            freq_q = self.query_freqs(x).view(b, self.heads, self.nfreqs, 1) / (self.nfreqs**0.5)  # Build current frequency query.
            dots = dots + torch.einsum("fts,bhfs->bhts", freq_kernel, freq_q)  # Add frequency logits.
        if self.query_decay is not None:  # Add learned decay bias.
            decays = torch.arange(1, self.ndecay + 1, device=x.device, dtype=x.dtype)  # Build decay slopes.
            decay_q = self.query_decay(x).view(b, self.heads, self.ndecay, 1)  # Build current decay query.
            decay_q = torch.sigmoid(decay_q) / 2  # Bound decay query.
            decay_kernel = -decays.view(-1, 1, 1) * delta_f.abs().to(x.dtype) / (self.ndecay**0.5)  # Build decay kernels.
            dots = dots + torch.einsum("fts,bhfs->bhts", decay_kernel, decay_q)  # Add decay logits.
        weights = dots.softmax(dim=2)  # Normalize only over cached past/current keys.
        result = torch.einsum("bhts,bhct->bhcs", weights, values)  # Aggregate cached values.
        result = result.reshape(b, c, 1)  # Merge heads for the current frame.
        out = x + self.proj(result)  # Add projected attention residual.
        return out, {"keys": keys, "values": values}  # Return output frame and updated attention memory.


class DConvSubLayer(nn.Module):
    """One compressed residual DConv sublayer."""

    def __init__(
        self,
        channels: int,
        hidden: int,
        freq_dim: int,
        dilation: int,
        use_lstm: bool,
        use_attn: bool,
        use_mamba: bool,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        init: float,
    ) -> None:
        super().__init__()  # Initialize the module.
        if use_mamba and (use_lstm or use_attn):
            raise ValueError("A DConv sublayer cannot enable Mamba together with LSTM or LocalState.")
        self.hidden = hidden  # Store hidden width for reshape.
        self.freq_dim = freq_dim  # Store expected frequency width.
        self.use_mamba = use_mamba
        self.conv1 = CausalConv1d(channels, hidden, kernel_size=3, dilation=dilation)  # Compress with past-only dilation.
        self.norm1 = FrameNorm1d(hidden)  # Normalize compressed features per time frame.
        self.snake = Snake(freq_dim, dims=4, axis="frequency")  # Apply frequency-wise Snake.
        if use_mamba:
            self.mamba = CausalMambaBlock(hidden, mamba_d_state, mamba_d_conv, mamba_expand)
        else:
            self.lstm = CausalLSTMBlock(hidden) if use_lstm else nn.Identity()  # Add optional causal LSTM.
            self.local = LocalState(hidden) if use_attn else nn.Identity()  # Add optional causal LocalState.
        self.conv2 = nn.Conv1d(hidden, channels * 2, kernel_size=1)  # Expand for GLU.
        self.norm2 = FrameNorm1d(channels * 2)  # Normalize GLU input per time frame.
        self.scale = LayerScale(channels, init=init, dims=3)  # Scale residual update.

    def forward(self, x: torch.Tensor, batch: int, freq: int) -> torch.Tensor:
        y = self.conv1(x)  # Run compressed conv.
        y = self.norm1(y)  # Normalize compressed features.
        if freq != self.freq_dim:  # The frequency-wise Snake expects a fixed width.
            raise ValueError(f"Expected DConv frequency dim {self.freq_dim}, got {freq}")  # Fail clearly.
        y = y.reshape(batch, freq, self.hidden, y.shape[-1])  # Restore frequency structure.
        y = y.permute(0, 2, 3, 1).contiguous()  # Move frequency to the last axis.
        y = self.snake(y)  # Apply frequency-wise Snake.
        y = y.permute(0, 3, 1, 2).reshape(batch * freq, self.hidden, y.shape[2])  # Flatten again.
        if self.use_mamba:
            y = self.mamba(y)  # Replace the LSTM and unbounded LocalState pair with one Mamba block.
        else:
            y = self.lstm(y)  # Run optional recurrent block.
            y = self.local(y)  # Run optional attention block.
        y = F.glu(self.norm2(self.conv2(y)), dim=1)  # Gate back to original width.
        return x + self.scale(y)  # Add scaled residual.

    def forward_step(self, x: torch.Tensor, batch: int, freq: int, state: dict[str, object] | None = None) -> tuple[torch.Tensor, dict[str, object]]:
        if x.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")  # Fail clearly.
        if freq != self.freq_dim:  # The frequency-wise Snake expects a fixed width.
            raise ValueError(f"Expected DConv frequency dim {self.freq_dim}, got {freq}")  # Fail clearly.
        state = state or {}  # Use empty buffers on the first frame.
        y, conv_state = self.conv1.forward_step(x, state.get("conv1"))  # Run compressed causal conv one frame.
        y = self.norm1(y)  # Normalize compressed features.
        y = y.reshape(batch, freq, self.hidden, y.shape[-1])  # Restore frequency structure.
        y = y.permute(0, 2, 3, 1).contiguous()  # Move frequency to the last axis.
        y = self.snake(y)  # Apply frequency-wise Snake.
        y = y.permute(0, 3, 1, 2).reshape(batch * freq, self.hidden, y.shape[2])  # Flatten again.
        if self.use_mamba:
            y, mamba_state = self.mamba.forward_step(y, state.get("mamba"))
            sequence_state = {"mamba": mamba_state}
        else:
            if isinstance(self.lstm, CausalLSTMBlock):  # Optional LSTM needs recurrent state.
                y, lstm_state = self.lstm.forward_step(y, state.get("lstm"))  # Run one recurrent step.
            else:  # Some layers do not use LSTM.
                y = self.lstm(y)  # Keep identity behavior.
                lstm_state = None  # Store no LSTM state.
            if isinstance(self.local, LocalState):  # Optional LocalState needs attention memory.
                y, local_state = self.local.forward_step(y, state.get("local"))  # Run one attention step.
            else:  # Some layers do not use attention.
                y = self.local(y)  # Keep identity behavior.
                local_state = None  # Store no attention state.
            sequence_state = {"lstm": lstm_state, "local": local_state}
        y = F.glu(self.norm2(self.conv2(y)), dim=1)  # Gate back to original width.
        out = x + self.scale(y)  # Add scaled residual.
        return out, {"conv1": conv_state, **sequence_state}  # Return output and sequence state.


class DConv(nn.Module):
    """Compressed residual branch stack over time for each frequency bin."""

    def __init__(
        self,
        channels: int,
        freq_dim: int,
        comp: int,
        depth: int,
        use_lstm: bool,
        use_attn: bool,
        use_mamba: bool,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        init: float,
    ) -> None:
        super().__init__()  # Initialize the module.
        hidden = channels // comp  # Compute compressed width.
        self.layers = nn.ModuleList(  # Store dilated residual layers.
            DConvSubLayer(
                channels,
                hidden,
                freq_dim,
                dilation=2**idx,
                use_lstm=use_lstm,
                use_attn=use_attn,
                use_mamba=use_mamba,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                init=init,
            )
            for idx in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, t = x.shape  # Read feature shape.
        y = x.permute(0, 2, 1, 3).reshape(b * f, c, t)  # Treat each frequency bin as a sequence.
        for layer in self.layers:  # Apply each sublayer.
            y = layer(y, b, f)  # Update sequence features.
        return y.reshape(b, f, c, t).permute(0, 2, 1, 3).contiguous()  # Restore [B, C, F, T].

    def forward_step(self, x: torch.Tensor, state: list[object] | None = None) -> tuple[torch.Tensor, list[object]]:
        b, c, f, t = x.shape  # Read feature shape.
        if t != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {t}")  # Fail clearly.
        y = x.permute(0, 2, 1, 3).reshape(b * f, c, t)  # Treat each frequency bin as a sequence.
        state = state or [None] * len(self.layers)  # Create one state slot per DConv layer.
        next_state = []  # Collect updated DConv layer states.
        for layer, layer_state in zip(self.layers, state):  # Apply each sublayer with its own buffers.
            y, layer_state = layer.forward_step(y, b, f, layer_state)  # Update one frame.
            next_state.append(layer_state)  # Save updated buffers.
        out = y.reshape(b, f, c, t).permute(0, 2, 1, 3).contiguous()  # Restore [B, C, F, 1].
        return out, next_state  # Return output frame and updated DConv buffers.


class EncLayer(nn.Module):
    """Official-style AERO encoder layer."""

    def __init__(
        self,
        index: int,
        in_channels: int,
        out_channels: int,
        input_dim: int,
        stride: int,
        norm_enabled: bool,
        norm_groups: int,
        dconv_comp: int,
        dconv_depth: int,
        dconv_lstm: int,
        dconv_time_attn: int,
        dconv_sequence_model: str,
        dconv_sequence_starts: int,
        mamba_d_state: int,
        mamba_d_conv: int,
        mamba_expand: int,
        dconv_init: float,
    ) -> None:
        super().__init__()  # Initialize the module.
        self.pre = nn.Conv2d(in_channels, out_channels, kernel_size=1) if index == 0 else nn.Identity()  # E0 preconv.
        ftb_channels = out_channels if index == 0 else in_channels  # Select FTB channel count.
        self.ftb = FTB(input_dim=input_dim, in_channel=ftb_channels)  # Apply FTB.
        pad = (8 - stride) // 2  # Compute official padding.
        self.down = nn.Conv2d(ftb_channels, out_channels, kernel_size=(8, 1), stride=(stride, 1), padding=(pad, 0))  # Downsample frequency.
        self.norm = _frame_norm2d(out_channels, norm_enabled, norm_groups)  # Apply optional frame norm.
        self.act = nn.GELU()  # Apply GELU.
        output_dim = input_dim // stride  # Compute output frequency width.
        use_mamba = dconv_sequence_model == "mamba" and index >= dconv_sequence_starts
        use_lstm = dconv_sequence_model == "legacy" and index >= dconv_lstm
        use_attn = dconv_sequence_model == "legacy" and index >= dconv_time_attn
        self.dconv = DConv(
            out_channels,
            output_dim,
            dconv_comp,
            dconv_depth,
            use_lstm,
            use_attn,
            use_mamba,
            mamba_d_state,
            mamba_d_conv,
            mamba_expand,
            dconv_init,
        )  # Apply the selected temporal sequence block inside DConv.
        self.rewrite = CausalConv2d(out_channels, out_channels * 2, kernel_size=3)  # Rewrite encoder output causally.
        self.rewrite_norm = _frame_norm2d(out_channels * 2, norm_enabled, norm_groups)  # Normalize rewrite output.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)  # Project E0 input or pass through.
        x = self.ftb(x)  # Run frequency transformer block.
        x = self.act(self.norm(self.down(x)))  # Downsample, normalize, and activate.
        x = self.dconv(x)  # Run compressed residual stack.
        return F.glu(self.rewrite_norm(self.rewrite(x)), dim=1)  # Apply encoder-end rewrite GLU.

    def forward_step(self, x: torch.Tensor, state: dict[str, object] | None = None) -> tuple[torch.Tensor, dict[str, object]]:
        if x.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError(f"Expected one time frame, got {x.shape[-1]}")  # Fail clearly.
        state = state or {}  # Use empty buffers on the first frame.
        x = self.pre(x)  # Project E0 input or pass through.
        x, ftb_state = self.ftb.forward_step(x, state.get("ftb"))  # Run FTB one frame.
        x = self.act(self.norm(self.down(x)))  # Downsample, normalize, and activate.
        x, dconv_state = self.dconv.forward_step(x, state.get("dconv"))  # Run DConv one frame.
        y, rewrite_state = self.rewrite.forward_step(x, state.get("rewrite"))  # Run causal rewrite one frame.
        out = F.glu(self.rewrite_norm(y), dim=1)  # Apply encoder-end rewrite GLU.
        return out, {"ftb": ftb_state, "dconv": dconv_state, "rewrite": rewrite_state}  # Return output and buffers.


class DecLayer(nn.Module):
    """Official-style AERO decoder layer."""

    def __init__(self, chin: int, out_channels: int, stride: int, norm_enabled: bool, norm_groups: int, last: bool) -> None:
        super().__init__()  # Initialize the module.
        self.pad = (8 - stride) // 2  # Store crop size.
        self.rewrite = CausalConv2d(chin, chin * 2, kernel_size=3)  # Rewrite concatenated features causally.
        self.norm1 = _frame_norm2d(chin * 2, norm_enabled, norm_groups)  # Normalize rewrite output.
        self.up = nn.ConvTranspose2d(chin, out_channels, kernel_size=(8, 1), stride=(stride, 1))  # Upsample frequency.
        self.norm2 = _frame_norm2d(out_channels, norm_enabled and not last, norm_groups)  # Normalize decoder output.
        self.act = nn.Identity() if last else nn.GELU()  # Skip final activation.

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, skip], dim=1)  # Concatenate decoder state and skip.
        x = F.glu(self.norm1(self.rewrite(x)), dim=1)  # Apply rewrite GLU.
        x = self.up(x)  # Upsample frequency.
        if self.pad > 0:  # Crop fixed frequency padding.
            x = x[..., self.pad : -self.pad, :]
        x = self.norm2(x)  # Apply optional norm.
        return self.act(x)  # Apply optional GELU.

    def forward_step(self, x: torch.Tensor, skip: torch.Tensor, state: dict[str, object] | None = None) -> tuple[torch.Tensor, dict[str, object]]:
        if x.shape[-1] != 1 or skip.shape[-1] != 1:  # Streaming mode receives exactly one frame.
            raise ValueError("Expected one time frame for decoder input and skip")  # Fail clearly.
        state = state or {}  # Use empty buffers on the first frame.
        x = torch.cat([x, skip], dim=1)  # Concatenate decoder state and skip.
        y, rewrite_state = self.rewrite.forward_step(x, state.get("rewrite"))  # Run causal rewrite one frame.
        x = F.glu(self.norm1(y), dim=1)  # Apply rewrite GLU.
        x = self.up(x)  # Upsample frequency.
        if self.pad > 0:  # Crop fixed frequency padding.
            x = x[..., self.pad : -self.pad, :]  # Match full-clip decoder crop.
        x = self.norm2(x)  # Apply optional norm.
        return self.act(x), {"rewrite": rewrite_state}  # Return output frame and updated buffer.


class Aero(nn.Module):
    """Causal AERO generator using the configured spectral upsampling task."""

    def __init__(
        self,
        base_channels: int = 48,
        growth: int = 2,
        depth: int = 4,
        strides: list[int] | None = None,
        input_dim: int = 256,
        dconv_comp: int = 4,
        dconv_depth: int = 2,
        dconv_lstm: int = 2,
        dconv_time_attn: int = 2,
        dconv_sequence_model: str = "legacy",
        dconv_sequence_starts: int | None = None,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        dconv_init: float = 1e-3,
        norm_starts: int = 2,
        norm_groups: int = 4,
        output_mode: str = "full",
    ) -> None:
        super().__init__()  # Initialize the module.
        if output_mode not in {"full", "residual"}:
            raise ValueError(f"output_mode must be 'full' or 'residual', got {output_mode!r}")
        if dconv_sequence_model not in {"legacy", "mamba"}:
            raise ValueError(
                "dconv_sequence_model must be 'legacy' or 'mamba', "
                f"got {dconv_sequence_model!r}"
            )
        if dconv_sequence_starts is None:
            dconv_sequence_starts = dconv_lstm
        if not 0 <= dconv_sequence_starts <= depth:
            raise ValueError(
                f"dconv_sequence_starts must be between 0 and depth={depth}, "
                f"got {dconv_sequence_starts}"
            )
        if min(mamba_d_state, mamba_d_conv, mamba_expand) <= 0:
            raise ValueError("Mamba d_state, d_conv, and expand values must be positive.")
        self.output_mode = output_mode
        strides = strides or [4, 4, 2, 2]  # Use official frequency strides.
        channels = [base_channels * (growth**idx) for idx in range(depth)]  # Build channel schedule.
        dims = [input_dim]  # Track frequency dimensions before encoders.
        for stride in strides[:-1]:  # Compute next pre-encoder dimension.
            dims.append(dims[-1] // stride)

        self.encoders = nn.ModuleList()  # Store encoder layers.
        self.freq_emb = ScaledEmbedding(dims[1], channels[0])  # Add official frequency embedding after E0.
        in_channels = 2  # Complex-as-channels input has two channels.
        for idx, out_channels in enumerate(channels):  # Build encoder stack.
            self.encoders.append(  # Add one encoder layer.
                EncLayer(
                    idx,
                    in_channels,
                    out_channels,
                    dims[idx],
                    strides[idx],
                    idx >= norm_starts,
                    norm_groups,
                    dconv_comp,
                    dconv_depth,
                    dconv_lstm,
                    dconv_time_attn,
                    dconv_sequence_model,
                    dconv_sequence_starts,
                    mamba_d_state,
                    mamba_d_conv,
                    mamba_expand,
                    dconv_init,
                )
            )
            in_channels = out_channels  # Feed current width to next layer.

        decoder_specs = [  # Define decoder concat width, output width, stride, norm flag, and last flag.
            (channels[3] * 2, channels[2], strides[3], True, False),
            (channels[2] * 2, channels[1], strides[2], True, False),
            (channels[1] * 2, channels[0], strides[1], False, False),
            (channels[0] * 2, 2, strides[0], False, True),
        ]
        self.decoders = nn.ModuleList(  # Store decoder layers.
            DecLayer(chin, out_ch, stride, norm, norm_groups, last)
            for chin, out_ch, stride, norm, last in decoder_specs
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2), keepdim=True)  # Compute mean inside each time frame only.
        scale = x.std(dim=(1, 2), keepdim=True) + 1e-5  # Compute scale without using future frames.
        x = (x - mean) / scale  # Normalize input spectrogram.
        skips = []  # Collect U-Net skips.
        for idx, encoder in enumerate(self.encoders):  # Run encoder stack.
            x = encoder(x)  # Encode one layer.
            if idx == 0:  # Add frequency embedding after E0.
                indexes = torch.arange(x.shape[2], device=x.device)  # Build frequency indexes.
                emb = self.freq_emb(indexes).transpose(0, 1)[None, :, :, None]  # Shape embedding for [B,C,F,T].
                x = x + emb  # Add learned frequency embedding.
            skips.append(x)  # Save skip after encoder layer.
        x = torch.zeros_like(x)  # Official decoder starts from zeros plus skips.
        for decoder in self.decoders:  # Run decoder stack.
            x = decoder(x, skips.pop())  # Decode with matching skip.
        if self.output_mode == "residual":
            return x * scale  # Residuals are zero-centered and must not inherit the LR mean.
        return x * scale + mean  # De-normalize direct spectrogram prediction.

    def forward_stream_step(
        self,
        frame: torch.Tensor,
        state: dict[str, list[object]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, list[object]]]:
        """Process one spectrogram frame and return reusable fixed-size streaming state."""
        if frame.shape[-1] != 1:
            raise ValueError(f"Expected one time frame, got {frame.shape[-1]}")
        state = state or {}
        encoder_states = state.get("encoders") or [None] * len(self.encoders)
        decoder_states = state.get("decoders") or [None] * len(self.decoders)
        if len(encoder_states) != len(self.encoders) or len(decoder_states) != len(self.decoders):
            raise ValueError("Streaming state does not match the model encoder/decoder depth.")

        mean = frame.mean(dim=(1, 2), keepdim=True)  # Compute current-frame mean only.
        scale = frame.std(dim=(1, 2), keepdim=True) + 1e-5  # Compute current-frame scale only.
        frame = (frame - mean) / scale  # Normalize the current frame.
        skips = []  # Store current-frame U-Net skips.
        next_encoder_states = []  # Store updated encoder buffers.
        for idx, encoder in enumerate(self.encoders):  # Run encoder stack one frame.
            frame, enc_state = encoder.forward_step(frame, encoder_states[idx])  # Encode current frame.
            if idx == 0:  # Add frequency embedding after E0.
                indexes = torch.arange(frame.shape[2], device=frame.device)  # Build frequency indexes.
                emb = self.freq_emb(indexes).transpose(0, 1)[None, :, :, None]  # Shape embedding for [B,C,F,1].
                frame = frame + emb  # Add learned frequency embedding.
            skips.append(frame)  # Save current-frame skip.
            next_encoder_states.append(enc_state)  # Save updated encoder state.
        frame = torch.zeros_like(frame)  # Official decoder starts from zeros plus skips.
        next_decoder_states = []  # Store updated decoder buffers.
        for idx, decoder in enumerate(self.decoders):  # Run decoder stack one frame.
            frame, dec_state = decoder.forward_step(frame, skips.pop(), decoder_states[idx])  # Decode current frame.
            next_decoder_states.append(dec_state)  # Save updated decoder state.
        if self.output_mode == "residual":
            output = frame * scale  # Keep streamed residuals zero-centered.
        else:
            output = frame * scale + mean  # De-normalize the current output frame.
        return output, {"encoders": next_encoder_states, "decoders": next_decoder_states}

    def forward_stream(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []  # Store one predicted frame at a time.
        state = None
        for frame_idx in range(x.shape[-1]):  # Process the clip strictly left to right.
            output, state = self.forward_stream_step(x[..., frame_idx : frame_idx + 1], state)
            outputs.append(output)
        return torch.cat(outputs, dim=-1)  # Rebuild [B, 2, F, T] from streamed frames.


def build_model(model_config: dict) -> nn.Module:
    cfg = dict(model_config)  # Copy config to avoid caller mutation.
    name = cfg.pop("name", None)  # Read explicit model name.
    if name in {"aero_causal", "causal"}:  # Build the causal generator.
        return Aero(**cfg)
    raise ValueError("Only model.name='aero_causal' is supported.")  # Reject unsupported models.
