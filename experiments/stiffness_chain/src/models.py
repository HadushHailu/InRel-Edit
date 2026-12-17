"""Neural physical-memory and latent-edit models for the scaffolded pilot.

The learner observes palette-ordered image centroids, spatial actuator commands,
and completed visual responses. No physical parameters or graph enter these
models. Color identity and centroid extraction are explicit perception
scaffolds, not learned object discovery.

The response decoder learns a matrix for each observation horizon, conditional
on memory and current observed geometry. Multiplying that matrix by the force
imposes force linearity and an exactly zero response to zero force. This is a
known bias appropriate to this pilot's reset, linear spring simulator, not a
claim to have learned arbitrary nonlinear dynamics. Matrix entries, interaction
structure, and latent coordinates are otherwise learned.

Centroid and actuator-location coordinates are normalized to [0, 1]. Forces use
simulator units. Observed and predicted displacements use image pixels. All
floating inputs must be torch.float32; model code does not change thread limits.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


N_BODIES = 4
N_HORIZONS = 3
MEMORY_DIM = 32
TOKEN_DIM = 40


def _float32(name: str, value: torch.Tensor, tail: tuple[int, ...]) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 tensor")
    if value.ndim < len(tail) or tuple(value.shape[-len(tail):]) != tail:
        raise ValueError(f"{name} must end in shape {tail}, got {tuple(value.shape)}")


def _expand_prefix(value: torch.Tensor, batch_shape: tuple[int, ...],
                   trailing_dims: int) -> torch.Tensor:
    """Insert query axes after a matching memory/world batch prefix.

    For example [B,32] is treated as [B,1,32] for query shape [B,Q,...].
    Ordinary broadcasting remains available for singleton/shared inputs.
    """
    leading = tuple(value.shape[:-trailing_dims])
    if len(leading) < len(batch_shape) and leading == batch_shape[:len(leading)]:
        return value.reshape(leading + (1,) * (len(batch_shape) - len(leading))
                             + tuple(value.shape[-trailing_dims:]))
    return value


def body_forces_from_commands(centers: torch.Tensor,
                             commands: torch.Tensor) -> torch.Tensor:
    """Map commands [...,4] and centers [...,4,2] to body forces [...,4,2].

    Commands are [actuator_x, actuator_y, force_x, force_y]; output keeps the
    separate observed-body and xy axes rather than flattening them to eight.

    Select the nearest observed centroid. Ties use the first palette index;
    normal generated commands target distinct body centers. This function never
    receives simulator body IDs or physical connectivity.
    """
    _float32("centers", centers, (4, 2))
    _float32("commands", commands, (4,))
    shape = torch.broadcast_shapes(centers.shape[:-2], commands.shape[:-1])
    centers = centers.expand(shape + (4, 2))
    commands = commands.expand(shape + (4,))
    distance = (centers - commands[..., None, :2]).square().sum(dim=-1)
    selected = F.one_hot(distance.argmin(dim=-1), num_classes=4).to(centers.dtype)
    return selected[..., :, None] * commands[..., None, 2:]


def history_tokens(before_centers: torch.Tensor, commands: torch.Tensor,
                   observed_displacements: torch.Tensor) -> torch.Tensor:
    """Pack only completed probe observations into [...,H,40] history tokens."""
    _float32("before_centers", before_centers, (4, 2))
    _float32("commands", commands, (4,))
    _float32("observed_displacements", observed_displacements, (3, 4, 2))
    if (before_centers.ndim < 3
            or before_centers.shape[:-2] != commands.shape[:-1]
            or before_centers.shape[:-2] != observed_displacements.shape[:-3]):
        raise ValueError("history arrays must have matching batch and trial dimensions")
    forces = body_forces_from_commands(before_centers, commands)
    return torch.cat((before_centers.flatten(-2), forces.flatten(-2),
                      observed_displacements.flatten(-3)), dim=-1)


class HistoryEncoder(nn.Module):
    """Permutation-invariant encoder of completed reset-trial probes."""

    def __init__(self, memory_dim: int = MEMORY_DIM, width: int = 128):
        super().__init__()
        self.memory_dim = memory_dim
        self.token_mlp = nn.Sequential(
            nn.Linear(TOKEN_DIM, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.pool_mlp = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, memory_dim), nn.LayerNorm(memory_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        _float32("tokens", tokens, (TOKEN_DIM,))
        if tokens.ndim < 2 or tokens.shape[-2] == 0:
            raise ValueError("at least one completed history trial is required")
        return self.pool_mlp(self.token_mlp(tokens).mean(dim=-2))

    def from_observations(self, before_centers: torch.Tensor,
                          commands: torch.Tensor,
                          observed_displacements: torch.Tensor) -> torch.Tensor:
        return self(history_tokens(before_centers, commands, observed_displacements))


class ResponseDecoder(nn.Module):
    """Learn geometry-conditioned force response, without supplied mechanisms."""

    def __init__(self, memory_dim: int = MEMORY_DIM, width: int = 256):
        super().__init__()
        self.memory_dim = memory_dim
        self.matrix_mlp = nn.Sequential(
            nn.Linear(memory_dim + 8, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, N_HORIZONS * 8 * 8),
        )

    def response_matrix(self, memory: torch.Tensor,
                        query_centers: torch.Tensor) -> torch.Tensor:
        _float32("memory", memory, (self.memory_dim,))
        _float32("query_centers", query_centers, (4, 2))
        memory = _expand_prefix(memory, tuple(query_centers.shape[:-2]), 1)
        shape = torch.broadcast_shapes(memory.shape[:-1], query_centers.shape[:-2])
        features = torch.cat((memory.expand(shape + (self.memory_dim,)),
                              query_centers.expand(shape + (4, 2)).flatten(-2)), dim=-1)
        return self.matrix_mlp(features).reshape(shape + (N_HORIZONS, 8, 8))

    def forward(self, memory: torch.Tensor, query_centers: torch.Tensor,
                body_forces: torch.Tensor) -> torch.Tensor:
        _float32("body_forces", body_forces, (4, 2))
        matrix = self.response_matrix(memory, query_centers)
        body_forces = _expand_prefix(body_forces, tuple(matrix.shape[:-3]), 2)
        # Matmul preserves broadcasted batch/query dimensions and makes the
        # force-linearity restriction explicit rather than learned accidentally.
        result = torch.matmul(matrix, body_forces.flatten(-2)[..., None, :, None])
        return result.squeeze(-1).unflatten(-1, (4, 2))

    def from_command(self, memory: torch.Tensor, query_centers: torch.Tensor,
                     command: torch.Tensor) -> torch.Tensor:
        return self(memory, query_centers,
                    body_forces_from_commands(query_centers, command))


class ResidualEditor(nn.Module):
    """Learn an edit from memory and unordered selected pair only.

    The four-dimensional selector has one for each of the two selected colors.
    No graph edge is asserted by the selector: selecting an absent connection
    can be trained/evaluated as a no-op. The editor receives neither a future
    query nor the post-intervention observations. Its coordinates are anonymous;
    no spring or mass coordinate is clamped or manually modified.
    """

    def __init__(self, memory_dim: int = MEMORY_DIM, width: int = 128):
        super().__init__()
        self.memory_dim = memory_dim
        self.delta_mlp = nn.Sequential(
            nn.Linear(memory_dim + 4, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, memory_dim),
        )
        nn.init.zeros_(self.delta_mlp[-1].weight)
        nn.init.zeros_(self.delta_mlp[-1].bias)

    def forward(self, memory: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        _float32("memory", memory, (self.memory_dim,))
        _float32("pair_mask", pair_mask, (4,))
        memory = _expand_prefix(memory, tuple(pair_mask.shape[:-1]), 1)
        pair_mask = _expand_prefix(pair_mask, tuple(memory.shape[:-1]), 1)
        shape = torch.broadcast_shapes(memory.shape[:-1], pair_mask.shape[:-1])
        memory = memory.expand(shape + (self.memory_dim,))
        pair_mask = pair_mask.expand(shape + (4,))
        return memory + self.delta_mlp(torch.cat((memory, pair_mask), dim=-1))


class MeanMemoryEditor(nn.Module):
    """Same trainable editor, initialized from fixed training-mean memory.

    Pass the mean of training histories to the constructor (or set_mean_memory)
    before fitting this baseline. The input sample memory supplies shape only;
    its values cannot affect prediction. The buffer is fixed and not optimized.
    """

    def __init__(self, mean_memory: torch.Tensor | None = None,
                 memory_dim: int = MEMORY_DIM, width: int = 128):
        super().__init__()
        self.memory_dim = memory_dim
        self.editor = ResidualEditor(memory_dim=memory_dim, width=width)
        self.register_buffer("mean_memory", torch.zeros(memory_dim, dtype=torch.float32))
        if mean_memory is not None:
            self.set_mean_memory(mean_memory)

    @torch.no_grad()
    def set_mean_memory(self, mean_memory: torch.Tensor) -> None:
        _float32("mean_memory", mean_memory, (self.memory_dim,))
        if mean_memory.ndim != 1:
            raise ValueError("mean_memory must be one fixed memory vector")
        self.mean_memory.copy_(mean_memory.detach())

    def forward(self, memory: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        _float32("memory", memory, (self.memory_dim,))
        constant = self.mean_memory.expand(memory.shape)
        return self.editor(constant, pair_mask)


def parameter_count(model: nn.Module) -> dict[str, int]:
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
