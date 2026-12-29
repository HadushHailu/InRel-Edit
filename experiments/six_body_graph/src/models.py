"""Learned, unstructured physical memory for a six-body response benchmark.

Inputs are measured positions, force commands and completed displacement
histories. Body correspondence and force linearity are explicit scaffolds.
No graph, mass, stiffness or analytic dynamics enters a network. The decoder
predicts a two-column response map for the selected actuator, not a physics
solver. A single edited memory is reused across query configurations.
"""
import torch
from torch import nn
from torch.nn import functional as F

N = 6
TIMES = 6
MEMORY = 96


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


def expand_memory(memory, positions):
    batch = positions.shape[:-2]
    prefix = memory.shape[:-1]
    if len(prefix) < len(batch):
        memory = memory.reshape(*prefix, *((1,) * (len(batch)-len(prefix))), MEMORY)
    return memory.expand(*batch, MEMORY)


def command_features(positions, forces):
    if positions.shape[-2:] != (N, 2) or forces.shape != positions.shape:
        raise ValueError('positions and forces must share [...,6,2] shape')
    active = forces.square().sum(-1)
    if torch.any((active > 0).sum(-1) > 1):
        raise ValueError('decoder supports one actuator per reset trial')
    actuator = F.one_hot(active.argmax(-1), N).to(positions.dtype)
    return torch.cat((positions.flatten(-2), actuator), -1), forces.sum(-2)


class HistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = mlp([N*2*2 + TIMES*N*2, 192, 192, 192])
        self.pool = nn.Sequential(mlp([192, 192, MEMORY]), nn.LayerNorm(MEMORY))

    def forward(self, positions, forces, responses):
        if responses.shape[-3:] != (TIMES, N, 2):
            raise ValueError('responses must end in [6,6,2]')
        token = torch.cat((positions.flatten(-2), forces.flatten(-2), responses.flatten(-3)), -1)
        return self.pool(self.token(token).mean(-2))


class ResponseDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp([MEMORY+N*2+N, 256, 256, 256, TIMES*N*2*2])

    def forward(self, memory, positions, forces):
        geometry, force = command_features(positions, forces)
        memory = expand_memory(memory, positions)
        matrix = self.net(torch.cat((memory, geometry), -1)).reshape(*geometry.shape[:-1], TIMES, N, 2, 2)
        return torch.einsum('...tnij,...j->...tni', matrix, force)


def edit_features(pairs, alphas):
    if pairs.shape[-1] != 2 or pairs.dtype != torch.long:
        raise ValueError('pairs must be int64 and end in [2]')
    if torch.any(pairs[..., 0] == pairs[..., 1]) or torch.any((pairs < 0) | (pairs >= N)):
        raise ValueError('edit requires two distinct body identities 0..5')
    if torch.any(alphas <= 0):
        raise ValueError('multipliers must be positive')
    mask = F.one_hot(pairs, N).sum(-2).to(alphas.dtype)
    log_alpha = alphas.log().unsqueeze(-1)
    return torch.cat((mask, log_alpha), -1), log_alpha


class LatentEditor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp([MEMORY+N+1, 192, 192, MEMORY])

    def forward(self, memory, pairs, alphas):
        features, log_alpha = edit_features(pairs, alphas)
        # Identity at alpha=1 is imposed, not evidence of learned identity.
        return memory + log_alpha * self.net(torch.cat((memory, features), -1))


class DirectEffect(nn.Module):
    """Query-conditioned response-change baseline; cannot retain an edited memory.

    It uses the same frozen memory and observed query information as the latent
    pathway, with the same paired supervision and optimizer-step budget.
    Parameter count differs and is reported; this is not a JEPA comparison.
    """
    def __init__(self):
        super().__init__()
        self.net = mlp([MEMORY+N*2+N+N+1, 192, 192, TIMES*N*2*2])

    def forward(self, memory, positions, forces, pairs, alphas):
        geometry, force = command_features(positions, forces)
        memory = expand_memory(memory, positions)
        features, log_alpha = edit_features(pairs, alphas)
        while features.ndim < geometry.ndim:
            features = features.unsqueeze(-2)
            log_alpha = log_alpha.unsqueeze(-2)
        features = features.expand(*geometry.shape[:-1], N+1)
        matrix = self.net(torch.cat((memory, geometry, features), -1)).reshape(*geometry.shape[:-1], TIMES, N, 2, 2)
        output = torch.einsum('...tnij,...j->...tni', matrix, force)
        scale = log_alpha.expand(*geometry.shape[:-1], 1).reshape(*geometry.shape[:-1], 1, 1, 1)
        return output * scale
