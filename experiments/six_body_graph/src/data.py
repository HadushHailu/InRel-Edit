"""State-observed six-body worlds with hidden, variable spring graphs.

Five bodies form a connected graph and one is isolated. Each trial resets to
zero displacement/velocity around newly observed anchors. Axial directions
are fixed from those anchors for that trial. Dynamics are
M u'' + gamma M u' + K u = F during a 0.2 s pulse, then F=0. A symmetric
mass-normalized eigendecomposition gives the exact linear modal response.

Positions/forces are observed physical states; this module makes no RGB or
learned-perception claim. Responses use 20 output units per physical unit.
Graph, parameters, and topology labels are metadata, never learner inputs.
"""

from __future__ import annotations

import numpy as np

N_BODIES = 6
ALL_PAIRS = np.array([(i, j) for i in range(6) for j in range(i + 1, 6)], dtype=np.int64)
HORIZONS = np.array([.2, .4, .7, 1., 1.4, 2.], dtype=np.float64)
FORCE_DURATION = .2
RESPONSE_SCALE = 20.
HISTORY_TRIALS = 24
QUERY_TRIALS = 12
EDIT_ALPHAS = np.array([.5, .75, 1.25, 1.5], dtype=np.float64)
TOPOLOGY_NAMES = ("path5", "T_tree", "star5", "triangle_tail", "cycle4_leaf")
TOPOLOGY_EDGES = (
    np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int64),
    np.array([[0, 1], [1, 2], [2, 3], [1, 4]], dtype=np.int64),
    np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=np.int64),
    np.array([[0, 1], [1, 2], [2, 0], [2, 3], [3, 4]], dtype=np.int64),
    np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 4]], dtype=np.int64),
)
LEARNER_INPUT_KEYS = ("h_pos", "h_force", "h_y", "q_pos", "q_force")
_PAIR_INDEX = np.full((6, 6), -1, dtype=np.int64)
for _index, (_first, _second) in enumerate(ALL_PAIRS):
    _PAIR_INDEX[_first, _second] = _PAIR_INDEX[_second, _first] = _index


def _step_response(times, eigenvalues, gamma):
    """Unit-force step response [B,T,modes], including zero/critical modes."""
    t = np.asarray(times, dtype=np.float64)[None, :, None]
    lam = eigenvalues[:, None, :]
    half_gamma = gamma[:, None, None] / 2
    discriminant = lam - half_gamma ** 2
    under = discriminant > 1e-12
    over = discriminant < -1e-12
    omega = np.sqrt(np.maximum(discriminant, 1e-30))
    beta = np.sqrt(np.maximum(-discriminant, 1e-30))
    under_transient = np.exp(-half_gamma * t) * (
        np.cos(omega * t) + half_gamma * np.sin(omega * t) / omega)
    over_transient = .5 * ((1 + half_gamma / beta) * np.exp((-half_gamma + beta) * t)
                          + (1 - half_gamma / beta) * np.exp((-half_gamma - beta) * t))
    critical_transient = np.exp(-half_gamma * t) * (1 + half_gamma * t)
    transient = np.where(under, under_transient, np.where(over, over_transient, critical_transient))
    response = (1 - transient) / np.maximum(lam, 1e-30)
    # For zero stiffness, integrate the exponentially decaying velocity.
    damping = gamma[:, None, None]
    safe_damping = np.maximum(damping, 1e-15)
    free = t / safe_damping + np.expm1(-safe_damping * t) / safe_damping ** 2
    free = np.where(damping < 1e-10, .5 * t ** 2, free)
    return np.where(lam < 1e-12, free, response)


def simulate_response(positions, mass, anchor, gamma, edge_weights, forces):
    """Return physical displacements [...,6 times,6 bodies,2].

    Leading axes broadcast. positions/forces end in [6,2], mass/anchor in
    [6], edge_weights in [15] ordered by ALL_PAIRS, and gamma is a scalar
    per leading item. All bodies start at rest; gamma is a damping RATE.
    Internal chunks bound eigendecomposition memory for large broadcast batches.
    """
    positions, mass, anchor, gamma, edge_weights, forces = [np.asarray(x, dtype=np.float64)
        for x in (positions, mass, anchor, gamma, edge_weights, forces)]
    if positions.shape[-2:] != (6, 2) or forces.shape[-2:] != (6, 2):
        raise ValueError("positions and forces must end in [6,2]")
    if mass.shape[-1:] != (6,) or anchor.shape[-1:] != (6,) or edge_weights.shape[-1:] != (15,):
        raise ValueError("mass/anchor need [6], edge_weights need [15]")
    if not all(np.all(np.isfinite(x)) for x in (positions, mass, anchor, gamma, edge_weights, forces)):
        raise ValueError("physical inputs must be finite")
    if np.any(mass <= 0) or np.any(anchor < 0) or np.any(gamma < 0) or np.any(edge_weights < 0):
        raise ValueError("mass must be positive and stiffness/damping nonnegative")
    batch = np.broadcast_shapes(positions.shape[:-2], mass.shape[:-1], anchor.shape[:-1],
                                gamma.shape, edge_weights.shape[:-1], forces.shape[:-2])
    def broad(value, tail):
        return np.broadcast_to(value, batch + tail).reshape((-1,) + tail)
    pos, masses, anch, rates, weights, force = [broad(value, tail) for value, tail in
        ((positions, (6, 2)), (mass, (6,)), (anchor, (6,)), (gamma, ()),
         (edge_weights, (15,)), (forces, (6, 2)))]
    result = np.empty((len(pos), len(HORIZONS), 6, 2), dtype=np.float64)
    for start in range(0, len(pos), 2048):
        sl = slice(start, start + 2048)
        count = len(pos[sl])
        stiffness = np.zeros((count, 12, 12), dtype=np.float64)
        diagonal = np.arange(12)
        stiffness[:, diagonal, diagonal] = np.repeat(anch[sl], 2, axis=-1)
        for e, (first, second) in enumerate(ALL_PAIRS):
            direction = pos[sl, second] - pos[sl, first]
            distance = np.linalg.norm(direction, axis=-1)
            if np.any((distance < 1e-10) & (weights[sl, e] > 0)):
                raise ValueError("active spring endpoints must have distinct positions")
            direction /= np.maximum(distance[:, None], 1e-30)
            projected = weights[sl, e, None, None] * direction[:, :, None] * direction[:, None, :]
            for i in range(2):
                for j in range(2):
                    value = projected[:, i, j]
                    stiffness[:, 2 * first + i, 2 * first + j] += value
                    stiffness[:, 2 * second + i, 2 * second + j] += value
                    stiffness[:, 2 * first + i, 2 * second + j] -= value
                    stiffness[:, 2 * second + i, 2 * first + j] -= value
        inverse_sqrt_mass = 1 / np.sqrt(np.repeat(masses[sl], 2, axis=-1))
        normalized = stiffness * inverse_sqrt_mass[:, :, None] * inverse_sqrt_mass[:, None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(normalized)
        if np.any(eigenvalues < -1e-9):
            raise ArithmeticError("mass-normalized stiffness must be positive semidefinite")
        eigenvalues = np.maximum(eigenvalues, 0)
        modal_force = np.einsum("bim,bi->bm", eigenvectors,
                                force[sl].reshape(count, 12) * inverse_sqrt_mass)
        pulse = (_step_response(HORIZONS, eigenvalues, rates[sl])
                 - _step_response(np.maximum(HORIZONS - FORCE_DURATION, 0), eigenvalues, rates[sl]))
        displacement = np.einsum("bim,btm->bti", eigenvectors, pulse * modal_force[:, None])
        displacement *= inverse_sqrt_mass[:, None]
        result[sl] = displacement.reshape(count, len(HORIZONS), 6, 2)
    return result.reshape(batch + (len(HORIZONS), 6, 2))


def geometry(rng, n, trials):
    """Return positions/forces [n,trials,6,2]; each body is driven equally.

    Six separated hexagon slots receive a fresh body permutation each trial,
    coordinate jitter +/-0.035, independent xy scaling in [.75,1.1], and a
    full-circle rotation. Forces have independent uniform directions and
    magnitudes [1.2,2.0]. Trial count must be a multiple of six.
    """
    if n <= 0 or trials <= 0 or trials % 6:
        raise ValueError("positive n and a positive multiple of six trials required")
    angles = np.arange(6) * (2 * np.pi / 6)
    slots = .85 * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    assignment = np.argsort(rng.random((n, trials, 6)), axis=-1)
    positions = slots[assignment] + rng.uniform(-.035, .035, (n, trials, 6, 2))
    positions *= rng.uniform(.75, 1.1, (n, trials, 1, 2))
    theta = rng.uniform(-np.pi, np.pi, (n, trials))
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    positions = np.einsum("...ij,...bj->...bi", rotation, positions)
    recipients = np.concatenate([np.argsort(rng.random((n, 6)), axis=-1)
                                 for _ in range(trials // 6)], axis=1)
    force_angle = rng.uniform(-np.pi, np.pi, (n, trials))
    magnitude = rng.uniform(1.2, 2., (n, trials))
    force_xy = magnitude[..., None] * np.stack([np.cos(force_angle), np.sin(force_angle)], axis=-1)
    forces = np.zeros((n, trials, 6, 2), dtype=np.float64)
    forces[np.arange(n)[:, None], np.arange(trials)[None], recipients] = force_xy
    return positions, forces


def apply_weight_edits(edge_weights, pairs, alphas):
    """Apply a sequence to each graph; [...,15], [...,L,2], [...,L] -> [...,15].

    Leading axes broadcast, repeated pairs multiply cumulatively, and editing
    an absent pair preserves its zero weight. Inputs are never mutated.
    """
    weights = np.asarray(edge_weights, dtype=np.float64)
    pairs, alphas = np.asarray(pairs), np.asarray(alphas, dtype=np.float64)
    if weights.shape[-1:] != (15,) or pairs.ndim < 2 or pairs.shape[-1] != 2:
        raise ValueError("weights need [...,15] and pairs need [...,L,2]")
    if alphas.shape[-1:] != pairs.shape[-2:-1] or not np.issubdtype(pairs.dtype, np.integer):
        raise ValueError("integer pair sequences and matching alpha sequences required")
    if (np.any(pairs < 0) or np.any(pairs >= 6) or np.any(pairs[..., 0] == pairs[..., 1])
            or not np.isfinite(alphas).all() or np.any(alphas < 0)):
        raise ValueError("invalid pairs or multipliers")
    batch = np.broadcast_shapes(weights.shape[:-1], pairs.shape[:-2], alphas.shape[:-1])
    result = np.broadcast_to(weights, batch + (15,)).copy().reshape(-1, 15)
    pair_ids = _PAIR_INDEX[pairs[..., 0], pairs[..., 1]]
    pair_ids = np.broadcast_to(pair_ids, batch + (pairs.shape[-2],)).reshape(len(result), -1)
    alpha = np.broadcast_to(alphas, batch + (pairs.shape[-2],)).reshape(len(result), -1)
    for index in range(pair_ids.shape[1]):
        result[np.arange(len(result)), pair_ids[:, index]] *= alpha[:, index]
    return result.reshape(batch + (15,))


def targets_for_edit_sequences(raw, pairs, alphas):
    """Physical targets [N,S,Q,T,6,2] for pairs [N,S,L,2], alphas [N,S,L]."""
    pairs, alphas = np.asarray(pairs), np.asarray(alphas)
    n = len(raw["mass"])
    if pairs.ndim != 4 or pairs.shape[0] != n or pairs.shape[-1] != 2 or alphas.shape != pairs.shape[:-1]:
        raise ValueError("expected pairs [N,S,L,2] and alphas [N,S,L]")
    weights = apply_weight_edits(np.asarray(raw["edge_weights"])[:, None], pairs, alphas)
    result = np.empty((n, pairs.shape[1], raw["q_pos"].shape[1], len(HORIZONS), 6, 2), dtype=np.float32)
    for start in range(0, n, 64):
        sl = slice(start, start + 64)
        result[sl] = RESPONSE_SCALE * simulate_response(
            np.asarray(raw["q_pos"])[sl, None], np.asarray(raw["mass"])[sl, None, None],
            np.asarray(raw["anchor"])[sl, None, None], np.asarray(raw["gamma"])[sl, None, None],
            weights[sl, :, None], np.asarray(raw["q_force"])[sl, None])
    return result


def targets_for_edits(raw, pairs, alphas):
    """Independent edit targets [N,E,Q,T,6,2]; pairs [N,E,2], alphas [N,E]."""
    pairs, alphas = np.asarray(pairs), np.asarray(alphas)
    if pairs.ndim != 3 or alphas.shape != pairs.shape[:-1]:
        raise ValueError("expected pairs [N,E,2] and alphas [N,E]")
    return targets_for_edit_sequences(raw, pairs[:, :, None], alphas[:, :, None])


def make_split(n, seed, heldout_topology=False):
    """Generate worlds; callers must withhold final seeds until protocol freeze.

    Branches are base, first selected edge edit, and second selected edge edit.
    Observed positions/forces are shared exactly across branches. The held-out
    cycle4+leaf has the same degree sequence and edge count as triangle+tail,
    but a different cycle structure. Metadata is stored at float64 so helper
    target recomputation agrees with generation to output float32 precision.
    """
    if not isinstance(n, (int, np.integer)) or n <= 0 or not 0 <= int(seed) < 2 ** 31:
        raise ValueError("n must be positive; seed must lie in [0,2^31)")
    rng = np.random.default_rng(seed)
    topology_id = np.full(n, 4, dtype=np.int64) if heldout_topology else rng.integers(0, 4, size=n)
    identities = np.argsort(rng.random((n, 6)), axis=-1)
    weights = np.zeros((n, 15), dtype=np.float64)
    pairs = np.empty((n, 2, 2), dtype=np.int64)
    for world, topology in enumerate(topology_id):
        edges = np.sort(identities[world][TOPOLOGY_EDGES[topology]], axis=-1)
        ids = _PAIR_INDEX[edges[:, 0], edges[:, 1]]
        weights[world, ids] = rng.uniform(2., 12., len(ids))
        pairs[world] = edges[rng.choice(len(edges), size=2, replace=False)]
    mass = rng.uniform(.7, 1.6, (n, 6))
    anchor = rng.uniform(.8, 2.2, (n, 6))
    gamma = rng.uniform(.15, .7, n)
    alphas = rng.choice(EDIT_ALPHAS, size=(n, 2))
    h_pos, h_force = geometry(rng, n, HISTORY_TRIALS)
    q_pos, q_force = geometry(rng, n, QUERY_TRIALS)
    # These exact observed arrays are also used by target recomputation. They
    # are state measurements without a renderer or additive observation noise.
    h_pos, h_force, q_pos, q_force = [x.astype(np.float32) for x in (h_pos, h_force, q_pos, q_force)]
    edited = apply_weight_edits(weights[:, None], pairs[:, :, None], alphas[:, :, None])
    branch_weights = np.concatenate([weights[:, None], edited], axis=1)
    observations = []
    for positions, forces in ((h_pos, h_force), (q_pos, q_force)):
        responses = np.empty((n, 3, positions.shape[1], len(HORIZONS), 6, 2), dtype=np.float32)
        for start in range(0, n, 64):
            sl = slice(start, start + 64)
            responses[sl] = RESPONSE_SCALE * simulate_response(
                positions[sl, None], mass[sl, None, None], anchor[sl, None, None],
                gamma[sl, None, None], branch_weights[sl, :, None], forces[sl, None])
        observations.append(responses)
    return {
        "h_pos": h_pos, "h_force": h_force, "h_y": observations[0],
        "q_pos": q_pos, "q_force": q_force, "y": observations[1],
        "pairs": pairs, "alphas": alphas.astype(np.float32), "mass": mass,
        "anchor": anchor, "gamma": gamma, "edge_weights": weights,
        "allpairs": ALL_PAIRS.copy(), "topology_id": topology_id,
        "world_id": (np.int64(seed) << np.int64(32)) + np.arange(n, dtype=np.int64),
        "role_to_body": identities, "isolated_body": identities[:, 5],
        "horizons": HORIZONS.copy(), "response_scale": np.array(RESPONSE_SCALE),
    }
