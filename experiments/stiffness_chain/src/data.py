"""Visual, controlled-reset worlds for the chain stiffness-edit experiment.

There are four colored bodies: a hidden A--B--C chain and isolated D. A trial
starts at rest around visible anchors. The linearized spring directions are
set by the CURRENT anchors, so rearrangement changes the response to a fixed
world-space force. Anchor springs and damping are isotropic. The directional
linearization and rest configuration reset between trials; this is a simulator
scaffold, not continuous physical manipulation of a fixed-length spring.

The visual front end knows four fixed colors and extracts their centers from
rendered RGB pixels. It receives neither physical parameters nor graph edges.
This supplies correspondence explicitly; it is not learned object discovery.

Arrays have world/state/trial leading axes. State 0 is intact, states 1 and 2
HALVE edge 0 and edge 1 respectively, and state 3 halves both. All selected
links remain active. ``h_before`` and
``q_before`` are image-derived positions normalized by 63; ``h_after`` and
``y_visual`` are image-derived displacement targets in PIXELS. Commands contain
normalized image x/y and physical force x/y. All state branches share their
before observations and commands exactly. Physics and graph arrays are
evaluation metadata, except a selected color pair may name an edit command.
"""

from __future__ import annotations

import numpy as np


IMAGE_SIZE = 64
TRIALS = 8
HORIZONS = np.array([0.2, 0.6, 1.2], dtype=np.float64)
FORCE_DURATION = 0.2
WORLD_TO_NORMALIZED = 0.32
PIXELS_PER_PHYSICS_UNIT = (IMAGE_SIZE - 1) * WORLD_TO_NORMALIZED
GAUSSIAN_SIGMA = 1.25
PALETTE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.uint16)
CHAIN_EDGES = np.array([[0, 1], [1, 2]], dtype=np.int64)
BASE_ANCHORS = np.array([[-0.62, -0.52], [0.48, -0.38],
                         [-0.42, 0.57], [0.67, 0.64]], dtype=np.float64)
PAIR_DEFINITIONS = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
STATE_KEEP = np.array([[1, 1], [0.5, 1], [1, 0.5], [0.5, 0.5]], dtype=np.float64)
LEARNER_INPUT_KEYS = ("h_before", "h_after", "h_command", "q_before", "q_command")
TARGET_KEYS = ("y_visual",)


def simulate_response(anchors, mass, damping, anchor_stiffness, edges, coupling,
                      action_target, force, horizons=HORIZONS, dt=0.005):
    """Integrate batched two-dimensional axial-spring dynamics with RK4.

    Body parameters end in (4,), anchors in (4,2), edges in (2,2), strengths in
    (2,), force in (2,), and action_target is a scalar internal body index.
    Arbitrary leading dimensions broadcast. Returned displacements have shape
    broadcast_batch + (number_of_horizons, 4, 2), in physical world units.
    The force pulse is constant until t=0.2 and then zero. Each integration
    interval is split exactly at pulse termination and requested sample times.
    """
    anchors = np.asarray(anchors, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    damping = np.asarray(damping, dtype=np.float64)
    anchor_stiffness = np.asarray(anchor_stiffness, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    coupling = np.asarray(coupling, dtype=np.float64)
    action_target = np.asarray(action_target, dtype=np.int64)
    force = np.asarray(force, dtype=np.float64)
    horizons = np.asarray(horizons, dtype=np.float64)
    if anchors.shape[-2:] != (4, 2) or edges.shape[-2:] != (2, 2):
        raise ValueError("anchors and edges must end in (4,2) and (2,2)")
    if any(x.shape[-1:] != (4,) for x in (mass, damping, anchor_stiffness)):
        raise ValueError("body parameters must end in (4,)")
    if coupling.shape[-1:] != (2,) or force.shape[-1:] != (2,):
        raise ValueError("coupling and force must end in (2,)")
    if (horizons.ndim != 1 or not len(horizons) or np.any(horizons <= 0)
            or np.any(np.diff(horizons) <= 0) or not np.all(np.isfinite(horizons))
            or not np.isfinite(dt) or dt <= 0):
        raise ValueError("invalid sample times or step size")
    if (not all(np.all(np.isfinite(x)) for x in
                (anchors, mass, damping, anchor_stiffness, coupling, force))
            or np.any(mass <= 0) or np.any(damping < 0)
            or np.any(anchor_stiffness < 0) or np.any(coupling < 0)
            or np.any(edges < 0) or np.any(edges >= 4)
            or np.any(action_target < 0) or np.any(action_target >= 4)):
        raise ValueError("invalid physical parameters or body indices")
    batch = np.broadcast_shapes(anchors.shape[:-2], mass.shape[:-1],
                                damping.shape[:-1], anchor_stiffness.shape[:-1],
                                edges.shape[:-2], coupling.shape[:-1],
                                action_target.shape, force.shape[:-1])
    def broad(x, tail):
        return np.broadcast_to(x, batch + tail).reshape((-1,) + tail)
    anchors = broad(anchors, (4, 2))
    mass = broad(mass, (4,))
    damping = broad(damping, (4,))
    stiffness = broad(anchor_stiffness, (4,))
    edges = broad(edges, (2, 2))
    coupling = broad(coupling, (2,))
    targets = broad(action_target, ())
    force = broad(force, (2,))
    n_batch = len(mass)
    rows = np.arange(n_batch)
    matrix = np.zeros((n_batch, 8, 8), dtype=np.float64)
    diagonal = np.arange(8)
    matrix[:, diagonal, diagonal] = -np.repeat(stiffness, 2, axis=-1)
    for e in range(2):
        first, second = edges[:, e, 0], edges[:, e, 1]
        if np.any(first == second):
            raise ValueError("a spring needs two different bodies")
        direction = anchors[rows, second] - anchors[rows, first]
        distance = np.linalg.norm(direction, axis=-1)
        if np.any(distance < 1e-10):
            raise ValueError("spring endpoints must have distinct anchor positions")
        direction /= distance[:, None]
        projected = coupling[:, e, None, None] * direction[:, :, None] * direction[:, None, :]
        for i in range(2):
            for j in range(2):
                value = projected[:, i, j]
                matrix[rows, 2 * first + i, 2 * first + j] -= value
                matrix[rows, 2 * second + i, 2 * second + j] -= value
                matrix[rows, 2 * first + i, 2 * second + j] += value
                matrix[rows, 2 * second + i, 2 * first + j] += value
    mass2 = np.repeat(mass, 2, axis=-1)
    damping2 = np.repeat(damping, 2, axis=-1) / mass2
    matrix /= mass2[:, :, None]
    forcing = np.zeros((n_batch, 4, 2), dtype=np.float64)
    forcing[rows, targets] = force
    forcing = forcing.reshape(n_batch, 8) / mass2
    q = np.zeros((n_batch, 8), dtype=np.float64)
    v = np.zeros_like(q)
    def acceleration(pos, vel, pulse):
        return np.einsum("bij,bj->bi", matrix, pos) - damping2 * vel + pulse
    outputs = []
    t = 0.0
    for horizon in horizons:
        while t < horizon - 1e-12:
            boundary = min(float(horizon), FORCE_DURATION) if t < FORCE_DURATION - 1e-12 else float(horizon)
            step = min(float(dt), boundary - t)
            pulse = forcing if t < FORCE_DURATION - 1e-12 else 0.0
            k1q, k1v = v, acceleration(q, v, pulse)
            k2q = v + 0.5 * step * k1v
            k2v = acceleration(q + 0.5 * step * k1q, k2q, pulse)
            k3q = v + 0.5 * step * k2v
            k3v = acceleration(q + 0.5 * step * k2q, k3q, pulse)
            k4q = v + step * k3v
            k4v = acceleration(q + step * k3q, k4q, pulse)
            q = q + step / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + step / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += step
        outputs.append(q.reshape(n_batch, 4, 2).copy())
    return np.stack(outputs, axis=1).reshape(batch + (len(horizons), 4, 2))


def render_positions(positions):
    """Render normalized image centers as uint8 RGB, with no hidden-state cues.

    Colors are added on a black background. Gaussian patches are quantized to
    eight bits; no subpixel coordinates are returned alongside the image.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape[-2:] != (4, 2) or not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite and end in (4,2)")
    if np.any(positions < 0) or np.any(positions > 1):
        raise ValueError("body center outside image")
    leading = positions.shape[:-2]
    center = positions.reshape(-1, 4, 2) * (IMAGE_SIZE - 1)
    canvas = np.zeros((len(center), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint16)
    offset = np.arange(-5, 6, dtype=np.int64)
    batch = np.broadcast_to(np.arange(len(center))[:, None, None], (len(center), 11, 11))
    for body in range(4):
        floor = np.floor(center[:, body]).astype(np.int64)
        xx = np.broadcast_to(floor[:, 0, None, None] + offset[None, None, :], batch.shape)
        yy = np.broadcast_to(floor[:, 1, None, None] + offset[None, :, None], batch.shape)
        radius2 = (xx - center[:, body, 0, None, None]) ** 2 + (yy - center[:, body, 1, None, None]) ** 2
        value = np.rint(255.0 * np.exp(-0.5 * radius2 / GAUSSIAN_SIGMA ** 2)).astype(np.uint16)
        valid = (xx >= 0) & (xx < IMAGE_SIZE) & (yy >= 0) & (yy < IMAGE_SIZE)
        canvas[batch[valid], yy[valid], xx[valid]] += value[valid, None] * PALETTE[body]
    return np.minimum(canvas, 255).astype(np.uint8).transpose(0, 3, 1, 2).reshape(leading + (3, IMAGE_SIZE, IMAGE_SIZE))


def extract_centroids(images):
    """Known-color center extractor whose only argument is RGB pixels.

    Red/green differences isolate pure red/green; their minimum isolates
    yellow, and blue has its own channel. This assumes separated visible
    markers, which is checked through measured pixel error in generated data.
    Return fixed color order [red, green, blue, yellow], normalized by 63.
    """
    images = np.asarray(images)
    if images.shape[-3:] != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("images must end in (3,64,64)")
    leading = images.shape[:-3]
    flat = images.reshape(-1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.int16)
    red, green, blue = flat[:, 0], flat[:, 1], flat[:, 2]
    weights = np.stack([np.maximum(red - green, 0), np.maximum(green - red, 0),
                        blue, np.minimum(red, green)], axis=1).astype(np.float64)
    total = weights.sum(axis=(-2, -1))
    if np.any(total <= 0):
        raise ValueError("all four colors must be visible")
    coordinate = np.arange(IMAGE_SIZE, dtype=np.float64)
    x = (weights.sum(axis=-2) * coordinate).sum(axis=-1) / total
    y = (weights.sum(axis=-1) * coordinate).sum(axis=-1) / total
    return (np.stack([x, y], axis=-1) / (IMAGE_SIZE - 1)).reshape(leading + (4, 2))


def observe_positions(positions, batch_size=256):
    """Render/extract in bounded batches, discarding RGB after measurement."""
    positions = np.asarray(positions)
    flat = positions.reshape(-1, 4, 2)
    result = np.empty_like(flat, dtype=np.float64)
    for start in range(0, len(flat), batch_size):
        result[start:start + batch_size] = extract_centroids(render_positions(flat[start:start + batch_size]))
    return result.reshape(positions.shape)


def _trials(rng, n_worlds, layout):
    trial_shape = (n_worlds, TRIALS)
    permutation = np.argsort(rng.random(trial_shape + (4,)), axis=-1)
    anchors = BASE_ANCHORS[permutation]
    anchors = anchors * rng.uniform(0.85, 1.05, trial_shape + (1, 1))
    anchors += rng.uniform(-0.035, 0.035, trial_shape + (4, 2))
    angle_u = rng.random(trial_shape)
    angle = np.deg2rad(-25 + 50 * angle_u if layout == "iid" else 45 + 25 * angle_u)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    anchors = np.einsum("...ij,...bj->...bi", rotation, anchors)
    targets = np.concatenate([np.argsort(rng.random((n_worlds, 4)), axis=-1)
                              for _ in range(2)], axis=-1)
    force_angle = rng.uniform(-np.pi, np.pi, trial_shape)
    magnitude = rng.uniform(1.2, 2.0, trial_shape)
    force = magnitude[..., None] * np.stack([np.cos(force_angle), np.sin(force_angle)], -1)
    return anchors, targets, force, angle


def make_split(n_worlds, seed, layout="iid"):
    """Generate independent worlds; do not call this on test seeds until frozen.

    ``layout='ood'`` changes query orientation only. With the same seed, world
    physics, histories, query force commands and base corner assignments match
    the IID sample exactly; only query rotations and derived image locations
    differ. These are paired configuration evaluations, not independent worlds.
    """
    if not isinstance(n_worlds, (int, np.integer)) or n_worlds <= 0:
        raise ValueError("n_worlds must be positive")
    if layout not in ("iid", "ood") or not 0 <= int(seed) < 2 ** 31:
        raise ValueError("unknown layout or seed outside [0,2^31)")
    rng = np.random.default_rng(seed)
    colors = np.argsort(rng.random((n_worlds, 4)), axis=-1)
    color_order = np.argsort(colors, axis=-1)
    # colors maps physical roles [A,B,C,D] to persistent observed color IDs.
    # Randomize edge order separately so state 1 does not always mean AB.
    body_edges = np.broadcast_to(CHAIN_EDGES, (n_worlds, 2, 2)).copy()
    swap = rng.integers(0, 2, size=n_worlds).astype(bool)
    body_edges[swap] = body_edges[swap, ::-1]
    edges = colors[np.arange(n_worlds)[:, None, None], body_edges]
    edges.sort(axis=-1)
    def colored(low, high):
        return np.take_along_axis(rng.uniform(low, high, (n_worlds, 4)), color_order, axis=-1)
    mass = colored(0.8, 1.4)
    damping = colored(0.15, 0.65)
    anchor_stiffness = colored(0.8, 2.2)
    coupling = rng.uniform(3.0, 9.0, (n_worlds, 2))
    state_coupling = coupling[:, None, :] * STATE_KEEP[None, :, :]
    h_anchors, h_target, h_force, h_angle = _trials(rng, n_worlds, "iid")
    q_anchors, q_target, q_force, q_angle = _trials(rng, n_worlds, layout)
    def simulate(anchors, target, force):
        return simulate_response(anchors[:, None], mass[:, None, None], damping[:, None, None],
                                 anchor_stiffness[:, None, None], edges[:, None, None],
                                 state_coupling[:, :, None], target[:, None], force[:, None])
    h_displacement = simulate(h_anchors, h_target, h_force)
    q_displacement = simulate(q_anchors, q_target, q_force)
    h_start_true = 0.5 + WORLD_TO_NORMALIZED * h_anchors
    q_start_true = 0.5 + WORLD_TO_NORMALIZED * q_anchors
    h_end_true = h_start_true[:, None, :, None] + WORLD_TO_NORMALIZED * h_displacement
    q_end_true = q_start_true[:, None, :, None] + WORLD_TO_NORMALIZED * q_displacement
    all_min = min(float(h_end_true.min()), float(q_end_true.min()),
                  float(h_start_true.min()), float(q_start_true.min()))
    all_max = max(float(h_end_true.max()), float(q_end_true.max()),
                  float(h_start_true.max()), float(q_start_true.max()))
    if all_min < 0.07 or all_max > 0.93:
        raise ValueError(f"marker too close to boundary: [{all_min:.4f}, {all_max:.4f}]")
    h_start = observe_positions(h_start_true)
    q_start = observe_positions(q_start_true)
    h_end = observe_positions(h_end_true)
    q_end = observe_positions(q_end_true)
    h_response = (h_end - h_start[:, None, :, None]) * (IMAGE_SIZE - 1)
    q_response = (q_end - q_start[:, None, :, None]) * (IMAGE_SIZE - 1)
    h_true = h_displacement * PIXELS_PER_PHYSICS_UNIT
    q_true = q_displacement * PIXELS_PER_PHYSICS_UNIT
    h_commands = np.concatenate([h_start[np.arange(n_worlds)[:, None], np.arange(TRIALS)[None], h_target], h_force], -1)
    q_commands = np.concatenate([q_start[np.arange(n_worlds)[:, None], np.arange(TRIALS)[None], q_target], q_force], -1)
    def states(array):
        return np.broadcast_to(array[:, None], (n_worlds, 4) + array.shape[1:]).astype(np.float32).copy()
    error = np.concatenate([(h_response - h_true).ravel(), (q_response - q_true).ravel()])
    before_error = np.concatenate([(h_start - h_start_true).ravel(), (q_start - q_start_true).ravel()]) * (IMAGE_SIZE - 1)
    if np.max(np.abs(error)) >= 0.1:
        raise ValueError(f"visual correspondence error exceeds 0.1 px: {np.max(np.abs(error)):.6f}")
    example_n = min(n_worlds, 2)
    example_positions = np.concatenate([q_start_true[:example_n, 0, None], q_end_true[:example_n, 0, 0]], axis=1)
    return {
        "h_before": states(h_start), "h_after": h_response.astype(np.float32),
        "h_command": states(h_commands), "q_before": states(q_start),
        "q_command": states(q_commands), "y_visual": q_response.astype(np.float32),
        "y_true": q_true.astype(np.float32), "h_true": h_true.astype(np.float32),
        "edges": edges.astype(np.int64), "pair_definitions": PAIR_DEFINITIONS.copy(),
        "world_id": (np.int64(seed) << np.int64(32)) + np.arange(n_worlds, dtype=np.int64),
        "mass": mass.astype(np.float32), "damping": damping.astype(np.float32),
        "anchor_stiffness": anchor_stiffness.astype(np.float32), "coupling": coupling.astype(np.float32),
        "state_coupling": state_coupling.astype(np.float32), "color_assignment": colors.astype(np.int64),
        "chain_roles": colors.astype(np.int64),
        "position_bounds": np.array([all_min, all_max], dtype=np.float64),
        "h_action_color": h_target.astype(np.int64), "q_action_color": q_target.astype(np.int64),
        "h_angle": h_angle.astype(np.float32), "q_angle": q_angle.astype(np.float32),
        "visual_error": np.array([np.sqrt(np.mean(error ** 2)), np.max(np.abs(error)),
                                  np.sqrt(np.mean(before_error ** 2)), np.max(np.abs(before_error))], dtype=np.float64),
        "visual_error_names": np.array(["displacement_rmse_px", "displacement_max_abs_px", "before_rmse_px", "before_max_abs_px"]),
        "example_rgb": render_positions(example_positions), "layout": np.array(layout),
    }
