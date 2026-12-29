"""Physical graph-edit scoring with conditional, paired whole-world intervals.

Graph/parameter arrays are used exclusively for physical targets and score
selection. Networks receive observed positions, forces, response histories,
selected visible pairs, and requested strength multipliers. Units are physical
displacement times 20, matching the saved data; they are not image pixels.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import hashlib
import json
import numpy as np

SCOPES = ('all', 'connected', 'selected', 'remote', 'remote_distant', 'isolated', 'driven')
CONTROLS = ('correct', 'no_edit', 'wrong_actual_edge', 'shuffled_memory',
            'mean_memory', 'direct_conditioned', 'wrong_strength', 'nearest_trained_strength',
            'reencoded_post_history', 'shuffled_effect_only')
HORIZONS = (0.2, 0.4, 0.7, 1.0, 1.4, 2.0)
TRAINED_STRENGTHS = np.array([.5, .75, 1.25, 1.5])


def graph_structure(edge_weights, n):
    weights = np.asarray(edge_weights)
    slots = np.asarray(list(combinations(range(n), 2)))
    if weights.ndim != 2 or weights.shape[1] != len(slots):
        raise ValueError('edge_weights must have [world, N*(N-1)/2] shape')
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('physical weights must be finite and nonnegative')
    adj = np.zeros((len(weights), n, n), bool)
    adj[:, slots[:, 0], slots[:, 1]] = weights > 0
    adj[:, slots[:, 1], slots[:, 0]] = weights > 0
    distance = np.where(adj, 1., np.inf)
    distance[:, np.arange(n), np.arange(n)] = 0.
    for k in range(n):
        distance = np.minimum(distance, distance[:, :, k:k+1] + distance[:, k:k+1, :])
    return slots, adj, distance


def response_masks(edge_weights, pairs, q_force):
    """Structural masks [W,E,Q,N]; zero-eligible worlds are allowed.

    selected/remote/driven include only queries forcing a connected body.
    remote_distant further requires finite graph distance >=2 from that force
    target. Isolated includes every query, including pushes on itself.
    No mask depends on predicted or true response magnitudes.
    """
    pairs, force = np.asarray(pairs), np.asarray(q_force)
    if force.ndim != 4 or force.shape[-1] != 2 or not np.isfinite(force).all():
        raise ValueError('q_force must be finite [W,Q,N,2]')
    w, q, n, _ = force.shape
    if (pairs.ndim != 3 or pairs.shape[0] != w or pairs.shape[-1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
            or np.any((pairs < 0) | (pairs >= n))
            or np.any(pairs[..., 0] == pairs[..., 1])):
        raise ValueError('pairs must contain distinct valid integer bodies [W,E,2]')
    _, adj, distance = graph_structure(edge_weights, n)
    if len(adj) != w:
        raise ValueError('graph/world count mismatch')
    connected = adj.any(-1)
    active = np.square(force).sum(-1) > 0
    if np.any(active.sum(-1) > 1):
        raise ValueError('one actuator per reset query is required')
    recipient = active.argmax(-1)
    relevant = (active & connected[:, None]).any(-1)
    member = np.eye(n, dtype=bool)[pairs].any(-2)
    shape = (w, pairs.shape[1], q, n)
    chain = connected[:, None, None] & relevant[:, None, :, None]
    selected = member[:, :, None] & relevant[:, None, :, None]
    remote = chain & ~member[:, :, None]
    distances = distance[np.arange(w)[:, None], recipient]
    distant = np.isfinite(distances) & (distances >= 2)
    return {
        'all': np.ones(shape, bool),
        'connected': np.broadcast_to(chain, shape),
        'selected': np.broadcast_to(selected, shape),
        'remote': np.broadcast_to(remote, shape),
        'remote_distant': np.broadcast_to(remote & distant[:, None], shape),
        'isolated': np.broadcast_to(~connected[:, None, None], shape),
        'driven': np.broadcast_to(active[:, None] & relevant[:, None, :, None], shape),
    }


def masked_world_mse(error, mask=None, *, return_counts=False):
    """Average every selected scalar within each world; empty => NaN, not zero."""
    error = np.asarray(error, dtype=np.float64)
    if error.ndim < 2 or not np.isfinite(error).all():
        raise ValueError('finite errors with a world and response axes are required')
    if mask is None:
        counts = np.full(len(error), np.prod(error.shape[1:]), dtype=np.int64)
        sums = np.square(error).sum(axis=tuple(range(1, error.ndim)))
    else:
        mask = np.asarray(mask, bool)
        if error.ndim != 6 or mask.shape != error.shape[:3] + (error.shape[-2],):
            raise ValueError('expected [W,E,Q,T,N,XY] errors and [W,E,Q,N] masks')
        expanded = np.broadcast_to(mask[:, :, :, None, :, None], error.shape)
        axes = tuple(range(1, error.ndim))
        counts = expanded.sum(axis=axes)
        sums = np.where(expanded, np.square(error), 0.).sum(axis=axes)
    values = np.divide(sums, counts, out=np.full(len(error), np.nan), where=counts > 0)
    return (values, counts) if return_counts else values


def scoped_metrics(error, masks, stem, *, per_horizon=True):
    result = {}
    for scope, mask in masks.items():
        result[f'{stem}_{scope}_mse'] = masked_world_mse(error, mask)
        if per_horizon:
            for t in range(error.shape[3]):
                result[f'{stem}_{scope}_h{t}_mse'] = masked_world_mse(
                    error[:, :, :, t:t+1], mask)
    return result


def intervention_metrics(prediction, target, base_prediction, true_base, masks,
                         stem='single_correct', *, per_horizon=True):
    prediction, target = np.asarray(prediction), np.asarray(target)
    delta = prediction - np.asarray(base_prediction)[:, None]
    physical = target - np.asarray(true_base)[:, None]
    result = scoped_metrics(prediction-target, masks, f'{stem}_endpoint', per_horizon=per_horizon)
    result.update(scoped_metrics(delta-physical, masks, f'{stem}_effect', per_horizon=per_horizon))
    result[f'{stem}_leakage_isolated_mse'] = masked_world_mse(delta, masks['isolated'])
    return result


def wrong_actual_pairs(edge_weights, pairs, n=6):
    """Deterministically choose a different existing edge, preserving alpha."""
    pairs = np.asarray(pairs)
    slots, _, _ = graph_structure(edge_weights, n)
    result = np.empty_like(pairs)
    for w, weights in enumerate(edge_weights):
        available = np.flatnonzero(np.asarray(weights) > 0)
        if len(available) < 2:
            raise ValueError('wrong-edge control needs at least two existing edges')
        for e, pair in enumerate(pairs[w]):
            ordered = np.sort(pair)
            ix = np.flatnonzero((slots == ordered).all(-1))[0]
            other_selected = [np.sort(p) for p in pairs[w]
                              if not np.array_equal(np.sort(p), ordered)
                              and np.any((slots[available] == np.sort(p)).all(-1))]
            if other_selected:
                result[w, e] = other_selected[0]
                continue
            alternatives = available[available != ix]
            later = alternatives[alternatives > ix]
            result[w, e] = slots[later[0] if len(later) else alternatives[0]]
    return result


def nearest_trained_strength(alphas):
    """Nearest predeclared strength by absolute multiplier distance; lower wins ties."""
    values = np.asarray(alphas)
    return TRAINED_STRENGTHS[np.abs(values[..., None]-TRAINED_STRENGTHS).argmin(-1)]


def summarize(metrics, world_ids, seeds, bootstrap_draws=2000, bootstrap_seed=2026121709,
              comparisons=None):
    """Seed-mean MSE, then paired world bootstrap on structurally eligible worlds.

    An eligible world must be finite for every fit. Ratios restrict numerator
    and denominator to the same eligible worlds, and use the same draws.
    Empty masks and zero denominators remain explicit undefined results.
    """
    world_ids, seeds = np.asarray(world_ids), list(seeds)
    if (not len(world_ids) or not seeds or bootstrap_draws < 1
            or len(np.unique(world_ids)) != len(world_ids)):
        raise ValueError('unique nonempty worlds, fits, and positive bootstrap draws required')
    rng = np.random.default_rng(bootstrap_seed)
    draws, means, eligible, estimates = {}, {}, {}, {}
    def indices(valid):
        ids = tuple(np.flatnonzero(valid).tolist())
        if ids not in draws:
            draws[ids] = np.asarray(ids)[rng.integers(0, len(ids), (bootstrap_draws, len(ids)))]
        return draws[ids]
    for key in sorted(metrics):
        values = np.asarray(metrics[key], dtype=np.float64)
        if (values.shape != (len(seeds), len(world_ids)) or np.isinf(values).any()
                or np.any(values[np.isfinite(values)] < 0)):
            raise ValueError(f'{key} requires nonnegative [seed,world] MSE or empty-scope NaN')
        finite = np.isfinite(values)
        if np.any(finite.any(0) != finite.all(0)):
            raise ValueError('scope eligibility must be shared by all fitted seeds')
        valid = finite.all(0); eligible[key] = valid
        world = np.full(len(world_ids), np.nan)
        world[valid] = values[:, valid].mean(0); means[key] = world
        entry = {'n_eligible_worlds': int(valid.sum()), 'n_total_worlds': len(world_ids)}
        if not valid.any():
            entry.update(rmse=None, ci95=None, mse=None, per_seed_rmse=None, status='empty_scope')
        else:
            boot = np.sqrt(world[indices(valid)].mean(1))
            entry.update(rmse=float(np.sqrt(world[valid].mean())),
                         ci95=np.quantile(boot, [.025, .975]).tolist(),
                         mse=float(world[valid].mean()),
                         per_seed_rmse=np.sqrt(values[:, valid].mean(1)).tolist(), status='defined')
        estimates[key] = entry
    ratio_pairs = dict(comparisons or {})
    for key in metrics:
        if key.startswith('single_correct_'):
            suffix = key[len('single_correct_'):]
            for control in CONTROLS[1:]:
                denominator = f'single_{control}_{suffix}'
                if denominator in metrics:
                    ratio_pairs[f'correct_vs_{control}_{suffix.removesuffix("_mse")}'] = (key, denominator)
    if 'factual_full_mse' in metrics and 'factual_shuffled_mse' in metrics:
        ratio_pairs['factual_full_vs_shuffled'] = ('factual_full_mse', 'factual_shuffled_mse')
    for factor in ('075', '050'):
        for key in metrics:
            prefix = f'repeat_{factor}_sequential_'
            if key.startswith(prefix) and key.endswith('_mse'):
                suffix = key[len(prefix):]
                for control in ('no_edit', 'product', 'direct_product', 'single'):
                    denominator = f'repeat_{factor}_{control}_{suffix}'
                    if denominator in metrics:
                        ratio_pairs[f'repeat_{factor}_sequential_vs_{control}_{suffix[:-4]}'] = (key, denominator)
    for direction in ('forward', 'reverse'):
        for key in metrics:
            prefix = f'distinct_{direction}_'
            if key.startswith(prefix) and key.endswith('_mse'):
                suffix = key[len(prefix):]
                for control in ('no_edit', 'single', 'best_single'):
                    denominator = f'distinct_{control}_{suffix}'
                    if denominator in metrics:
                        ratio_pairs[f'distinct_{direction}_vs_{control}_{suffix[:-4]}'] = (key, denominator)
    ratios = {}
    for label, (numerator, denominator) in sorted(ratio_pairs.items()):
        valid = eligible[numerator] & eligible[denominator]
        entry = {'numerator': numerator, 'denominator': denominator,
                 'n_eligible_worlds': int(valid.sum()), 'n_total_worlds': len(world_ids)}
        if not valid.any():
            entry.update(ratio=None, ci95=None, per_seed_ratio=None, status='empty_scope')
        else:
            ids = indices(valid)
            num, den = means[numerator], means[denominator]
            nb, db = np.sqrt(num[ids].mean(1)), np.sqrt(den[ids].mean(1))
            if den[valid].mean() == 0 or np.any(db == 0):
                entry.update(ratio=None, ci95=None, per_seed_ratio=None, status='zero_denominator')
            else:
                sn = np.sqrt(np.asarray(metrics[numerator])[:, valid].mean(1))
                sd = np.sqrt(np.asarray(metrics[denominator])[:, valid].mean(1))
                entry.update(ratio=float(np.sqrt(num[valid].mean()/den[valid].mean())),
                             ci95=np.quantile(nb/db, [.025, .975]).tolist(),
                             per_seed_ratio=[float(a/b) if b else None for a, b in zip(sn, sd)],
                             status='defined')
        ratios[label] = entry
    return {'n_worlds': len(world_ids), 'seeds': seeds, 'bootstrap_draws': bootstrap_draws,
            'bootstrap_seed': bootstrap_seed, 'metrics': estimates, 'ratios': ratios,
            'units': 'physical displacement multiplied by 20',
            'interval_scope': 'Whole eligible worlds are resampled after averaging squared error across fitted seeds. Paired ratios use joint structural eligibility. Conditional on these training data and fits; no retraining-population or topology-wide inference.'}


def _distinct_selected_pairs(pairs):
    result = []
    for row in np.asarray(pairs):
        unique = []
        for pair in row:
            pair = np.sort(pair)
            if not any(np.array_equal(pair, other) for other in unique):
                unique.append(pair)
        if len(unique) < 2:
            raise ValueError('distinct composition requires two selected pairs per world')
        result.append(unique[:2])
    return np.asarray(result, dtype=np.int64)


def evaluate_models(raw, encoder, decoder, editor, target_fn=None, sequence_target_fn=None,
                    direct_model=None, mean_memory=None, batch_size=64,
                    include_composition=True, target_cache=None, include_reencoded=True):
    """Evaluate one fit, returning per-world MSE and numeric diagnostic arrays.

    `y[:,0]` is intact truth and `y[:,1:]` matches `pairs`/`alphas`; the number
    of evaluated edit conditions can differ from the three history states.
    DirectEffect predicts a delta; the original factual prediction is added.
    Mean memory, if provided, must be estimated on training worlds externally.
    Physical target caches may be shared across fitted seeds of this dataset.
    """
    import torch
    if target_fn is None or (include_composition and sequence_target_fn is None):
        from data import targets_for_edits, targets_for_edit_sequences
        target_fn = target_fn or targets_for_edits
        sequence_target_fn = sequence_target_fn or targets_for_edit_sequences
    for model in (encoder, decoder, editor, direct_model):
        if model is not None:
            model.eval()
    try:
        device = next(encoder.parameters()).device
    except StopIteration:
        device = torch.device('cpu')
    def tensor(x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    pairs = np.asarray(raw['pairs'], dtype=np.int64)
    alphas = np.asarray(raw['alphas'])
    truth = np.asarray(raw['y'], dtype=np.float64)
    w, e = pairs.shape[:2]
    if (w < 2 or alphas.shape != (w, e) or truth.shape[:2] != (w, e+1)
            or not np.isfinite(alphas).all() or np.any(alphas <= 0)):
        raise ValueError('need >=2 worlds, positive [W,E] strengths, and [W,1+E,...] truth')
    if not np.isfinite(truth).all():
        raise ValueError('physical truth must be finite')
    masks = response_masks(raw['edge_weights'], pairs, raw['q_force'])
    wrong_pairs = wrong_actual_pairs(raw['edge_weights'], pairs, raw['q_pos'].shape[-2])
    wrong_alphas = np.where(alphas < 1, 1.5, .5)
    nearest_alphas = nearest_trained_strength(alphas)
    cache = target_cache if target_cache is not None else {}
    digest = hashlib.sha256()
    for name in ('edge_weights', 'pairs', 'alphas', 'mass', 'anchor', 'gamma',
                 'h_pos', 'h_force', 'q_pos', 'q_force'):
        if name in raw:
            value = np.ascontiguousarray(raw[name])
            digest.update(f'{name}:{value.shape}:{value.dtype}'.encode())
            digest.update(value.tobytes())
    signature = digest.hexdigest()
    if '_signature' in cache and cache['_signature'] != signature:
        raise ValueError('target_cache belongs to a different dataset or edit conditions')
    cache['_signature'] = signature
    def physical(key, selected, factors, sequence=False):
        if key not in cache:
            fn = sequence_target_fn if sequence else target_fn
            cache[key] = np.asarray(fn(raw, selected, factors), dtype=np.float64)
        return cache[key]
    wrong_truth = physical('wrong_same_strength', wrong_pairs, alphas)
    wrong_strength_truth = physical('wrong_strength_same_pair', pairs, wrong_alphas)
    if include_reencoded:
        if 'post_edit_history' not in cache:
            history_raw = {**raw, 'q_pos': raw['h_pos'], 'q_force': raw['h_force']}
            cache['post_edit_history'] = np.asarray(target_fn(history_raw, pairs, alphas), dtype=np.float32)
        post_history = cache['post_edit_history']
    slots, _, _ = graph_structure(raw['edge_weights'], raw['q_pos'].shape[-2])
    # Evaluate every absent pair, including those not sampled by validation.
    # Padding with all candidate pairs avoids ragged graph-dependent arrays;
    # actual-edge candidates are excluded by a structural scoring mask.
    absent_pairs = np.broadcast_to(slots[None], (w, len(slots), 2)).copy()
    absent_valid = np.asarray(raw['edge_weights']) == 0
    if np.any(absent_valid.sum(-1) == 0):
        raise ValueError('no-op evaluation requires at least one absent pair per world')
    distinct = _distinct_selected_pairs(pairs) if include_composition else None
    outputs = {key: [] for key in ('base', 'factual_shuffled', 'correct', 'wrong_actual_edge',
                                   'wrong_strength', 'nearest_trained_strength',
                                   'shuffled_memory', 'identity', 'absent')}
    if direct_model is not None:
        outputs['direct_conditioned'] = []
    if mean_memory is not None:
        outputs['mean_memory'] = []
    if include_reencoded:
        outputs['reencoded_post_history'] = []
    if include_composition:
        for factor_name in ('075', '050'):
            for mode in ('sequential', 'product', 'single'):
                outputs[f'repeat_{factor_name}_{mode}'] = []
            if direct_model is not None:
                outputs[f'repeat_{factor_name}_direct_product'] = []
        outputs['distinct_forward'], outputs['distinct_reverse'] = [], []
        outputs['distinct_single'] = []
    with torch.no_grad():
        memory = torch.cat([encoder(tensor(raw['h_pos'][i:i+batch_size]),
                                    tensor(raw['h_force'][i:i+batch_size]),
                                    tensor(raw['h_y'][i:i+batch_size, 0]))
                            for i in range(0, w, batch_size)])
        shuffled_memory = memory.roll(1, 0)
        def edit_many(mem, selected, factors):
            b, k = selected.shape[:2]
            expanded = mem[:, None].expand(b, k, mem.shape[-1]).reshape(b*k, -1)
            return editor(expanded, selected.reshape(b*k, 2), factors.reshape(b*k)).reshape(b, k, -1)
        def decode_many(mem, positions, forces):
            b, k = mem.shape[:2]
            q = positions[:, None].expand(b, k, *positions.shape[1:]).flatten(0, 1)
            f = forces[:, None].expand(b, k, *forces.shape[1:]).flatten(0, 1)
            pred = decoder(mem.flatten(0, 1), q, f)
            return pred.reshape(b, k, *pred.shape[1:])
        def direct_many(mem, positions, forces, selected, factors):
            b, k = selected.shape[:2]
            m = mem[:, None].expand(b, k, mem.shape[-1]).reshape(b*k, -1)
            q = positions[:, None].expand(b, k, *positions.shape[1:]).flatten(0, 1)
            f = forces[:, None].expand(b, k, *forces.shape[1:]).flatten(0, 1)
            delta = direct_model(m, q, f, selected.reshape(b*k, 2), factors.reshape(b*k))
            return delta.reshape(b, k, *delta.shape[1:])
        for i in range(0, w, batch_size):
            sl = slice(i, min(i+batch_size, w)); m = memory[sl]
            pos, force = tensor(raw['q_pos'][sl]), tensor(raw['q_force'][sl])
            pair, alpha = tensor(pairs[sl], torch.long), tensor(alphas[sl])
            base = decoder(m, pos, force)
            values = {'base': base, 'factual_shuffled': decoder(shuffled_memory[sl], pos, force)}
            values['correct'] = decode_many(edit_many(m, pair, alpha), pos, force)
            values['wrong_actual_edge'] = decode_many(edit_many(m, tensor(wrong_pairs[sl], torch.long), alpha), pos, force)
            values['wrong_strength'] = decode_many(edit_many(m, pair, tensor(wrong_alphas[sl])), pos, force)
            values['nearest_trained_strength'] = decode_many(edit_many(m, pair, tensor(nearest_alphas[sl])), pos, force)
            values['shuffled_memory'] = decode_many(edit_many(shuffled_memory[sl], pair, alpha), pos, force)
            values['identity'] = decode_many(edit_many(m, pair, torch.ones_like(alpha)), pos, force)
            ap = tensor(absent_pairs[sl], torch.long)
            values['absent'] = decode_many(edit_many(m, ap, torch.full(ap.shape[:2], .5, device=device)), pos, force)
            if direct_model is not None:
                values['direct_conditioned'] = base[:, None] + direct_many(m, pos, force, pair, alpha)
            if include_reencoded:
                b, k = pair.shape[:2]
                hp, hf = tensor(raw['h_pos'][sl]), tensor(raw['h_force'][sl])
                hp = hp[:, None].expand(b, k, *hp.shape[1:]).flatten(0, 1)
                hf = hf[:, None].expand(b, k, *hf.shape[1:]).flatten(0, 1)
                hm = encoder(hp, hf, tensor(post_history[sl]).flatten(0, 1)).reshape(b, k, -1)
                values['reencoded_post_history'] = decode_many(hm, pos, force)
            if mean_memory is not None:
                mean = tensor(mean_memory)
                if mean.shape != (m.shape[-1],):
                    raise ValueError('mean_memory must be one externally supplied training memory')
                values['mean_memory'] = decode_many(edit_many(mean[None].expand_as(m), pair, alpha), pos, force)
            if include_composition:
                dp = tensor(distinct[sl], torch.long)
                for factor_name, factor in (('075', .75), ('050', .5)):
                    a = torch.full(dp.shape[:2], factor, device=device)
                    first = edit_many(m, dp, a)
                    values[f'repeat_{factor_name}_single'] = decode_many(first, pos, force)
                    second = editor(first.flatten(0, 1), dp.flatten(0, 1), a.flatten()).reshape_as(first)
                    values[f'repeat_{factor_name}_sequential'] = decode_many(second, pos, force)
                    values[f'repeat_{factor_name}_product'] = decode_many(edit_many(m, dp, a*a), pos, force)
                    if direct_model is not None:
                        values[f'repeat_{factor_name}_direct_product'] = base[:, None] + direct_many(m, pos, force, dp, a*a)
                half = torch.full((len(m),), .5, device=device)
                forward = editor(editor(m, dp[:, 0], half), dp[:, 1], half)
                reverse = editor(editor(m, dp[:, 1], half), dp[:, 0], half)
                values['distinct_forward'] = decoder(forward, pos, force)[:, None]
                values['distinct_reverse'] = decoder(reverse, pos, force)[:, None]
                values['distinct_single'] = decode_many(edit_many(m, dp, half[:, None].expand(-1, 2)), pos, force)
            for key, value in values.items():
                outputs[key].append(value.cpu().numpy())
    outputs = {k: np.concatenate(v) for k, v in outputs.items()}
    if not all(np.isfinite(v).all() for v in outputs.values()):
        raise AssertionError('nonfinite model predictions')
    base, true_base, target = outputs['base'], truth[:, 0], truth[:, 1:]
    # Matched wrong-memory subtraction removes its factual offset, retaining
    # only the wrong history's predicted edit effect on the correct source base.
    outputs['shuffled_effect_only'] = base[:, None] + (
        outputs['shuffled_memory'] - outputs['factual_shuffled'][:, None])
    result = {'factual_full_mse': masked_world_mse(base-true_base),
              'factual_shuffled_mse': masked_world_mse(outputs['factual_shuffled']-true_base),
              'factual_zero_mse': masked_world_mse(true_base)}
    outputs['no_edit'] = np.broadcast_to(base[:, None], target.shape)
    for control in CONTROLS:
        if control in outputs:
            result.update(intervention_metrics(outputs[control], target, base, true_base,
                                                masks, f'single_{control}'))
    result.update(scoped_metrics(target-true_base[:, None], masks, 'physical_effect'))
    result.update(scoped_metrics(target-wrong_truth, masks, 'physical_target_separation'))
    result.update(scoped_metrics(target-wrong_strength_truth, masks, 'physical_strength_separation'))
    result['identity_response_drift_mse'] = masked_world_mse(outputs['identity']-base[:, None])
    result['identity_endpoint_mse'] = masked_world_mse(outputs['identity']-true_base[:, None])
    absent_mask = np.broadcast_to(absent_valid[:, :, None, None],
                                  outputs['absent'].shape[:3]+(outputs['absent'].shape[-2],))
    result['absent_response_drift_mse'] = masked_world_mse(outputs['absent']-base[:, None], absent_mask)
    result['absent_endpoint_mse'] = masked_world_mse(outputs['absent']-true_base[:, None], absent_mask)
    if include_composition:
        repeat_masks = response_masks(raw['edge_weights'], distinct, raw['q_force'])
        for factor_name, factor in (('075', .75), ('050', .5)):
            product_truth = physical(f'repeat_{factor_name}', distinct,
                                     np.full(distinct.shape[:2], factor*factor))
            for mode in ('sequential', 'product', 'direct_product', 'single', 'no_edit'):
                key = f'repeat_{factor_name}_{mode}'
                pred = np.broadcast_to(base[:, None], product_truth.shape) if mode == 'no_edit' else outputs.get(key)
                if pred is not None:
                    result.update(intervention_metrics(pred, product_truth, base, true_base,
                                                        repeat_masks, key, per_horizon=False))
            result[f'repeat_{factor_name}_sequential_product_drift_mse'] = masked_world_mse(
                outputs[f'repeat_{factor_name}_sequential']-outputs[f'repeat_{factor_name}_product'])
        both_truth = physical('distinct_both_half', distinct[:, None],
                              np.full((w, 1, 2), .5), sequence=True)
        # For two edits there is no unique selected edge; use graph-wide scopes.
        both_masks = {k: v[:, :1] for k, v in repeat_masks.items()
                      if k in ('all', 'connected', 'isolated', 'driven')}
        for mode in ('forward', 'reverse', 'no_edit'):
            pred = base[:, None] if mode == 'no_edit' else outputs[f'distinct_{mode}']
            result.update(intervention_metrics(pred, both_truth, base, true_base,
                                                both_masks, f'distinct_{mode}', per_horizon=False))
        partial = outputs['distinct_single']
        partial_masks = {k: np.broadcast_to(v, (w, 2, *v.shape[2:])) for k, v in both_masks.items()}
        result.update(intervention_metrics(partial, both_truth, base, true_base,
                                            partial_masks, 'distinct_single', per_horizon=False))
        partial_errors = np.square(partial-both_truth).mean(axis=(2, 3, 4, 5))
        best_index = partial_errors.argmin(1)
        best_partial = partial[np.arange(w), best_index][:, None]
        result.update(intervention_metrics(best_partial, both_truth, base, true_base,
                                            both_masks, 'distinct_best_single', per_horizon=False))
        result['distinct_order_response_drift_mse'] = masked_world_mse(
            outputs['distinct_forward']-outputs['distinct_reverse'])
    diagnostics = {f'scope_count_{k}': v.sum(axis=(1, 2, 3)) for k, v in masks.items()}
    diagnostics.update(wrong_pairs=wrong_pairs, pairs=pairs, alphas=alphas,
                       absent_pair_count=absent_valid.sum(-1),
                       example_base=base[:3], example_true_base=true_base[:3],
                       example_correct=outputs['correct'][:3], example_target=target[:3])
    if include_reencoded:
        diagnostics['example_reencoded_post_history'] = outputs['reencoded_post_history'][:3]
    return result, diagnostics


def save_results(path, metrics, world_ids, seeds, diagnostics=None, metadata=None,
                 bootstrap_draws=2000, bootstrap_seed=2026121709):
    """Save [seed,world] metric arrays plus conditional summary; no model fitting."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(metrics, world_ids, seeds, bootstrap_draws, bootstrap_seed)
    summary['metadata'] = metadata or {}
    summary['definitions'] = {
        'endpoint': 'Prediction minus true edited physical response.',
        'effect': 'Edited prediction minus source factual prediction, compared with true edited-minus-intact physical response.',
        'remote_distant': 'Nonselected connected bodies at finite graph distance >=2 from the actuator, on connected-actuated queries.',
        'target_separation': 'True intended edit response minus true wrong-actual-edge response at the same intended alpha.',
        'strength_separation': 'True intended edit response minus true correct-edge response at opposite-side strength (1.5 if alpha<1 else .5).',
        'nearest_strength': 'Nearest of [.5,.75,1.25,1.5] by absolute strength distance; exact ties choose lower.',
        'direct_conditioned': 'Query-conditioned predicted delta added to the same source factual prediction; cannot create a persistent edited memory.',
        'reencoded_post_history': 'Privileged diagnostic re-encodes physical post-edit responses at the existing history positions/forces, then predicts independent queries. No post-edit history teaches the latent editor.',
        'shuffled_effect_only': 'The source factual prediction plus edited-minus-unedited predictions from the same shuffled memory. This secondary diagnostic isolates wrong-history edit effects from the shuffled factual offset.',
        'identity': 'Alpha=1 identity is architecturally imposed, not learned evidence.',
        'repeat_075': 'Two .75 edits versus physical .5625 target; product lies within trained factor interval but was not a discrete training factor.',
        'repeat_050': 'Two .5 edits versus physical .25 target; combined composition and factor/stiffness extrapolation.',
        'repeat_product': 'One latent edit using the product factor; direct_product is one DirectEffect delta using that product.',
        'distinct': 'Two different edges each multiplied by .5, with physical target recomputed cumulatively; no sequential direct-memory claim.',
        'distinct_best_single': 'Privileged oracle selects one partial edit per world by minimum overall endpoint MSE against the true both-edited target; that same selected prediction is scored in every scope.',
        'empty_scope': 'NaN per-world arrays are structural noneligibility; summary uses eligible whole worlds and reports counts. Ratios use joint eligibility.',
    }
    arrays = {**metrics, 'world_id': np.asarray(world_ids), 'seeds': np.asarray(seeds)}
    if diagnostics:
        arrays.update({f'diagnostic_{k}': v for k, v in diagnostics.items()})
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    path.with_suffix('.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    return summary
