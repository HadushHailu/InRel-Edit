"""Evaluate frozen latent editors against physical simulator responses.

Physical graph/state labels are used only to select evaluation conditions and
masks. Models receive image-derived positions, recorded commands, observed
histories, and an explicit selected-color-pair edit command. Every edited memory
is computed once and reused for all eight future queries.

All saved metric arrays are per-seed, per-world mean squared errors [S,W].
Conditions, queries, horizons, and coordinates are averaged WITHIN each world.
Bootstrap intervals resample complete worlds after averaging fitted seeds;
they are conditional on these fitted models, not training-population intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models import HistoryEncoder, MeanMemoryEditor, ResidualEditor, ResponseDecoder
from train import ROOT, PAIRS, PAIR_MASKS, load, memories, save_json, sha, target_states, tensors


CONTROLS = ("learned", "no_edit", "wrong_actual_pair", "shuffled_memory",
            "reset", "reencoded_post_history")
SCOPES = ("all", "affected", "driven", "partner", "unaffected")


def observed_action_colors(centers, commands):
    """Infer actuator recipient solely from observed centers/command location."""
    centers, commands = np.asarray(centers), np.asarray(commands)
    if centers.shape[-2:] != (4, 2) or commands.shape != centers.shape[:-2] + (4,):
        raise ValueError("expected matching [...,4,2] centers and [...,4] commands")
    return ((centers - commands[..., None, :2]) ** 2).sum(-1).argmin(-1)


def validate_branches(raw):
    """Matched counterfactual branches must have identical query observations."""
    for key in ("q_before", "q_command"):
        array = np.asarray(raw[key])
        if array.shape[1] != 4:
            raise AssertionError("four mechanism-state branches are required")
        for state in range(1, 4):
            if not np.array_equal(array[:, 0], array[:, state]):
                raise AssertionError(f"{key} differs across paired state branches")
    if len(np.unique(raw["world_id"])) != len(raw["world_id"]):
        raise AssertionError("world IDs must identify independent worlds uniquely")


def response_masks(edges, action_colors):
    """Return [W,E,Q,B] masks for the two real-edge disconnect conditions.

    affected: both selected endpoints, on queries actuating an endpoint;
    driven: only the actuated endpoint on those queries;
    partner: the other selected endpoint on those queries;
    unaffected: both bodies on the other edge, across all queries.
    """
    edges, action_colors = np.asarray(edges), np.asarray(action_colors)
    if edges.shape != (len(action_colors), 2, 2) or action_colors.ndim != 2:
        raise ValueError("expected edges [W,2,2] and action colors [W,Q]")
    membership = np.eye(4, dtype=bool)[edges].any(axis=-2)
    selected = np.eye(4, dtype=bool)[action_colors][:, None]
    relevant = (membership[:, :, None] & selected).any(-1)
    shape = (len(edges), 2, action_colors.shape[1], 4)
    affected = membership[:, :, None] & relevant[..., None]
    driven = selected & relevant[..., None]
    return {
        "all": np.ones(shape, dtype=bool),
        "affected": np.broadcast_to(affected, shape),
        "driven": np.broadcast_to(driven, shape),
        "partner": np.broadcast_to(affected & ~selected, shape),
        "unaffected": np.broadcast_to(~membership[:, :, None], shape),
    }


def masked_world_mse(error, mask=None):
    """Mean squared error within each independent world, using full masks."""
    error = np.asarray(error, dtype=np.float64)
    if error.ndim < 2:
        raise ValueError("error must have a world axis and response axes")
    if mask is None:
        return np.square(error).mean(axis=tuple(range(1, error.ndim)))
    mask = np.asarray(mask, dtype=bool)
    if error.ndim != 6 or mask.shape != error.shape[:3] + (error.shape[-2],):
        raise ValueError("masked errors need [W,E,Q,H,B,XY] and masks [W,E,Q,B]")
    expanded = np.broadcast_to(mask[:, :, :, None, :, None], error.shape)
    axes = tuple(range(1, error.ndim))
    denominator = expanded.sum(axis=axes)
    if np.any(denominator == 0):
        raise ValueError("each world must have at least one selected response")
    return (np.square(error) * expanded).sum(axis=axes) / denominator


def single_edit_metrics(prediction, target, base_prediction, true_intact, masks):
    """All controls use the same source-world factual baseline for effects.

    In particular, reset endpoint predictions have no individual history; its
    diagnostic effect subtracts the original source-world factual prediction.
    """
    endpoint = prediction - target
    delta = prediction - base_prediction[:, None]
    effect = delta - (target - true_intact[:, None])
    result = {}
    for scope, mask in masks.items():
        result[f"endpoint_{scope}_mse"] = masked_world_mse(endpoint, mask)
        result[f"effect_{scope}_mse"] = masked_world_mse(effect, mask)
    result["leakage_unaffected_mse"] = masked_world_mse(delta, masks["unaffected"])
    return result


@torch.no_grad()
def evaluate_models(raw, encoder, decoder, editor, reset, training_state_mean,
                    batch_size=64):
    """Evaluate one fitted seed; return metric arrays [W] and small examples."""
    validate_branches(raw)
    for model in (encoder, decoder, editor, reset):
        model.eval()
    data = tensors(raw)
    memory = memories(encoder, data)
    n_worlds = len(memory)
    if tuple(training_state_mean.shape) != (4, 32):
        raise ValueError("training_state_mean must contain four fixed [32] vectors")
    factual = []
    factual_shuffled = []
    factual_mean = []
    learned = []
    shuffled = []
    reset_predictions = []
    repeated = []
    composed_forward, composed_reverse, absent = [], [], []
    edited_examples = []
    edges = np.asarray(raw["edges"])
    states = target_states(edges).numpy()
    absent_pairs = np.stack([np.flatnonzero(row == 0) for row in states])
    if absent_pairs.shape != (n_worlds, 4):
        raise AssertionError("expected exactly four absent pairs per matching")
    pair_masks = torch.from_numpy(np.eye(4, dtype=np.float32)[edges].sum(-2))
    rolled_memory = memory.roll(1, dims=0)
    for start in range(0, n_worlds, batch_size):
        stop = min(start + batch_size, n_worlds)
        sl = slice(start, stop)
        m = memory[sl]
        q, forces = data["q"][sl], data["force"][sl]
        factual.append(decoder(m, q, forces).cpu().numpy())
        factual_shuffled.append(decoder(rolled_memory[sl], q, forces).cpu().numpy())
        means = training_state_mean[None].expand(len(m), -1, -1)
        factual_mean.append(decoder(means, q, forces).cpu().numpy())
        original, q0, f0 = m[:, 0], q[:, 0], forces[:, 0]
        p = pair_masks[sl]
        edit_memories = torch.stack([editor(original, p[:, e]) for e in range(2)], 1)
        # Future query axes are introduced only after editing memory.
        learned.append(decoder(edit_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        shuffled_memories = torch.stack([editor(rolled_memory[sl, 0], p[:, e])
                                        for e in range(2)], 1)
        shuffled.append(decoder(shuffled_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        reset_memories = torch.stack([reset(original, p[:, e]) for e in range(2)], 1)
        reset_predictions.append(decoder(reset_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        repeated_memory = torch.stack([editor(edit_memories[:, e], p[:, e])
                                       for e in range(2)], 1)
        repeated.append(decoder(repeated_memory[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        forward_memory = editor(edit_memories[:, 0], p[:, 1])
        reverse_memory = editor(edit_memories[:, 1], p[:, 0])
        composed_forward.append(decoder(forward_memory, q0, f0).cpu().numpy())
        composed_reverse.append(decoder(reverse_memory, q0, f0).cpu().numpy())
        absent_memories = torch.stack([
            editor(original, PAIR_MASKS[absent_pairs[sl, a]]) for a in range(4)], 1)
        absent.append(decoder(absent_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        if start == 0:
            edited_examples = edit_memories[:3].cpu().numpy()
    factual, factual_shuffled, factual_mean = [np.concatenate(v) for v in
                                               (factual, factual_shuffled, factual_mean)]
    learned, shuffled, reset_predictions, repeated = [np.concatenate(v) for v in
                                                     (learned, shuffled, reset_predictions, repeated)]
    forward, reverse, absent = [np.concatenate(v) for v in
                                (composed_forward, composed_reverse, absent)]
    truth = np.asarray(raw["y_true"], dtype=np.float64)
    base, truth0 = factual[:, 0], truth[:, 0]
    action_colors = observed_action_colors(raw["q_before"][:, 0], raw["q_command"][:, 0])
    masks = response_masks(edges, action_colors)
    result = {}
    for name, prediction in (("full", factual), ("shuffled", factual_shuffled),
                             ("mean", factual_mean)):
        result[f"factual_{name}_mse"] = masked_world_mse(prediction - truth)
        for state in range(4):
            result[f"factual_{name}_state_{state}_mse"] = masked_world_mse(prediction[:, state] - truth[:, state])
    result["factual_zero_mse"] = masked_world_mse(truth)
    result["visual_measurement_mse"] = masked_world_mse(raw["y_visual"] - truth)
    controls = {
        "learned": learned,
        "no_edit": np.broadcast_to(base[:, None], learned.shape),
        "wrong_actual_pair": learned[:, ::-1],
        "shuffled_memory": shuffled,
        "reset": reset_predictions,
        "reencoded_post_history": factual[:, 1:3],
    }
    for name, prediction in controls.items():
        values = single_edit_metrics(prediction, truth[:, 1:3], base, truth0, masks)
        result.update({f"single_{name}_{key}": value for key, value in values.items()})
    repeat_values = single_edit_metrics(repeated, truth[:, 1:3], base, truth0, masks)
    result.update({f"repetition_{key}": value for key, value in repeat_values.items()})
    result["repetition_delta_from_single_mse"] = masked_world_mse(repeated - learned)
    for direction, prediction in (("forward", forward), ("reverse", reverse),
                                   ("no_edit", base), ("reencoded_post_history", factual[:, 3])):
        result[f"composition_{direction}_endpoint_mse"] = masked_world_mse(prediction - truth[:, 3])
        result[f"composition_{direction}_effect_mse"] = masked_world_mse(
            prediction - base - (truth[:, 3] - truth0))
    result["composition_order_delta_mse"] = masked_world_mse(forward - reverse)
    result["composition_single_edit_endpoint_mse"] = masked_world_mse(learned - truth[:, 3, None])
    result["composition_best_single_endpoint_mse"] = np.minimum(
        masked_world_mse(learned[:, 0] - truth[:, 3]),
        masked_world_mse(learned[:, 1] - truth[:, 3]))
    result["absent_endpoint_mse"] = masked_world_mse(absent - truth0[:, None])
    result["absent_edit_delta_mse"] = masked_world_mse(absent - base[:, None])
    result["absent_no_edit_endpoint_mse"] = masked_world_mse(base - truth0)
    examples = {
        "example_world_id": np.asarray(raw["world_id"][:3]),
        "example_edges": edges[:3],
        "example_q_before": raw["q_before"][:3, 0],
        "example_q_command": raw["q_command"][:3, 0],
        "example_y_true": truth[:3],
        "example_factual": factual[:3],
        "example_edited_memory": edited_examples,
        "example_learned_single": learned[:3],
        "example_wrong_single": learned[:3, ::-1],
        "example_reset_single": reset_predictions[:3],
        "example_composition_forward": forward[:3],
        "example_composition_reverse": reverse[:3],
    }
    if not all(value.shape == (n_worlds,) and np.isfinite(value).all()
               for value in result.values()):
        raise AssertionError("metric arrays must be finite and preserve each world")
    return result, examples


def summarize(metrics, world_ids, seeds, bootstrap_draws=2000, bootstrap_seed=2026121709):
    """Paired whole-world bootstrap; average squared error across fitted seeds."""
    n_worlds = len(world_ids)
    if n_worlds == 0 or bootstrap_draws < 1:
        raise ValueError("nonempty worlds and positive bootstrap draws required")
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, n_worlds, (bootstrap_draws, n_worlds))
    estimates, boot = {}, {}
    for key, values in metrics.items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(seeds), n_worlds) or np.any(values < 0):
            raise ValueError(f"{key} must contain nonnegative [seed,world] MSE")
        world_mse = values.mean(0)
        bootstrap_rmse = np.sqrt(world_mse[indices].mean(1))
        boot[key] = bootstrap_rmse
        estimates[key] = {
            "rmse_px": float(np.sqrt(world_mse.mean())),
            "ci95_px": np.quantile(bootstrap_rmse, [.025, .975]).tolist(),
            "mse_px2": float(world_mse.mean()),
            "per_seed_rmse_px": np.sqrt(values.mean(1)).tolist(),
        }
    ratios = {}
    def add_ratio(label, numerator, denominator):
        if numerator not in metrics or denominator not in metrics:
            return
        den = estimates[denominator]["rmse_px"]
        if den <= 0 or np.any(boot[denominator] <= 0):
            return
        sample = boot[numerator] / boot[denominator]
        seed_den = np.asarray(estimates[denominator]["per_seed_rmse_px"])
        seed_num = np.asarray(estimates[numerator]["per_seed_rmse_px"])
        ratios[label] = {
            "ratio": estimates[numerator]["rmse_px"] / den,
            "ci95": np.quantile(sample, [.025, .975]).tolist(),
            "per_seed_ratio": np.divide(seed_num, seed_den,
                                         out=np.full_like(seed_num, np.nan),
                                         where=seed_den > 0).tolist(),
        }
    for control in ("no_edit", "wrong_actual_pair", "reset", "shuffled_memory"):
        for kind in ("endpoint", "effect"):
            for scope in ("all", "affected", "partner", "unaffected"):
                numerator = f"single_learned_{kind}_{scope}_mse"
                denominator = f"single_{control}_{kind}_{scope}_mse"
                add_ratio(f"learned_vs_{control}_{kind}_{scope}", numerator, denominator)
    for control in ("shuffled", "mean"):
        add_ratio(f"factual_full_vs_{control}_allstates", "factual_full_mse",
                  f"factual_{control}_mse")
        add_ratio(f"factual_full_vs_{control}_intact", "factual_full_state_0_mse",
                  f"factual_{control}_state_0_mse")
    for direction in ("forward", "reverse"):
        for control in ("no_edit", "single_edit", "best_single"):
            add_ratio(f"composition_{direction}_vs_{control}_endpoint",
                      f"composition_{direction}_endpoint_mse",
                      f"composition_{control}_endpoint_mse")
    return {
        "n_worlds": n_worlds, "seeds": list(seeds),
        "bootstrap_draws": bootstrap_draws, "bootstrap_seed": bootstrap_seed,
        "interval_scope": "Whole-world resampling after averaging squared errors across fitted seeds; conditional on these fits and the shared training population.",
        "metrics": estimates, "ratios": ratios,
        "definitions": {
            "endpoint": "Prediction minus true physical post-intervention displacement, in pixels.",
            "effect": "Prediction minus source-world factual prediction, compared with true physical post-minus-pre displacement.",
            "affected": "Both selected endpoints, only queries actuating an endpoint.",
            "driven": "Actuated member of the selected pair, on relevant queries.",
            "partner": "Unactuated member of the selected pair, on relevant queries.",
            "unaffected": "Bodies on the other pair, across all queries.",
            "leakage": "Predicted post-minus-pre displacement on unaffected bodies.",
            "reset_control": "Endpoint prediction uses only fixed training-mean memory and selected pair; effect diagnostic still subtracts source-world original factual prediction.",
            "wrong_actual_pair": "Apply the learned edit for the other existing edge, then score against the intended edge removal.",
            "mean_factual": "Separate fixed training-world mean memory for each of the four factual mechanism states.",
        },
    }


def evaluate_split(split, seeds):
    raw = load(split)
    validate_branches(raw)
    training = tensors(load("train"))
    metric_results, examples_by_seed, provenance = [], [], []
    for seed in seeds:
        path = ROOT / "results" / f"seed_{seed}"
        checkpoint = torch.load(path / "factual.pt", weights_only=True)
        learned_checkpoint = torch.load(path / "learned.pt", weights_only=True)
        reset_checkpoint = torch.load(path / "reset.pt", weights_only=True)
        factual_hash = sha(path / "factual.pt")
        for kind, edit_checkpoint in (("learned", learned_checkpoint),
                                      ("reset", reset_checkpoint)):
            if ("factual_sha256" in edit_checkpoint
                    and edit_checkpoint["factual_sha256"] != factual_hash):
                raise AssertionError(f"{kind} editor for seed {seed} was trained against a different factual checkpoint")
        encoder, decoder = HistoryEncoder(), ResponseDecoder()
        encoder.load_state_dict(checkpoint["encoder"])
        decoder.load_state_dict(checkpoint["decoder"])
        editor, reset = ResidualEditor(), MeanMemoryEditor()
        editor.load_state_dict(learned_checkpoint["editor"])
        reset.load_state_dict(reset_checkpoint["editor"])
        encoder.eval()
        training_mean = memories(encoder, training).mean(0)
        values, examples = evaluate_models(raw, encoder, decoder, editor, reset, training_mean)
        metric_results.append(values)
        examples_by_seed.append(examples)
        provenance.append({"seed": seed, **{name: sha(path / f"{name}.pt")
                                          for name in ("factual", "learned", "reset")}})
        print(json.dumps({"stage": "evaluation", "split": split, "seed": seed,
                          "factual_rmse": float(np.sqrt(values["factual_full_mse"].mean())),
                          "single_endpoint_rmse": float(np.sqrt(values["single_learned_endpoint_all_mse"].mean())),
                          "single_effect_rmse": float(np.sqrt(values["single_learned_effect_all_mse"].mean()))}), flush=True)
    keys = metric_results[0].keys()
    metrics = {key: np.stack([result[key] for result in metric_results]) for key in keys}
    arrays = {**metrics, "world_id": raw["world_id"], "seeds": np.asarray(seeds)}
    arrays.update({key: np.stack([item[key] for item in examples_by_seed])
                   for key in examples_by_seed[0]})
    output = ROOT / "results" / f"evaluation_{split}"
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    summary = summarize(metrics, raw["world_id"], seeds)
    summary.update({"split": split, "data_sha256": sha(ROOT / "data" / f"{split}.npz"),
                    "checkpoints": provenance, "metric_keys": list(keys),
                    "example_axes": "[seed,up to 3 worlds,...]; trajectories are displacement pixels, q_before is normalized position."})
    save_json(output.with_suffix(".json"), summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test", "test_ood"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    arguments = parser.parse_args()
    evaluate_split(arguments.split, arguments.seeds)
