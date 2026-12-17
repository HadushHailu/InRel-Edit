"""Evaluate frozen latent edge-halving editors against chain responses.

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
            "reset", "reencoded_post_history", "wrong_geometry")
SCOPES = ("all", "chain", "selected_pair", "remote", "two_hop", "isolated", "driven")
GEOMETRY_PERMUTATION = (1, 2, 3, 0)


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
    """Return [W,E,Q,B] masks for a three-body chain plus an isolated body.

    Chain, selected_pair, remote, and driven use only chain-actuated queries.
    two_hop further restricts remote to force on the outer endpoint of the
    selected edge: edit AB / push A / read C, or edit BC / push C / read A.
    Isolated is the fourth body across every query, including pushes on itself.
    Graph labels select scores only; they never enter model inputs.
    """
    edges, action_colors = np.asarray(edges), np.asarray(action_colors)
    if edges.shape != (len(action_colors), 2, 2) or action_colors.ndim != 2:
        raise ValueError("expected edges [W,2,2] and action colors [W,Q]")
    if (not np.issubdtype(edges.dtype, np.integer)
            or not np.issubdtype(action_colors.dtype, np.integer)
            or np.any((edges < 0) | (edges > 3))
            or np.any((action_colors < 0) | (action_colors > 3))):
        raise ValueError("edge and actuator identities must be integer colors 0..3")
    membership = np.eye(4, dtype=bool)[edges].any(axis=-2)
    chain = membership.any(axis=1)
    middle = membership.all(axis=1)
    if (np.any(membership.sum(-1) != 2) or np.any(chain.sum(-1) != 3)
            or np.any(middle.sum(-1) != 1)):
        raise ValueError("edges must form a three-body chain and one isolated body")
    selected = np.eye(4, dtype=bool)[action_colors][:, None]
    relevant = (chain[:, None, None] & selected).any(-1)
    outer = membership & ~middle[:, None]
    outer_actuated = (outer[:, :, None] & selected).any(-1)
    shape = (len(edges), 2, action_colors.shape[1], 4)
    chain_mask = chain[:, None, None] & relevant[..., None]
    selected_pair = membership[:, :, None] & relevant[..., None]
    remote = chain_mask & ~membership[:, :, None]
    masks = {
        "all": np.ones(shape, dtype=bool),
        "chain": np.broadcast_to(chain_mask, shape),
        "selected_pair": np.broadcast_to(selected_pair, shape),
        "remote": np.broadcast_to(remote, shape),
        "two_hop": np.broadcast_to(remote & outer_actuated[..., None], shape),
        "isolated": np.broadcast_to(~chain[:, None, None], shape),
        "driven": np.broadcast_to(selected & relevant[..., None], shape),
    }
    for scope, mask in masks.items():
        if np.any(mask.sum(axis=(1, 2, 3)) == 0):
            raise ValueError(f"each world must contain a nonempty {scope} scope")
    return masks


def permute_query_geometry(centers):
    """Diagnostic permutation of decoder centers, without changing forces.

    This cyclic identity mismatch is not a physical intervention, a coherent
    scene permutation, or a test of complete permutation invariance.
    """
    if centers.shape[-2:] != (4, 2):
        raise ValueError("query centers must end in [4,2]")
    return centers[..., list(GEOMETRY_PERMUTATION), :]


def physical_effect_metrics(target, true_intact, masks):
    """True halved-minus-intact response magnitude; exact no-edit effect error."""
    change = np.asarray(target) - np.asarray(true_intact)[:, None]
    result = {f"physical_effect_{scope}_mse": masked_world_mse(change, mask)
              for scope, mask in masks.items()}
    for h in range(change.shape[3]):
        result[f"physical_effect_two_hop_h{h}_mse"] = masked_world_mse(
            change[:, :, :, h:h+1], masks["two_hop"])
    return result


def two_hop_horizon_metrics(prediction, target, base_prediction, true_intact, mask):
    """All predeclared two-hop queries at each horizon; no response selection."""
    effect = prediction - base_prediction[:, None] - (target - true_intact[:, None])
    return {f"effect_two_hop_h{h}_mse": masked_world_mse(effect[:, :, :, h:h+1], mask)
            for h in range(effect.shape[3])}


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
    result["leakage_isolated_mse"] = masked_world_mse(delta, masks["isolated"])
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
    wrong_geometry = []
    wrong_geometry_base = []
    composed_forward, composed_reverse, absent = [], [], []
    edited_examples = []
    edges = np.asarray(raw["edges"])
    states = target_states(edges).numpy()
    absent_pairs = np.stack([np.flatnonzero(row == 0) for row in states])
    if absent_pairs.shape != (n_worlds, 4):
        raise AssertionError("expected exactly four absent pairs per chain")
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
        # Change only the decoder's center identity assignment. Keep original
        # force-recipient coordinates and the original factual effect baseline.
        wrong_q = permute_query_geometry(q0)
        wrong_geometry.append(decoder(edit_memories[:, :, None], wrong_q[:, None], f0[:, None]).cpu().numpy())
        wrong_geometry_base.append(decoder(original, wrong_q, f0).cpu().numpy())
        shuffled_memories = torch.stack([editor(rolled_memory[sl, 0], p[:, e])
                                        for e in range(2)], 1)
        shuffled.append(decoder(shuffled_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
        reset_memories = torch.stack([reset(original, p[:, e]) for e in range(2)], 1)
        reset_predictions.append(decoder(reset_memories[:, :, None], q0[:, None], f0[:, None]).cpu().numpy())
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
    learned, shuffled, reset_predictions, wrong_geometry = [np.concatenate(v) for v in
                                                     (learned, shuffled, reset_predictions, wrong_geometry)]
    wrong_geometry_base = np.concatenate(wrong_geometry_base)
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
        "wrong_geometry": wrong_geometry,
    }
    for name, prediction in controls.items():
        values = single_edit_metrics(prediction, truth[:, 1:3], base, truth0, masks)
        result.update({f"single_{name}_{key}": value for key, value in values.items()})
        if name in ("learned", "no_edit"):
            horizon_values = two_hop_horizon_metrics(prediction, truth[:, 1:3], base,
                                                     truth0, masks["two_hop"])
            result.update({f"single_{name}_{key}": value for key, value in horizon_values.items()})
    matched = single_edit_metrics(wrong_geometry, truth[:, 1:3], wrong_geometry_base,
                                  truth0, masks)
    for scope in SCOPES:
        result[f"wrong_geometry_matched_effect_{scope}_mse"] = matched[f"effect_{scope}_mse"]
    result.update(physical_effect_metrics(truth[:, 1:3], truth0, masks))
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
        "example_wrong_geometry_single": wrong_geometry[:3],
        "example_wrong_geometry_factual": wrong_geometry_base[:3],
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
        if (values.shape != (len(seeds), n_worlds) or np.any(values < 0)
                or not np.isfinite(values).all()):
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
            ratios[label] = {
                "ratio": None, "ci95": None, "per_seed_ratio": None,
                "status": "undefined",
                "reason": "The denominator RMSE is zero in the estimate or a paired bootstrap sample.",
                "numerator": numerator, "denominator": denominator,
            }
            return
        sample = boot[numerator] / boot[denominator]
        seed_den = np.asarray(estimates[denominator]["per_seed_rmse_px"])
        seed_num = np.asarray(estimates[numerator]["per_seed_rmse_px"])
        ratios[label] = {
            "ratio": estimates[numerator]["rmse_px"] / den,
            "ci95": np.quantile(sample, [.025, .975]).tolist(),
            "per_seed_ratio": [float(n / d) if d > 0 else None
                               for n, d in zip(seed_num, seed_den)],
            "status": "defined", "numerator": numerator, "denominator": denominator,
        }
    for control in ("no_edit", "wrong_actual_pair", "reset", "shuffled_memory", "wrong_geometry"):
        for kind in ("endpoint", "effect"):
            for scope in SCOPES:
                numerator = f"single_learned_{kind}_{scope}_mse"
                denominator = f"single_{control}_{kind}_{scope}_mse"
                add_ratio(f"learned_vs_{control}_{kind}_{scope}", numerator, denominator)
    for scope in SCOPES:
        add_ratio(f"learned_vs_wrong_geometry_matched_effect_{scope}",
                  f"single_learned_effect_{scope}_mse",
                  f"wrong_geometry_matched_effect_{scope}_mse")
    for h in range(3):
        add_ratio(f"learned_vs_no_edit_effect_two_hop_h{h}",
                  f"single_learned_effect_two_hop_h{h}_mse",
                  f"single_no_edit_effect_two_hop_h{h}_mse")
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
            "intervention": "Multiply the selected existing edge stiffness by 0.5; absent pairs are unchanged.",
            "all": "All four bodies across all queries and both selected-edge conditions.",
            "chain": "All three chain bodies, only on queries actuating a chain body.",
            "selected_pair": "The two selected-edge endpoints, on queries actuating any chain body.",
            "remote": "The third chain body outside the selected edge, on queries actuating any chain body.",
            "two_hop": "The third chain body, only when force is on the outer endpoint of the selected edge.",
            "isolated": "The isolated fourth body across all queries, including force on that body.",
            "driven": "The actuated chain body, only on chain-actuated queries.",
            "leakage": "Predicted post-minus-pre displacement on the isolated body.",
            "physical_effect": "True half-edge-minus-intact response magnitude, exactly equal to no-edit effect error.",
            "horizons": "h0=0.2 s, h1=0.6 s, h2=1.2 s; horizon diagnostics use every predeclared two-hop query.",
            "reset_control": "Endpoint prediction uses only fixed training-mean memory and selected pair; effect diagnostic still subtracts source-world original factual prediction.",
            "wrong_actual_pair": "Apply the learned edit for the other existing edge, then score against halving the intended edge.",
            "wrong_geometry": "Cycle the center identity axis [1,2,3,0] only in the decoder; retain original force recipient/vector and original factual effect baseline. A decoder-input mismatch diagnostic, not a coherent physical permutation or invariance claim.",
            "wrong_geometry_matched_effect": "The same wrong-geometry edited predictions, subtracting original-memory predictions at the same wrong geometry. Both this matched diagnostic and the common-source diagnostic compare to the true physical half-minus-intact effect.",
            "composition": "Secondary: halve each distinct edge once and compare with both-halved truth. Repeated same-edge edits are not evaluated because quarter-stiffness targets are absent.",
            "mean_factual": "Separate fixed training-world mean memory for each of the four factual mechanism states.",
        },
    }


def evaluate_split(split, seeds):
    if split.startswith("test"):
        from seal import verify
        verify()
        manifest = json.loads((ROOT / "results" / "test_manifest.json").read_text())
        expected = manifest["sha256"][split]
        if sha(ROOT / "data" / f"{split}.npz") != expected:
            raise AssertionError(f"Final data hash mismatch: {split}")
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
    colors = observed_action_colors(raw["q_before"][:, 0], raw["q_command"][:, 0])
    masks = response_masks(raw["edges"], colors)
    summary["scope_counts"] = {
        scope: {"body_query_entries_per_world": mask.sum(axis=(1, 2, 3)).tolist(),
                "horizons": int(raw["y_true"].shape[3]), "coordinates_per_body": 2,
                "description": "Counts pool both selected edges before averaging within each world."}
        for scope, mask in masks.items()}
    summary.update({"split": split, "data_sha256": sha(ROOT / "data" / f"{split}.npz"),
                    "checkpoints": provenance, "metric_keys": list(keys),
                    "example_axes": "[seed,up to 3 worlds,...]; trajectories are displacement pixels, q_before is normalized position."})
    save_json(output.with_suffix(".json"), summary)
    if split.startswith("test"):
        verify()
        if sha(ROOT / "data" / f"{split}.npz") != expected:
            raise AssertionError(f"Final data changed during evaluation: {split}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test", "test_ood"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    arguments = parser.parse_args()
    evaluate_split(arguments.split, arguments.seeds)
