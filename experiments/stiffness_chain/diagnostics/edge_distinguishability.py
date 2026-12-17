"""POST-HOC physical target diagnostic, outside the frozen experiment source.

No model is loaded or changed. For each intended edge, compare its exact
half-stiffness response with the response after halving the other actual edge.
All held-out worlds and predeclared queries enter the existing response masks.
This cannot establish what the learned representation encodes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import HORIZONS
from evaluate import (masked_world_mse, observed_action_colors, response_masks,
                      validate_branches)

SCOPES = ("all", "selected_pair", "remote", "two_hop")
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 39403


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_world_mse(separation, intended, other, draws):
    """RMS after within-world averaging; paired whole-world ratio intervals."""
    mean_sep, mean_intended, mean_other = [float(x.mean())
                                         for x in (separation, intended, other)]
    if mean_intended <= 0 or mean_other <= 0:
        raise ValueError("the diagnostic requires nonzero aggregate effects")
    sep_boot, intended_boot, other_boot = [x[draws].mean(axis=1)
                                          for x in (separation, intended, other)]
    ratio_boot = np.sqrt(sep_boot / intended_boot)
    cosine = (mean_intended + mean_other - mean_sep) / (2 * np.sqrt(mean_intended * mean_other))
    return {
        "target_separation_rms_px": np.sqrt(mean_sep),
        "target_separation_rms_px_ci95": np.quantile(np.sqrt(sep_boot), [.025, .975]).tolist(),
        "intended_half_minus_intact_effect_rms_px": np.sqrt(mean_intended),
        "other_half_minus_intact_effect_rms_px": np.sqrt(mean_other),
        "separation_over_intended_effect_rms_ratio": np.sqrt(mean_sep / mean_intended),
        "separation_over_intended_effect_rms_ratio_ci95": np.quantile(ratio_boot, [.025, .975]).tolist(),
        "intended_and_other_effect_cosine_similarity": float(cosine),
        "per_world_target_separation_mse_px2": separation.tolist(),
        "per_world_intended_effect_mse_px2": intended.tolist(),
        "per_world_other_effect_mse_px2": other.tolist(),
    }


def diagnose(raw, draws):
    validate_branches(raw)
    actions = observed_action_colors(raw["q_before"][:, 0], raw["q_command"][:, 0])
    masks = response_masks(raw["edges"], actions)
    truth = np.asarray(raw["y_true"], dtype=np.float64)
    intended = truth[:, 1:3]
    other = truth[:, [2, 1]]
    intact = truth[:, 0, None]
    separation, intended_effect, other_effect = intended - other, intended - intact, other - intact
    np.testing.assert_allclose(separation, intended_effect - other_effect, atol=1e-15, rtol=0)
    results = {}
    for scope in SCOPES:
        results[scope] = {}
        for label, h in [("all_horizons", slice(None))] + [
                (f"horizon_{float(t):g}s", slice(i, i + 1)) for i, t in enumerate(HORIZONS)]:
            errors = [x[:, :, :, h] for x in (separation, intended_effect, other_effect)]
            world_mses = [masked_world_mse(x, masks[scope]) for x in errors]
            record = summarize_world_mse(*world_mses, draws)
            # Every retained body/query contributes both coordinates and every
            # included horizon. Counts do not depend on physical response size.
            count = masks[scope].sum(axis=(1, 2, 3)) * errors[0].shape[3] * 2
            record["scalar_responses_per_world_min_max"] = [int(count.min()), int(count.max())]
            results[scope][label] = record
    return {"worlds": len(truth), "world_ids": raw["world_id"].tolist(),
            "scope_results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/edge_distinguishability.json")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "results/test_manifest.json").read_text())
    seal = json.loads((ROOT / "results/seal.json").read_text())
    assert all(sha(ROOT / name) == digest for name, digest in seal["sha256"].items()), \
        "a frozen experiment file differs from its pre-test seal"
    # Verify the predeclared scorer and simulator dependencies, without editing
    # any sealed file or making changes to the original analysis protocol.
    imports = ["src/data.py", "src/evaluate.py", "src/models.py", "src/train.py"]
    source_hashes = {name: sha(ROOT / name) for name in imports}
    assert all(source_hashes[name] == seal["sha256"][name] for name in imports)
    data_hashes, datasets = {}, {}
    for split in ("test", "test_ood"):
        path = ROOT / "data" / f"{split}.npz"
        data_hashes[split] = sha(path)
        assert data_hashes[split] == manifest["sha256"][split]
        with np.load(path, allow_pickle=False) as loaded:
            datasets[split] = {key: loaded[key] for key in loaded.files}
    np.testing.assert_array_equal(datasets["test"]["world_id"], datasets["test_ood"]["world_id"])
    n_worlds = len(datasets["test"]["world_id"])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n_worlds, size=(BOOTSTRAP_DRAWS, n_worlds))
    result = {
        "analysis_status": "POST-HOC diagnostic; not part of the sealed decision criteria.",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "code_path": "diagnostics/edge_distinguishability.py",
        "code_sha256": sha(__file__),
        "data_sha256": data_hashes,
        "sealed_dependency_sha256": source_hashes,
        "seal_sha256": sha(ROOT / "results/seal.json"),
        "all_pretest_sealed_file_hashes_verified_unchanged": True,
        "test_manifest_sha256": sha(ROOT / "results/test_manifest.json"),
        "units": "Pixels; physical simulator trajectories, not measured visual or model outputs.",
        "definition": "For intended edge e, separation is y_half(e) - y_half(other actual edge), scored on the intended-edge mask. Reference effect is y_half(e) - y_intact. Both edges are evaluated with equal weight, using every predeclared query and no signal threshold or outcome selection.",
        "aggregation": "Average squared scalar responses within each world, then average worlds, then take square root. Both xy coordinates and all included horizons count in every denominator.",
        "uncertainty": {"method": "Paired whole-world percentile bootstrap; no model seeds or model uncertainty enter this physical-only diagnostic.", "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "paired_iid_ood_resamples": True, "posthoc_unadjusted_intervals": True},
        "horizons_seconds": HORIZONS.tolist(),
        "interpretation_limit": "Target similarity can explain a weak wrong-edge contrast; it does not establish that the trained operator identifies the selected physical mechanism, and it does not excuse failure to demonstrate selected-edge-specific propagation. No causal-discovery or novelty claim follows.",
        "physical_explanation": "For an initially resting linear axial chain driven at outer A, the first nonzero short-time response at remote C is proportional to k_AB*k_BC times the two directional projection matrices and inverse masses (t^6/720 under a constant force). Halving either edge gives the same leading coefficient. Higher-order terms depend on the individual stiffnesses and other dynamics, so the two finite-time targets need not coincide. The horizons span a finite 0.2-second force pulse; the short-time expansion is explanatory and is not substituted for the simulated targets.",
        "splits": {split: diagnose(raw, draws) for split, raw in datasets.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for split, values in result["splits"].items():
        print(split)
        for scope in SCOPES:
            for horizon, metric in values["scope_results"][scope].items():
                print(f"  {scope:13s} {horizon:13s} separation={metric['target_separation_rms_px']:.8f} px, effect={metric['intended_half_minus_intact_effect_rms_px']:.8f} px, ratio={metric['separation_over_intended_effect_rms_ratio']:.6f}, cosine={metric['intended_and_other_effect_cosine_similarity']:.6f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
