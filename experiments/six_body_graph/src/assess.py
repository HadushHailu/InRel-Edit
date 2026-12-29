"""Apply predeclared graph-study decisions to saved paired summaries.

This module never selects models, creates physical targets, or recomputes a CI.
Each claim retains its own comparisons. There is deliberately no overall pass
flag combining editing, transfer, preservation, composition, and baselines.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("iid_seen_long", "topology_seen_long",
              "iid_unseen_long", "topology_unseen_long")
PRIMARY = ("correct_vs_no_edit_endpoint_all", "correct_vs_no_edit_effect_all",
           "correct_vs_wrong_actual_edge_effect_all", "factual_full_vs_shuffled")
BUDGET_METRICS = ("factual_full_mse", "single_correct_endpoint_all_mse",
                  "single_correct_effect_all_mse",
                  "single_correct_effect_remote_distant_mse",
                  "single_correct_leakage_isolated_mse")
CLAIMS = {"iid_seen_long": "IID single-edit feasibility",
          "topology_seen_long": "Transfer to the held-out topology",
          "iid_unseen_long": "Unseen-strength interpolation on IID worlds",
          "topology_unseen_long": "Unseen-strength interpolation on held-out topology"}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_safe(value):
    """Undefined numeric inputs stay missing, never become JSON NaN or zero."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def ratio_check(summary, key, threshold=1.0, inclusive=False):
    """Check the saved upper paired CI, with undefined evidence kept explicit."""
    source = summary.get("ratios", {}).get(key)
    result = {"ratio_key": key, "upper_ci_threshold": threshold,
              "operator": "<=" if inclusive else "<", "supports_claim": False,
              "decision_status": "undefined"}
    if source is None:
        result.update(source_status="missing", ratio=None, ci95=None,
                      reason="Required saved ratio is missing.")
        return result
    result.update(_json_safe(source))
    result["source_status"] = source.get("status", "missing_status")
    # Do not let a malformed upstream entry override the decision fields.
    result.update(ratio_key=key, upper_ci_threshold=threshold,
                  operator="<=" if inclusive else "<", supports_claim=False,
                  decision_status="undefined")
    ratio, interval = source.get("ratio"), source.get("ci95")
    if source.get("status") != "defined":
        result["reason"] = "Saved comparison is not defined; this is not evidence of support."
    elif not (_finite(ratio) and ratio >= 0 and isinstance(interval, (list, tuple))
              and len(interval) == 2 and all(_finite(x) and x >= 0 for x in interval)
              and interval[0] <= interval[1]):
        result["reason"] = "Saved ratio or interval is missing, nonfinite, or invalid."
    elif not (_finite(source.get("n_eligible_worlds")) and source["n_eligible_worlds"] > 0):
        result["reason"] = "No positive eligible-world count is available."
    else:
        supported = interval[1] <= threshold if inclusive else interval[1] < threshold
        result.update(supports_claim=supported,
                      decision_status="supported" if supported else "not_supported",
                      reason="Upper paired 95% CI satisfies the declared rule." if supported
                      else "Upper paired 95% CI does not satisfy the declared rule.")
    return result


def _checks(summary, keys):
    return {key: ratio_check(summary, key) for key in keys}


def _metrics(summary, keys):
    source = summary.get("metrics", {})
    return {key: _json_safe(source.get(key, {"status": "missing", "rmse": None, "ci95": None}))
            for key in keys}


def _composition(summary):
    repeated = {}
    for factor, product, interpretation in (
        ("075", .5625, "Unseen product inside the training multiplier interval; sequential memory inputs are unseen."),
        ("050", .25, "Composition plus multiplier and partial stiffness extrapolation; not a pure composition test.")):
        keys = [f"repeat_{factor}_sequential_vs_{control}_{measure}_{scope}"
                for control in ("no_edit", "product", "single", "direct_product")
                for measure in ("endpoint", "effect")
                for scope in ("all", "remote_distant", "isolated")]
        absolute = [f"repeat_{factor}_{mode}_{measure}_{scope}_mse"
                    for mode in ("sequential", "product", "single", "direct_product", "no_edit")
                    for measure in ("endpoint", "effect")
                    for scope in ("all", "remote_distant", "isolated")]
        absolute += [f"repeat_{factor}_sequential_product_drift_mse"]
        repeated[factor] = {"product_multiplier": product, "interpretation": interpretation,
                            "comparisons": _checks(summary, keys),
                            "physical_accuracy_and_agreement": _metrics(summary, absolute)}
    distinct = {}
    for order in ("forward", "reverse"):
        keys = [f"distinct_{order}_vs_{control}_{measure}_all"
                for control in ("no_edit", "best_single") for measure in ("endpoint", "effect")]
        distinct[order] = _checks(summary, keys)
    absolute = [f"distinct_{mode}_{measure}_{scope}_mse"
                for mode in ("forward", "reverse", "no_edit", "single", "best_single")
                for measure in ("endpoint", "effect") for scope in ("all", "isolated")]
    absolute += ["distinct_order_response_drift_mse"]
    return {"same_edge": repeated,
            "distinct_edges": {"comparisons_by_order": distinct,
                               "physical_accuracy_and_order_drift": _metrics(summary, absolute),
                               "best_single_note": "Oracle partial-edit comparator selected per world by overall endpoint MSE; not an equal-information model."},
            "interpretation": "Every comparison is separate. Agreement between wrong predictions does not establish physical accuracy, exact invariance, or an edit algebra."}


def assess_condition(summary, name):
    if name not in CONDITIONS:
        raise ValueError(f"Unknown long condition: {name}")
    primary = _checks(summary, PRIMARY)
    if any(value["decision_status"] == "undefined" for value in primary.values()):
        status = "incomplete_evidence"
    elif all(value["supports_claim"] for value in primary.values()):
        status = "supported"
    else:
        status = "not_supported"
    strength = [f"correct_vs_{control}_{measure}_{scope}"
                for control in ("wrong_strength", "nearest_trained_strength")
                for measure in ("endpoint", "effect") for scope in ("all", "selected")]
    direct = [f"correct_vs_direct_conditioned_{measure}_all" for measure in ("endpoint", "effect")]
    history = [f"correct_vs_{control}_{measure}_all"
               for control in ("shuffled_memory", "shuffled_effect_only")
               for measure in ("endpoint", "effect")]
    trajectory = {}
    for scope in ("all", "remote_distant"):
        trajectory[scope] = {
            "effect_comparisons": _checks(summary, [f"correct_vs_no_edit_effect_{scope}_h{h}" for h in range(6)]),
            "absolute_errors_and_physical_effect": _metrics(summary,
                [f"{prefix}_{scope}_h{h}_mse" for prefix in ("physical_effect", "single_correct_effect", "single_no_edit_effect") for h in range(6)])}
    physical = [f"{prefix}_{scope}_mse" for prefix in
                ("physical_effect", "physical_target_separation", "physical_strength_separation")
                for scope in ("all", "selected", "remote_distant", "isolated")]
    reference = [f"single_{mode}_{measure}_all_mse"
                 for mode in ("correct", "no_edit", "wrong_actual_edge", "direct_conditioned", "reencoded_post_history")
                 for measure in ("endpoint", "effect")]
    return {"claim": CLAIMS[name], "single_edit": {"status": status, "checks": primary},
            "preservation": {
                "noninferiority": ratio_check(summary, "correct_vs_no_edit_endpoint_isolated", 1.10, True),
                "absolute_metrics": _metrics(summary, ["single_correct_endpoint_isolated_mse",
                    "single_no_edit_endpoint_isolated_mse", "single_correct_leakage_isolated_mse"]),
                "interpretation": "The 10% endpoint noninferiority margin is separate from single-edit support and does not establish zero leakage."},
            "strength_controls": {"comparisons": _checks(summary, strength),
                "interpretation": "Secondary command-use comparisons; unseen strengths are finite interpolation tests, not arbitrary continuous control."},
            "direct_effect_comparison": {"comparisons": _checks(summary, direct),
                "interpretation": "A supported comparison licenses the corresponding descriptive advantage. Direct-baseline superiority is not required for single-edit feasibility."},
            "edit_history_dependence": {"comparisons": _checks(summary, history),
                "absolute_metrics": _metrics(summary, [f"single_{control}_{measure}_all_mse"
                    for control in ("shuffled_memory", "shuffled_effect_only")
                    for measure in ("endpoint", "effect")]),
                "interpretation": "The secondary shuffled_effect_only control subtracts the shuffled memory's own factual baseline and adds the resulting effect to the correct source baseline. It separates effect dependence on individual history from factual-history prediction accuracy; primary gates are unchanged."},
            "composition": _composition(summary), "trajectory": trajectory,
            "absolute_single_edit_metrics": _metrics(summary, reference),
            "physical_target_discriminability": _metrics(summary, physical),
            "no_op_diagnostics": _metrics(summary, ["identity_response_drift_mse", "absent_response_drift_mse"]),
            "notes": ["The re-encoded post-edit-history reference has privileged information and is diagnostic only.",
                      "Identity at alpha=1 is imposed by architecture; absent-pair evaluation averages every absent pair per world.",
                      "Strength and composition conditions reuse these worlds; they are not additional independent populations."],
            "source": {key: _json_safe(summary.get(key)) for key in
                       ("split", "strengths", "budget", "n_worlds", "seeds", "bootstrap_draws", "bootstrap_seed",
                        "interval_scope", "protocol_sha256", "seal_sha256")}}


def assess_results(summaries, budget_comparison):
    missing = set(CONDITIONS) - set(summaries)
    if missing:
        raise ValueError(f"Missing required long conditions: {sorted(missing)}")
    if any(not isinstance(summaries[name], dict) or not summaries[name] for name in CONDITIONS):
        raise ValueError("A required condition summary is empty or invalid")
    missing_budgets = {"iid", "topology"} - set(budget_comparison)
    if missing_budgets:
        raise ValueError(f"Missing paired budget summaries: {sorted(missing_budgets)}")
    budgets = {}
    for split in ("iid", "topology"):
        summary = budget_comparison[split]
        if not isinstance(summary, dict) or not summary:
            raise ValueError(f"Empty or invalid paired budget summary: {split}")
        budgets[split] = {"comparisons": _checks(summary, [f"long_vs_short_{key}" for key in BUDGET_METRICS]),
                         "absolute_metrics": _metrics(summary,
                             [f"{budget}_{key}" for budget in ("short", "long") for key in BUDGET_METRICS])}
    return {"schema_version": 1,
            "conditions": {name: assess_condition(summaries[name], name) for name in CONDITIONS},
            "longer_training": {"by_population": budgets,
                "interpretation": "Long/short ratios use the same worlds. Both factual and editor training budgets change; the short factual checkpoint is a prefix of the long trajectory."},
            "decision_scope": "No overall pass flag. Keep each condition, preservation, direct-baseline comparison, trajectory horizon, and composition comparison separate.",
            "interval_scope": "Saved paired whole-world 95% bootstrap intervals after averaging squared error across three fitted seeds. Conditional on these training data and fits; no retraining-population inference or multiple-comparison-adjusted discovery claim.",
            "units": "Physical displacement multiplied by 20; not pixels."}


def load_existing_results(results_dir):
    results_dir = Path(results_dir)
    paths = {name: results_dir / f"evaluation_{name}.json" for name in CONDITIONS}
    paths["budget_comparison"] = results_dir / "budget_comparison.json"
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required completed evaluation files are missing: " + ", ".join(missing))
    records = {name: json.loads(path.read_text()) for name, path in paths.items()}
    budgets = records.pop("budget_comparison")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}
    return records, budgets, hashes


def validate_condition_metadata(summaries):
    """A valid seal does not make mislabeled condition files interchangeable."""
    strengths = {"seen": [.5, .75, 1.25, 1.5], "unseen": [.625, .875, 1.125, 1.375]}
    for name in CONDITIONS:
        split, strength, budget = name.split("_")
        record = summaries[name]
        if (record.get("split") != split or record.get("budget") != budget
                or record.get("strengths") != strengths[strength]):
            raise AssertionError(f"Saved summary metadata does not match condition filename: {name}")


def main():
    # This is an assessment of completed final evaluations, never a substitute
    # for the run_evaluation entry point or its frozen-source/data checks.
    summaries, budgets, source_hashes = load_existing_results(ROOT / "results")
    validate_condition_metadata(summaries)
    from run_evaluation import verify_seal, verify_final_data
    verify_seal()
    verify_final_data()
    result = assess_results(summaries, budgets)
    result["source_files_sha256"] = source_hashes
    protocol_hash = hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest()
    seal_hash = hashlib.sha256((ROOT / "results" / "seal.json").read_bytes()).hexdigest()
    for name, summary in summaries.items():
        if summary.get("protocol_sha256") != protocol_hash or summary.get("seal_sha256") != seal_hash:
            raise AssertionError(f"Saved summary provenance does not match the frozen run: {name}")
    verify_seal()
    verify_final_data()
    path = ROOT / "results" / "decision.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    for name, condition in result["conditions"].items():
        print(f"{name}: single-edit {condition['single_edit']['status']}; "
              f"preservation {condition['preservation']['noninferiority']['decision_status']}")
    print(path)


if __name__ == "__main__":
    main()
