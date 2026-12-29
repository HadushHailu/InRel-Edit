import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from assess import (BUDGET_METRICS, CONDITIONS, PRIMARY, assess_condition,
                    assess_results, load_existing_results, ratio_check,
                    validate_condition_metadata)


def entry(ratio=.8, ci=(.7, .9), status="defined", worlds=384):
    return {"numerator": "numerator_mse", "denominator": "denominator_mse",
            "ratio": ratio, "ci95": list(ci) if ci is not None else None,
            "status": status, "n_eligible_worlds": worlds, "n_total_worlds": 384,
            "per_seed_ratio": [.75, .8, .85]}


def summary():
    ratios = {key: entry() for key in PRIMARY}
    ratios["correct_vs_no_edit_endpoint_isolated"] = entry(1.01, (.98, 1.08))
    return {"ratios": ratios, "metrics": {"single_correct_leakage_isolated_mse":
            {"rmse": .025, "ci95": [.02, .03], "status": "defined"}}, "n_worlds": 384}


def budgets():
    return {split: {"ratios": {f"long_vs_short_{key}": entry()
                              for key in BUDGET_METRICS}, "metrics": {}}
            for split in ("iid", "topology")}


class AssessmentTests(unittest.TestCase):
    def test_strict_upper_bound_and_crossing(self):
        for interval, expected in [((.5, .999), True), ((.5, 1), False), ((.5, 1.2), False)]:
            with self.subTest(interval=interval):
                result = ratio_check({"ratios": {"x": entry(.8, interval)}}, "x")
                self.assertEqual(result["supports_claim"], expected)
                self.assertEqual(result["ci95"], list(interval))
                self.assertEqual(result["n_eligible_worlds"], 384)
        self.assertFalse(ratio_check({"ratios": {"x": entry(.1, (.09, 1.01))}}, "x")["supports_claim"])

    def test_preservation_inclusive_boundary(self):
        for upper, expected in [(1.1, True), (1.1000001, False)]:
            result = ratio_check({"ratios": {"x": entry(1.01, (.9, upper))}}, "x", 1.1, True)
            self.assertEqual(result["supports_claim"], expected)
            self.assertEqual(result["operator"], "<=")

    def test_null_and_invalid_never_support(self):
        cases = [entry(None, None, "zero_denominator"), entry(None, None, "empty_scope", 0),
                 entry(.8, None), entry(.8, (.9, .7)), entry(float("nan")),
                 entry(.8, (.7, float("inf"))), entry(.8, (.7, .9), worlds=0)]
        for value in cases:
            with self.subTest(value=value):
                result = ratio_check({"ratios": {"x": value}}, "x")
                self.assertFalse(result["supports_claim"])
                self.assertEqual(result["decision_status"], "undefined")
                json.dumps(result, allow_nan=False)
        result = ratio_check({"ratios": {}}, "missing")
        self.assertEqual(result["source_status"], "missing")
        self.assertFalse(result["supports_claim"])

    def test_direct_and_preservation_are_separate_from_main_claim(self):
        source = summary()
        source["ratios"]["correct_vs_no_edit_endpoint_isolated"] = entry(1.4, (1.2, 1.6))
        source["ratios"]["correct_vs_direct_conditioned_effect_all"] = entry(1.3, (1.2, 1.4))
        result = assess_condition(source, "iid_seen_long")
        self.assertEqual(result["single_edit"]["status"], "supported")
        self.assertFalse(result["preservation"]["noninferiority"]["supports_claim"])
        direct = result["direct_effect_comparison"]["comparisons"]
        self.assertFalse(direct["correct_vs_direct_conditioned_effect_all"]["supports_claim"])
        self.assertEqual(result["preservation"]["absolute_metrics"]["single_correct_leakage_isolated_mse"]["rmse"], .025)

    def test_missing_primary_is_incomplete_not_success(self):
        source = summary()
        del source["ratios"][PRIMARY[-1]]
        result = assess_condition(source, "iid_seen_long")
        self.assertEqual(result["single_edit"]["status"], "incomplete_evidence")
        self.assertFalse(result["single_edit"]["checks"][PRIMARY[-1]]["supports_claim"])

    def test_conditions_and_composition_do_not_collapse(self):
        sources = {name: summary() for name in CONDITIONS}
        sources["topology_seen_long"]["ratios"][PRIMARY[0]] = entry(.95, (.9, 1.02))
        sources["iid_seen_long"]["ratios"].update({
            "repeat_075_sequential_vs_no_edit_effect_all": entry(),
            "repeat_075_sequential_vs_product_effect_all": entry(1.1, (.9, 1.3)),
            "repeat_050_sequential_vs_no_edit_effect_all": entry(1.4, (1.2, 1.6))})
        result = assess_results(sources, budgets())
        self.assertEqual(result["conditions"]["iid_seen_long"]["single_edit"]["status"], "supported")
        self.assertEqual(result["conditions"]["topology_seen_long"]["single_edit"]["status"], "not_supported")
        composition = result["conditions"]["iid_seen_long"]["composition"]["same_edge"]
        self.assertTrue(composition["075"]["comparisons"]["repeat_075_sequential_vs_no_edit_effect_all"]["supports_claim"])
        self.assertFalse(composition["075"]["comparisons"]["repeat_075_sequential_vs_product_effect_all"]["supports_claim"])
        self.assertFalse(composition["050"]["comparisons"]["repeat_050_sequential_vs_no_edit_effect_all"]["supports_claim"])
        self.assertEqual(composition["050"]["product_multiplier"], .25)
        self.assertNotIn("all_pass", result)
        self.assertNotIn("supports_claim", result)
        self.assertNotIn("supports_claim", result["conditions"]["iid_seen_long"]["composition"])
        json.dumps(result, allow_nan=False)

    def test_budget_checks_are_population_and_metric_specific(self):
        source = budgets()
        key = "long_vs_short_single_correct_effect_all_mse"
        source["topology"]["ratios"][key] = entry(1.2, (1.1, 1.3))
        result = assess_results({name: summary() for name in CONDITIONS}, source)
        comparisons = result["longer_training"]["by_population"]
        self.assertTrue(comparisons["iid"]["comparisons"][key]["supports_claim"])
        self.assertFalse(comparisons["topology"]["comparisons"][key]["supports_claim"])
        self.assertTrue(comparisons["topology"]["comparisons"]["long_vs_short_factual_full_mse"]["supports_claim"])

    def test_missing_or_empty_condition_cannot_vacuously_pass(self):
        sources = {name: summary() for name in CONDITIONS}
        for invalid in ({}, {key: value for key, value in sources.items() if key != CONDITIONS[-1]},
                        {**sources, CONDITIONS[-1]: {}}):
            with self.assertRaises(ValueError):
                assess_results(invalid, budgets())
        with self.assertRaises(ValueError):
            assess_results(sources, {"iid": budgets()["iid"]})

    def test_input_loading_requires_every_completed_file_and_preserves_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in CONDITIONS:
                (root / f"evaluation_{name}.json").write_text(json.dumps(summary()))
            with self.assertRaises(FileNotFoundError):
                load_existing_results(root)
            self.assertFalse((root / "decision.json").exists())
            (root / "budget_comparison.json").write_text(json.dumps(budgets()))
            sources, budget, hashes = load_existing_results(root)
            self.assertEqual(set(sources), set(CONDITIONS))
            self.assertEqual(set(budget), {"iid", "topology"})
            self.assertEqual(len(hashes), 5)
            self.assertTrue(all(len(value) == 64 for value in hashes.values()))
            original = copy.deepcopy(sources)
            assess_results(sources, budget)
            self.assertEqual(sources, original)

    def test_assessment_keys_match_real_evaluator_on_synthetic_worlds(self):
        # Development-only worlds and untrained models check the complete
        # evaluator/assessor interface without any final data or checkpoints.
        import numpy as np
        import torch
        from data import make_split
        from evaluate import evaluate_models, summarize
        from models import HistoryEncoder, ResponseDecoder, LatentEditor, DirectEffect
        torch.set_num_threads(2)
        torch.manual_seed(87023)
        raw = make_split(3, 87023)
        scores, _ = evaluate_models(raw, HistoryEncoder(), ResponseDecoder(), LatentEditor(),
                                   direct_model=DirectEffect(), batch_size=2)
        saved = summarize({key: np.stack([value] * 3) for key, value in scores.items()},
                          raw['world_id'], [0, 1, 2], bootstrap_draws=20)
        assessed = assess_condition(saved, "iid_seen_long")

        def check_nested(value):
            if isinstance(value, dict):
                self.assertNotEqual(value.get("source_status"), "missing")
                self.assertNotEqual(value.get("status"), "missing")
                for child in value.values():
                    check_nested(child)
            elif isinstance(value, list):
                for child in value:
                    check_nested(child)
        check_nested(assessed)
        json.dumps(assessed, allow_nan=False)

    def test_mislabeled_summaries_fail_even_with_same_run_provenance(self):
        sources = {name: {**summary(), "split": name.split("_")[0], "budget": "long",
                         "strengths": ([.5, .75, 1.25, 1.5] if "_seen_" in name
                                       else [.625, .875, 1.125, 1.375])} for name in CONDITIONS}
        validate_condition_metadata(sources)
        for key, value in [("split", "topology"), ("strengths", [.625, .875, 1.125, 1.375]),
                           ("budget", "short")]:
            bad = copy.deepcopy(sources)
            bad["iid_seen_long"][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate_condition_metadata(bad)


if __name__ == "__main__":
    unittest.main()
