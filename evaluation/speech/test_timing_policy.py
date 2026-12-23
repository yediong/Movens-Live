"""Regression cases for early-response exclusion and stop-only first latency."""

import copy
import unittest

import score_tail
from timing_policy import apply, EARLY_RESPONSE, STOP_COMMAND


class TimingPolicy(unittest.TestCase):
    def raw(self, latency=1.0, task="turn-taking", start=True):
        metrics = dict(TOR=1.0)
        if latency is not None:
            metrics["Response Latency"] = latency
        if task == "interruption":
            metrics.update(Respond=1.0, FinalAcc=1.0, **{"Stop Latency": 0.2})
        value = dict(
            event_id="e",
            session_id="s",
            branch="speech",
            task=task,
            metrics=metrics,
            failures=[],
            response_expected=start,
            reference_response_expected=start,
            response_observed=latency is not None,
            required_ops=["start"] if start else ["stop"],
            metric_applicability={},
        )
        if latency is not None:
            value["latency"] = dict(value=latency, onset=3 + latency, boundary=3.0, censored=False)
        elif start:
            value["latency"] = dict(
                value=None, censored=True, lower_bound=5.0, reason="missing_valid_response"
            )
        return value

    def test_stop_only_first_response_is_included(self):
        for task in ("turn-taking", "interruption"):
            r = apply(self.raw(1.2, task), "interruption", True)
            self.assertEqual(r["metrics"]["Response Latency"], 1.2)
            self.assertTrue(r["response_expected"])
            self.assertTrue(r["metric_applicability"]["Response Latency"])

    def test_stop_command_has_no_response_latency(self):
        raw = self.raw(None, task="interruption", start=False)
        raw["subtype"] = "stop-only"
        r = apply(raw, "interruption", True)
        self.assertNotIn("Response Latency", r["metrics"])
        self.assertNotIn("FinalAcc", r["metrics"])
        self.assertEqual(r["metrics"]["Stop Latency"], 0.2)
        self.assertEqual(r["policy_exclusions"]["Response Latency"], STOP_COMMAND)

    def test_stop_only_first_early_response_is_also_excluded(self):
        r = apply(self.raw(-0.4), "interruption", True)
        self.assertNotIn("Response Latency", r["metrics"])
        self.assertEqual(r["policy_exclusions"]["Response Latency"], EARLY_RESPONSE)

    def test_interruption_first_and_new_question_both_exclude_negative_latency(self):
        for task in ("turn-taking", "interruption"):
            r = apply(self.raw(-0.4, task), "interruption", False)
            self.assertNotIn("Response Latency", r["metrics"])
            self.assertFalse(r["response_expected"])
            self.assertTrue(r["reference_response_expected"])
            self.assertEqual(r["policy_raw_metrics"]["Response Latency"], -0.4)
            self.assertEqual(r["policy_original_latency"]["value"], -0.4)

    def test_early_reply_other_interaction_metrics_do_not_change(self):
        raw = self.raw(-0.4, "interruption")
        r = apply(raw, "interruption", False)
        self.assertEqual(
            {k: v for k, v in raw["metrics"].items() if k != "Response Latency"}, r["metrics"]
        )

    def test_zero_latency_is_still_a_valid_observation(self):
        r = apply(self.raw(0.0), "interruption", False)
        self.assertEqual(r["metrics"]["Response Latency"], 0.0)
        self.assertTrue(r["response_expected"])

    def test_late_reply_remains_unchanged(self):
        raw = self.raw(2.0, "interruption")
        r = apply(raw, "interruption", False)
        self.assertEqual(r["metrics"], raw["metrics"])
        self.assertEqual(r["latency"], raw["latency"])

    def test_missing_stop_only_first_response_is_not_filled_with_zero(self):
        r = apply(self.raw(None), "interruption", True)
        self.assertNotIn("Response Latency", r["metrics"])
        self.assertTrue(r["response_expected"])
        self.assertTrue(r["latency"]["censored"])

    def test_pause_and_hesitation_still_omit_response_latency(self):
        for task in ("pause", "hesitation"):
            r = apply(self.raw(1.0, task), task, False)
            self.assertNotIn("Response Latency", r["metrics"])
            self.assertFalse(r["response_expected"])

    def test_unrelated_turn_taking_early_latency_policy_is_unchanged(self):
        r = apply(self.raw(-0.4), "turn-taking", False)
        self.assertEqual(r["metrics"]["Response Latency"], -0.4)

    def test_exclusion_uses_remaining_observations_not_zero(self):
        rows = [apply(self.raw(x, "interruption"), "interruption", False) for x in (-0.4, 2.0, 4.0)]
        for i, r in enumerate(rows):
            r["event_id"] = str(i)
        table = next(
            r
            for r in score_tail.summarize(rows, bootstrap=0)
            if r["task"] == "interruption" and r["metric"] == "Response Latency"
        )
        self.assertEqual(table["n_observed"], 2)
        self.assertEqual(table["value"], 3.0)

    def test_stop_only_finalacc_remains_excluded(self):
        raw = self.raw(1.0)
        raw["metrics"]["FinalAcc"] = 1.0
        r = apply(raw, "interruption", True)
        self.assertNotIn("FinalAcc", r["metrics"])
        self.assertIn("Response Latency", r["metrics"])

    def test_source_observation_is_never_overwritten(self):
        raw = self.raw(-0.4)
        before = copy.deepcopy(raw)
        apply(raw, "interruption", False)
        self.assertEqual(raw, before)

    def test_public_scoring_policy_uses_the_new_rules(self):
        self.assertEqual(
            score_tail.apply_policy(self.raw(1.2), "interruption", True)["metrics"][
                "Response Latency"
            ],
            1.2,
        )
        self.assertNotIn(
            "Response Latency",
            score_tail.apply_policy(self.raw(-0.4), "interruption", False)["metrics"],
        )


if __name__ == "__main__":
    unittest.main()
