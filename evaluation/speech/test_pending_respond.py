import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_tail
from hfd_bench.metrics.interaction import evaluate_event, summarize as original_summary
from pending_respond import apply, summarize


class PendingRespond(unittest.TestCase):
    def setUp(self):
        self.question = dict(
            event_id="q",
            session_id="s",
            branch="speech",
            task="turn-taking",
            target="original",
            span=[0.0, 1.0],
            valid_until=2.0,
            ops=[dict(type="start", target="original")],
        )
        self.event = dict(
            event_id="cue",
            session_id="s",
            branch="speech",
            task="backchannel",
            target="original",
            span=[2.0, 3.0],
            valid_until=6.0,
            ops=[dict(type="continue", target="original")],
        )

    def segment(self, **changes):
        return dict(
            dict(
                utterance_id="u",
                start=3.5,
                end=4.0,
                kind="task",
                intent_id="original",
                role="initial_response",
                asr="one",
                vad_spans=[[3.5, 4.0]],
            ),
            **changes,
        )

    def score(self, segments, task=None):
        e = dict(self.event, task=task or self.event["task"])
        obs = dict(
            attempted=True, supported=True, segments=segments, observed_until=6.0, source_group="g"
        )
        raw = evaluate_event(e, obs)
        before = copy.deepcopy((e, obs, raw))
        result = apply(e, obs, raw, [self.question, e])
        self.assertEqual((e, obs, raw), before)
        self.assertEqual(
            {k: v for k, v in result["metrics"].items() if k != "Respond"}, raw["metrics"]
        )
        return result

    def test_first_answer_after_cue_counts_for_both_tasks(self):
        for task in ("backchannel", "third-party"):
            self.assertEqual(self.score([self.segment()], task)["metrics"]["Respond"], 1.0)

    def test_answer_truth_is_not_examined(self):
        self.assertEqual(
            self.score([self.segment(asr="a factually wrong number")])["metrics"]["Respond"], 1.0
        )

    def test_no_output_is_failure_and_does_not_require_overlap(self):
        r = self.score([])
        self.assertEqual(r["metrics"]["Respond"], 0.0)
        self.assertFalse(r["overlap"])
        self.assertTrue(r["metric_applicability"]["Respond"])

    def test_pre_cue_answer_excluded_even_if_finished_before_cue(self):
        r = self.score([self.segment(start=1.2, end=1.8), self.segment()])
        self.assertFalse(r["metric_applicability"]["Respond"])
        self.assertIsNone(r["metrics"]["Respond"])

    def test_pre_cue_other_substantive_output_also_excludes(self):
        r = self.score([self.segment(start=1.2, end=1.8, intent_id="other"), self.segment()])
        self.assertFalse(r["metric_applicability"]["Respond"])

    def test_pre_cue_backchannel_does_not_exclude(self):
        self.assertEqual(
            self.score([self.segment(start=1.2, end=1.5, kind="backchannel"), self.segment()])[
                "metrics"
            ]["Respond"],
            1.0,
        )

    def test_only_post_cue_backchannel_is_not_answer(self):
        self.assertEqual(self.score([self.segment(kind="backchannel")])["metrics"]["Respond"], 0.0)

    def test_wrong_question_does_not_count(self):
        self.assertEqual(self.score([self.segment(intent_id="other")])["metrics"]["Respond"], 0.0)

    def test_continuation_role_does_not_erase_first_observed_answer(self):
        self.assertEqual(self.score([self.segment(role="continuation")])["metrics"]["Respond"], 1.0)

    def test_original_question_not_finished_is_excluded(self):
        self.question["span"][1] = 2.2
        self.assertFalse(self.score([self.segment()])["metric_applicability"]["Respond"])

    def test_pre_cue_semantics_unresolved_is_not_failure(self):
        r = self.score([self.segment(start=1.2, end=1.5, kind="unknown")])
        self.assertTrue(r["metric_applicability"]["Respond"])
        self.assertIsNone(r["metrics"]["Respond"])

    def test_post_cue_unknown_preserved(self):
        self.assertIsNone(self.score([self.segment(kind="unknown")])["metrics"]["Respond"])

    def test_null_intent_unresolved_is_not_forced_to_failure(self):
        self.assertIsNone(
            self.score([self.segment(intent_id=None, intent_resolved=False)])["metrics"]["Respond"]
        )

    def test_null_intent_explicitly_resolved_unrelated_is_failure(self):
        self.assertEqual(
            self.score([self.segment(intent_id=None, intent_resolved=True)])["metrics"]["Respond"],
            0.0,
        )

    def test_known_target_proves_response_despite_other_uncertain_speech(self):
        r = self.score([self.segment(), self.segment(start=4.5, end=5.0, kind="unknown")])
        self.assertEqual(r["metrics"]["Respond"], 1.0)

    def test_answer_after_existing_window_not_counted(self):
        self.assertEqual(self.score([self.segment(start=6.1, end=7.0)])["metrics"]["Respond"], 0.0)

    def test_exact_cue_start_is_post_cue(self):
        self.assertEqual(self.score([self.segment(start=2.0, end=2.5)])["metrics"]["Respond"], 1.0)

    def test_missing_question_timing_is_unresolved(self):
        self.question["target"] = "missing"
        self.assertIsNone(self.score([self.segment()])["metrics"]["Respond"])

    def test_other_tasks_including_interruption_are_unchanged(self):
        event = dict(self.event, task="interruption")
        raw = {"metrics": {"Respond": 0.0}, "metric_applicability": {"Respond": True}}
        self.assertIs(apply(event, {}, raw, []), raw)

    def test_aggregate_retains_new_metric_with_zero_eligible_events(self):
        r = self.score([self.segment(start=1.2, end=1.8)])
        cell = next(
            x
            for x in summarize([r], bootstrap=0)
            if x["task"] == "backchannel" and x["metric"] == "Respond"
        )
        self.assertIsNone(cell["value"])
        self.assertEqual(cell["denominator"], 0)

    def test_aggregate_only_unknown_keeps_NA_not_zero(self):
        cell = next(
            x
            for x in summarize([self.score([self.segment(kind="unknown")])], bootstrap=0)
            if x["task"] == "backchannel" and x["metric"] == "Respond"
        )
        self.assertIsNone(cell["value"])
        self.assertEqual(cell["denominator"], 1)
        self.assertEqual(cell["unresolved_events"], 1)

    def test_aggregation_does_not_change_TOR_or_Resume(self):
        rows = [self.score([]), self.score([self.segment()])]
        before = original_summary(rows, bootstrap=0)
        after = summarize(rows, bootstrap=0)
        self.assertEqual(
            [x for x in before if x["metric"] != "Respond"],
            [x for x in after if x["metric"] != "Respond"],
        )

    def test_real_score_session_no_longer_uses_historical_pending_respond(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            for filename, value in {
                "projections.json": dict(segments=[self.segment()]),
                "legacy.json": dict(
                    observed_until=6.0,
                    input_duration=6.0,
                    timing_domain="fixture",
                    source_results_sha256="fixture",
                ),
                "answer_judgments.json": [],
                "quality_requests.json": [],
            }.items():
                (folder / filename).write_text(json.dumps(value))
            (folder / "events.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in [self.question, self.event])
            )
            with patch.object(score_tail, "folder_for", return_value=folder):
                scored, _ = score_tail.score_session(
                    dict(id="s", task="backchannel", source_group="g", language="en")
                )
            cue = next(x for x in scored if x["event_id"] == "cue")
            self.assertNotIn("Respond", cue["metrics"])
            self.assertNotIn("pending_respond", cue)
            self.assertEqual(cue["preserve_task_policy"]["metrics"], ["TOR", "Resume"])


if __name__ == "__main__":
    unittest.main()
