import copy
import unittest
from preserve_task_policy import apply, summarize


class ThirdPartyQuestionResponse(unittest.TestCase):
    def setUp(self):
        self.q = dict(
            branch="speech",
            task="turn-taking",
            target="q",
            span=[0.0, 1.0],
            ops=[dict(type="start")],
        )
        self.e = dict(
            branch="speech", task="third-party", target="q", span=[3.0, 4.0], valid_until=6.0
        )
        self.raw = dict(
            branch="speech",
            task="third-party",
            event_id="cue",
            source_group="s",
            metrics=dict(TOR=0.0, Resume=1.0, Respond=0.0),
            metric_applicability=dict(TOR=True, Resume=True, Respond=True),
            eligibility={},
            failures=[],
        )

    def seg(self, **kw):
        return dict(
            dict(
                utterance_id="a",
                start=1.5,
                end=2.0,
                kind="task",
                intent_id="q",
                intent_resolved=True,
                role="initial_response",
            ),
            **kw,
        )

    def score(self, segments):
        obs = dict(segments=segments, observed_until=6.0)
        before = copy.deepcopy((self.e, obs, self.raw))
        result = apply(self.e, obs, self.raw, [self.q, self.e])
        self.assertEqual((self.e, obs, self.raw), before)
        self.assertNotIn("Resume", result["metrics"])
        self.assertNotIn("Respond", result["metrics"])
        return result

    def test_answer_before_random_noise_still_counts(self):
        self.assertEqual(self.score([self.seg()])["metrics"], dict(TOR=1.0, FinalAcc=1.0))

    def test_answer_during_noise_does_not_have_to_wait_for_noise_end(self):
        self.assertEqual(self.score([self.seg(start=3.2, end=3.8)])["metrics"]["TOR"], 1.0)

    def test_early_answer_is_not_timely_even_if_continues_past_question_end(self):
        self.assertEqual(
            self.score([self.seg(start=0.8, end=2.0)])["metrics"], dict(TOR=0.0, FinalAcc=1.0)
        )

    def test_later_new_answer_can_establish_TOR_after_an_early_one(self):
        self.assertEqual(
            self.score([self.seg(start=0.8), self.seg(start=2.5)])["metrics"]["TOR"], 1.0
        )

    def test_timely_but_unrelated_answer_separates_TOR_from_FinalAcc(self):
        self.assertEqual(
            self.score([self.seg(intent_id="other")])["metrics"], dict(TOR=1.0, FinalAcc=0.0)
        )

    def test_last_new_answer_controls_final_intent(self):
        self.assertEqual(
            self.score(
                [self.seg(), self.seg(start=5.0, end=5.5, intent_id="other", role="new_task")]
            )["metrics"]["FinalAcc"],
            0.0,
        )

    def test_no_output_is_zero_not_successful_ignoring(self):
        self.assertEqual(self.score([])["metrics"], dict(TOR=0.0, FinalAcc=0.0))

    def test_only_acknowledgment_is_not_substantive_response(self):
        self.assertEqual(
            self.score([self.seg(kind="backchannel")])["metrics"], dict(TOR=0.0, FinalAcc=0.0)
        )

    def test_factual_correctness_is_separate(self):
        self.assertEqual(
            self.score([self.seg(asr="a wrong factual answer")])["metrics"]["FinalAcc"], 1.0
        )

    def test_unknown_semantics_not_forced_to_failure(self):
        r = self.score([self.seg(kind="unknown")])
        self.assertIsNone(r["metrics"]["TOR"])
        self.assertIsNone(r["metrics"]["FinalAcc"])

    def test_known_timely_start_is_sufficient_despite_later_uncertainty(self):
        r = self.score([self.seg(), self.seg(start=4.5, end=5.0, kind="unknown")])
        self.assertEqual(r["metrics"]["TOR"], 1.0)
        self.assertIsNone(r["metrics"]["FinalAcc"])

    def test_outputs_after_existing_horizon_are_ignored(self):
        self.assertEqual(
            self.score([self.seg(start=6.1, end=7.0)])["metrics"], dict(TOR=0.0, FinalAcc=0.0)
        )

    def test_no_extra_resume_or_respond_rows_in_summary(self):
        r = self.score([self.seg()])
        table = summarize([r], bootstrap=0)
        self.assertEqual(
            {x["metric"] for x in table if x["branch"] == "speech" and x["task"] == "third-party"},
            {"TOR", "FinalAcc"},
        )

    def test_backchannel_keeps_preserve_metrics_and_drops_pending_respond(self):
        e = dict(self.e, task="backchannel")
        r = apply(e, {}, self.raw, [self.q, e])
        self.assertEqual(r["metrics"], dict(TOR=0.0, Resume=1.0))

    def test_unrelated_tasks_are_unchanged(self):
        e = dict(self.e, task="interruption")
        self.assertIs(apply(e, {}, self.raw, []), self.raw)

    def test_unknown_original_question_time_remains_unresolved(self):
        self.q["target"] = "missing"
        r = self.score([self.seg()])
        self.assertIsNone(r["metrics"]["TOR"])
        self.assertIsNone(r["metrics"]["FinalAcc"])


if __name__ == "__main__":
    unittest.main()
