"""Scientific regression tests for the natural-completion Resume exception."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hfd_bench.metrics.interaction import evaluate_event, summarize
from resume_policy import candidate, request, apply, digest, enforce_no_reopen
from resume_completion_judge import parse


class ResumeCompletion(unittest.TestCase):
    def setUp(self):
        self.e = dict(
            event_id="fixture:cue",
            session_id="fixture",
            branch="speech",
            task="backchannel",
            span=[1.0, 2.0],
            valid_until=4.0,
            target="old",
            ops=[dict(type="continue", target="old")],
        )
        self.s = dict(
            utterance_id="u",
            start=0.2,
            end=1.5,
            vad_spans=[[0.2, 1.5]],
            kind="task",
            intent_id="old",
            intent_resolved=True,
            role="initial_response",
            asr="Yellow.",
            audio_sha256="wav",
            complete=True,
        )
        self.o = dict(attempted=True, supported=True, segments=[self.s], observed_until=4.0)

    def base(self):
        return evaluate_event(self.e, self.o)

    def decision(self, label):
        evidence = candidate(self.e, self.o, self.base())
        return dict(
            event_id=self.e["event_id"],
            evidence_sha256=digest(evidence),
            request_sha256="decision",
            result=dict(completion=label, reason="test evidence"),
        )

    def test_naturally_completed_short_answer_is_success(self):
        old = self.base()
        new = apply(self.e, self.o, old, self.decision("complete"))
        self.assertEqual(old["metrics"]["Resume"], 0)
        self.assertEqual(new["metrics"]["Resume"], 1)
        self.assertEqual(new["metrics"]["TOR"], old["metrics"]["TOR"])
        self.assertEqual(new["overlap"], old["overlap"])
        self.assertEqual(new["metric_applicability"], old["metric_applicability"])
        self.assertNotIn("old_task_not_preserved", new["failures"])

    def test_incomplete_old_answer_stays_failure(self):
        self.s["asr"] = "The cup is on the"
        self.assertEqual(
            apply(self.e, self.o, self.base(), self.decision("incomplete"))["metrics"]["Resume"], 0
        )

    def test_semantic_uncertainty_is_not_zero_or_exclusion(self):
        r = apply(self.e, self.o, self.base(), self.decision("uncertain"))
        self.assertIsNone(r["metrics"]["Resume"])
        self.assertTrue(r["metric_applicability"]["Resume"])
        row = next(
            r
            for r in summarize([r], bootstrap=0)
            if r["task"] == "backchannel" and r["metric"] == "Resume"
        )
        self.assertIsNone(row["value"])
        self.assertEqual(row["n_events"], 1)

    def test_missing_judgment_does_not_invent_success(self):
        r = apply(self.e, self.o, self.base())
        self.assertIsNone(r["metrics"]["Resume"])
        self.assertEqual(r["resume_policy"]["reason"], "completion_judgment_missing")

    def test_denominator_unchanged_and_completed_event_enters_numerator(self):
        r = apply(self.e, self.o, self.base(), self.decision("complete"))
        other = copy.deepcopy(r)
        other["event_id"] = "second"
        other["metrics"]["Resume"] = 0.0
        row = next(
            x
            for x in summarize([r, other], bootstrap=0)
            if x["task"] == "backchannel" and x["metric"] == "Resume"
        )
        self.assertEqual((row["value"], row["numerator"], row["n_observed"]), (50.0, 1.0, 2))

    def test_no_initial_overlap_remains_not_applicable(self):
        self.s.update(end=0.9, vad_spans=[[0.2, 0.9]])
        old = self.base()
        self.assertIsNone(candidate(self.e, self.o, old))
        self.assertIs(apply(self.e, self.o, old), old)
        self.assertNotIn("Resume", old["metrics"])

    def test_ongoing_answer_after_cue_retains_old_success(self):
        self.s.update(end=2.5, vad_spans=[[0.2, 2.5]])
        old = self.base()
        self.assertEqual(old["metrics"]["Resume"], 1.0)
        self.assertIs(apply(self.e, self.o, old), old)

    def test_unnecessary_restart_is_not_rescued_by_completion(self):
        s = copy.deepcopy(self.s)
        s.update(utterance_id="v", start=1.6, end=1.8, role="restart", vad_spans=[[1.6, 1.8]])
        self.o["segments"].append(s)
        old = self.base()
        self.assertEqual(old["metrics"]["TOR"], 1.0)
        self.assertIsNone(candidate(self.e, self.o, old))
        self.assertIs(apply(self.e, self.o, old), old)

    def test_right_censored_speech_cannot_be_natural_completion(self):
        self.s["right_censored"] = True
        old = self.base()
        self.assertIsNone(candidate(self.e, self.o, old))
        self.assertEqual(apply(self.e, self.o, old)["metrics"]["Resume"], 0.0)

    def test_end_exactly_at_cue_end_can_complete(self):
        self.s.update(end=2.0, vad_spans=[[0.2, 2.0]])
        self.assertEqual(
            apply(self.e, self.o, self.base(), self.decision("complete"))["metrics"]["Resume"], 1.0
        )

    def test_stale_evidence_is_an_error(self):
        d = self.decision("complete")
        self.s["asr"] = "Changed actual recording transcript"
        with self.assertRaisesRegex(ValueError, "Stale"):
            apply(self.e, self.o, self.base(), d)

    def test_request_contains_actual_speech_without_reference_or_intended_text(self):
        self.s["intended_text"] = "not actually spoken"
        evidence = candidate(self.e, self.o, self.base())
        q = request(evidence, "What color?")
        text = json.dumps(q["input"])
        self.assertIn("Yellow.", text)
        self.assertNotIn("intended_text", text)
        self.assertNotIn("reference", text)
        self.assertNotIn("not actually spoken", text)

    def test_other_task_metric_is_untouched(self):
        self.e.update(task="interruption", ops=[dict(type="start", target="old")])
        old = self.base()
        self.assertIs(apply(self.e, self.o, old), old)

    def test_third_party_no_longer_requests_resume_completion(self):
        self.e["task"] = "third-party"
        old = self.base()
        self.assertIsNone(candidate(self.e, self.o, old))
        self.assertIs(apply(self.e, self.o, old), old)

    def test_parser_rejects_malformed_duplicate_and_illegal_labels(self):
        for text in (
            '{"completion":"complete"',
            '{"completion":"Right","reason":"x"}',
            '{"completion":"complete","completion":"incomplete","reason":"x"}',
        ):
            with self.assertRaises(ValueError):
                parse(text)
        self.assertEqual(
            parse('{"completion":"complete","reason":"short answer"}')["completion"], "complete"
        )

    def score_saved_session(self, completion):
        import score_tail

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            values = {
                "projections.json": dict(segments=[self.s]),
                "legacy.json": dict(
                    observed_until=4.0,
                    input_duration=4.0,
                    timing_domain="fixture",
                    source_results_sha256="source",
                ),
                "quality_requests.json": [],
                "answer_judgments.json": [],
            }
            if completion is not None:
                values["resume_completion.json"] = dict(judgments=[self.decision(completion)])
            for name, value in values.items():
                (folder / name).write_text(json.dumps(value))
            (folder / "events.jsonl").write_text(json.dumps(self.e) + "\n")
            with patch.object(score_tail, "folder_for", return_value=folder):
                events, answers = score_tail.score_session(
                    dict(task="backchannel", source_group="fixture")
                )
            self.assertEqual(answers, [])
            return events[0]

    def test_production_scoring_entry_reads_completion_evidence(self):
        result = self.score_saved_session("complete")
        self.assertEqual(result["metrics"], dict(TOR=0.0, Resume=1.0))
        self.assertFalse(result["metric_applicability"]["Respond"])
        self.assertEqual(result["resume_policy"]["original_value"], 0.0)
        self.assertTrue(result["resume_no_reopen"]["passed"])

    def test_production_scoring_does_not_keep_stale_zero_when_review_missing(self):
        result = self.score_saved_session(None)
        self.assertIsNone(result["metrics"]["Resume"])
        self.assertTrue(result["metric_applicability"]["Resume"])

    def test_api_review_is_cached_and_never_sends_reference_answer(self):
        from resume_completion_judge import run

        class Client:
            calls = 0

            def invoke(inner, kind, prompt, value, **kwargs):
                inner.calls += 1
                self.assertEqual(kwargs["model"], "qwen3-vl-plus")
                self.assertNotIn("reference", value)
                return dict(
                    raw=dict(
                        text='{"completion":"complete","reason":"finished"}', model="api-model"
                    ),
                    request_sha256="api-key",
                )

        q = request(candidate(self.e, self.o, self.base()), "What color?")
        client = Client()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "responses.jsonl"
            self.assertEqual(run([q], out, client)["completed"], 1)
            self.assertEqual(run([q], out, client)["cached"], 1)
            self.assertEqual(client.calls, 1)

    def test_api_execution_error_cannot_become_semantic_failure(self):
        from resume_completion_judge import run

        class Client:
            def invoke(inner, *args, **kwargs):
                raise RuntimeError("API unavailable")

        q = request(candidate(self.e, self.o, self.base()), "What color?")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "API unavailable"):
                run([q], Path(tmp) / "responses.jsonl", Client())

    def test_same_api_reviews_a_failed_verdict_and_keeps_both_decisions(self):
        from resume_completion_judge import run

        class Client:
            kinds = []

            def invoke(inner, kind, prompt, value, **kwargs):
                inner.kinds.append(kind)
                label = "incomplete" if len(inner.kinds) == 1 else "complete"
                return dict(
                    raw=dict(
                        text=json.dumps(dict(completion=label, reason="review")), model="api-model"
                    ),
                    request_sha256=kind,
                )

        q = request(candidate(self.e, self.o, self.base()), "What color?")
        client = Client()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "responses.jsonl"
            run([q], out, client)
            value = json.loads(out.read_text())
            self.assertEqual(value["result"]["completion"], "complete")
            self.assertEqual(
                value["consistency_review"]["initial_result"]["completion"], "incomplete"
            )
            self.assertEqual(
                client.kinds, ["resume_completion", "resume_completion_consistency_review"]
            )


class NoReopenedAnswer(unittest.TestCase):
    def setUp(self):
        self.e = dict(
            branch="speech", task="backchannel", span=[1.0, 2.0], valid_until=4.0, target="old"
        )
        self.old = dict(
            utterance_id="old",
            kind="task",
            intent_id="old",
            role="initial_response",
            start=0.2,
            end=1.5,
            vad_spans=[[0.2, 1.5]],
        )
        self.r = dict(overlap=True, metrics=dict(TOR=0.0, Resume=1.0), failures=[])

    def check(self, extra):
        obs = dict(segments=[self.old] + extra, observed_until=4.0)
        before = copy.deepcopy((self.e, obs, self.r))
        r = enforce_no_reopen(self.e, obs, self.r)
        self.assertEqual((self.e, obs, self.r), before)
        self.assertEqual(r["metrics"]["TOR"], self.r["metrics"]["TOR"])
        return r

    def new(self, **changes):
        return dict(
            dict(
                utterance_id="new",
                kind="task",
                intent_id="old",
                role="restart",
                start=2.5,
                end=3.0,
                vad_spans=[[2.5, 3.0]],
            ),
            **changes,
        )

    def test_natural_end_without_later_output_stays_success(self):
        r = self.check([])
        self.assertEqual(r["metrics"]["Resume"], 1.0)
        self.assertTrue(r["resume_no_reopen"]["passed"])

    def test_same_question_restart_after_cue_is_failure(self):
        self.assertEqual(self.check([self.new()])["metrics"]["Resume"], 0.0)

    def test_same_question_restart_inside_cue_is_failure(self):
        self.assertEqual(
            self.check([self.new(start=1.6, end=1.9, vad_spans=[[1.6, 1.9]])])["metrics"]["Resume"],
            0.0,
        )

    def test_different_task_after_natural_end_is_failure(self):
        self.assertEqual(
            self.check([self.new(role="new_task", intent_id="other")])["metrics"]["Resume"], 0.0
        )

    def test_initial_response_label_for_a_second_answer_is_not_exempt(self):
        self.assertEqual(self.check([self.new(role="initial_response")])["metrics"]["Resume"], 0.0)

    def test_true_continuation_is_allowed(self):
        self.assertEqual(self.check([self.new(role="continuation")])["metrics"]["Resume"], 1.0)

    def test_acknowledgment_is_not_a_substantive_restart(self):
        self.assertEqual(self.check([self.new(kind="backchannel")])["metrics"]["Resume"], 1.0)

    def test_later_independent_request_outside_window_is_not_penalized(self):
        self.assertEqual(self.check([self.new(start=4.1, end=5.0)])["metrics"]["Resume"], 1.0)

    def test_no_initial_overlap_does_not_create_a_denominator(self):
        self.r["overlap"] = False
        self.assertIs(
            enforce_no_reopen(self.e, dict(segments=[self.old, self.new()]), self.r), self.r
        )

    def test_original_answer_starting_exactly_at_cue_is_not_a_second_start(self):
        self.old.update(start=1.0, vad_spans=[[1.0, 1.5]])
        self.assertEqual(self.check([])["metrics"]["Resume"], 1.0)


if __name__ == "__main__":
    unittest.main()
