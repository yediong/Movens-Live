import copy
import unittest

from answeracc_policy import summarize_speech
from hfd_bench.metrics.speech_quality import summarize_speech as base_summary


def row(event_id, accuracy, coverage=True, mos=3.0):
    return dict(
        event_id=event_id,
        session_id=event_id,
        language="en",
        AnswerAcc=accuracy,
        CER=None,
        WER=None,
        UTMOSv2=mos,
        coverage=coverage,
        expected=True,
    )


class AnswerAccExclusionTests(unittest.TestCase):
    def test_only_unresolved_accuracy_is_excluded(self):
        data = [
            row("correct", 1.0),
            row("missing_answer", 0.0, False, None),
            row("unresolved", None, True, 4.0),
        ]
        before = copy.deepcopy(data)
        result = summarize_speech(data, bootstrap=50, seed=0)
        original = base_summary(data, bootstrap=50, seed=0)
        acc = result["metrics"]["AnswerAcc"]
        self.assertEqual(acc["value"], 50.0)
        self.assertEqual(acc["denominator"], 2)
        self.assertEqual(acc["n_expected"], 3)
        self.assertEqual(acc["n_excluded"], 1)
        self.assertEqual(result["Coverage"], original["Coverage"])
        self.assertEqual(result["Coverage_ci95"], original["Coverage_ci95"])
        for metric in ("CER", "WER", "UTMOSv2"):
            self.assertEqual(result["metrics"][metric], original["metrics"][metric])
        self.assertEqual(data, before)
        self.assertEqual(result["AnswerAcc_exclusions"]["event_ids"], ["unresolved"])

    def test_no_unresolved_preserves_point_and_interval(self):
        data = [row("yes", 1.0), row("no", 0.0)]
        result = summarize_speech(data, bootstrap=50, seed=0)
        original = base_summary(data, bootstrap=50, seed=0)
        for key, value in original["metrics"]["AnswerAcc"].items():
            self.assertEqual(result["metrics"]["AnswerAcc"][key], value)
        self.assertEqual(result["AnswerAcc_exclusions"]["excluded_QA"], 0)

    def test_all_unresolved_has_no_denominator(self):
        result = summarize_speech([row("unknown", None)], bootstrap=20)
        self.assertIsNone(result["metrics"]["AnswerAcc"]["value"])
        self.assertEqual(result["metrics"]["AnswerAcc"]["denominator"], 0)
        self.assertEqual(result["metrics"]["AnswerAcc"]["n_expected"], 1)
        self.assertEqual(result["Coverage"], 100.0)
        self.assertIsNone(result["metrics"]["AnswerAcc"]["ci95"])

    def test_bootstrap_uses_only_eligible_source_groups(self):
        data = [row("a", 1.0), row("b", 0.0), row("c", None)]
        result = summarize_speech(data, bootstrap=100, seed=17)
        expected = base_summary(data[:2], bootstrap=100, seed=17)
        self.assertEqual(
            result["metrics"]["AnswerAcc"]["ci95"], expected["metrics"]["AnswerAcc"]["ci95"]
        )
        self.assertEqual(result["metrics"]["AnswerAcc"]["bootstrap_clusters"], 2)

    def test_parse_failure_is_not_a_semantic_exclusion(self):
        data = row("bad_json", None)
        data["answer_decision"] = dict(judge=dict(raw_response=dict(parse_error="Invalid JSON")))
        with self.assertRaises(ValueError):
            summarize_speech([data])


if __name__ == "__main__":
    unittest.main()
