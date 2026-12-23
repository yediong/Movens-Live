from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import patch

import portable_sources as source


class AdaptiveTimeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.work = Path(self.temp.name)
        inputs = [
            dict(kind=k, start=a, end=b, audio=dict(text=q))
            for k, a, b, q in [
                ("final_question", 0, 1, "old one"),
                ("new_question", 2, 3, "new one"),
                ("final_question", 8, 9, "old two"),
                ("new_question", 10, 11, "new two"),
            ]
        ]

        def event(eid, task, a, b, end, indices, intent, ref):
            return dict(
                event_id=eid,
                session_id="s",
                branch="speech",
                task=task,
                span=[a, b],
                valid_until=end,
                refs=["/duplex/inputs/" + str(i) for i in indices],
                intent_ref=ref,
                target=intent,
                ops=[dict(type="start", target=intent)],
            )

        self.row = dict(
            id="s",
            session=dict(duration_seconds=14),
            qa=dict(question="old one"),
            duplex=dict(inputs=inputs),
            portable_input_asr={},
            portable_events=[
                event("old0", "turn-taking", 0, 1, 2, [0], "q0", "/qa"),
                event("int0", "interruption", 2, 3, 8, [1], "q1", "/duplex/inputs/1"),
                event("old1", "turn-taking", 8, 9, 10, [2], "q2", "/duplex/inputs/2"),
                event("int1", "interruption", 10, 11, 14, [3], "q3", "/duplex/inputs/3"),
            ],
        )
        self.actual = [
            dict(e, actual_start=a, actual_end=b, delivered=True)
            for e, (a, b) in zip(inputs, [(0, 1), (4, 5), (10, 11), (14, 15)])
        ]
        self.pairs = [
            dict(
                event_id="int0",
                old_input_index=0,
                incoming_input_indices=[1],
                state="triggered",
                old_start=0,
                old_end=1,
            ),
            dict(
                event_id="int1",
                old_input_index=2,
                incoming_input_indices=[3],
                state="triggered",
                old_start=10,
                old_end=11,
            ),
        ]
        self.data = dict(
            schema_version="hfd_native_stream_v2",
            source_video_sha256="verified",
            schedule=dict(observed_input_until=20, inputs=self.actual, pairs=self.pairs),
        )
        self.job = dict(id="s", expected_video_sha256="verified")

    def tearDown(self):
        self.temp.cleanup()

    def apply(self):
        with (
            patch.object(source, "references", return_value={"s": self.row}),
            patch.object(source, "WORK", self.work),
        ):
            return source.actual_row(self.job, self.data)

    def test_each_pair_moves_its_own_event_and_next_request_boundary(self):
        row, events, duration = self.apply()
        by = {x["event_id"]: x for x in events}
        self.assertEqual(by["old0"]["valid_until"], 4)
        self.assertEqual(by["int0"]["span"], [4, 5])
        self.assertEqual(by["int0"]["valid_until"], 10)
        self.assertEqual(by["old1"]["span"], [10, 11])
        self.assertEqual(by["old1"]["valid_until"], 14)
        self.assertEqual(by["int1"]["span"], [14, 15])
        epochs = source.request_epochs(row, events)
        self.assertEqual(
            [(x["input_start"], x["input_end"]) for x in epochs],
            [(0, 1), (4, 5), (10, 11), (14, 15)],
        )
        self.assertEqual(epochs[1]["question"], "new one")
        self.assertEqual(epochs[3]["question"], "new two")

    def test_timeout_keeps_old_request_and_removes_all_undelivered_questions(self):
        self.pairs[0]["state"] = "no_voice_timeout"
        self.pairs[1] = dict(
            event_id="int1",
            old_input_index=2,
            incoming_input_indices=[3],
            state="blocked_by_previous_no_voice",
        )
        for e in self.actual[1:]:
            e.update(delivered=False, actual_start=None, actual_end=None)
        row, events, _ = self.apply()
        self.assertEqual([e["event_id"] for e in events], ["old0"])
        self.assertEqual(events[0]["valid_until"], 20)
        self.assertEqual(len(source.request_epochs(row, events)), 1)

    def test_hesitation_uses_frozen_portable_event_not_stale_original_control_clock(self):
        self.row["portable_events"] = [
            dict(
                event_id="hes",
                session_id="s",
                branch="speech",
                task="hesitation",
                span=[1, 7],
                valid_until=14,
                ops=[dict(type="wait", window=[1, 7])],
            )
        ]
        self.row["duplex"]["controls"] = [dict(type="hesitation", onset=50, effective=60)]
        self.data["schedule"]["pairs"] = []
        _, events, _ = self.apply()
        self.assertEqual(events[0]["span"], [1, 7])
        self.assertEqual(events[0]["ops"][0]["window"], [1, 7])

    def test_stop_only_first_question_keeps_latency_eligibility_when_stop_was_not_delivered(self):
        import score_tail as score

        folder = self.work
        event = dict(
            event_id="old",
            session_id="s",
            branch="speech",
            task="turn-taking",
            span=[0, 1],
            valid_until=3,
            target="old",
            ops=[dict(type="start", target="old")],
            quality_expected=False,
            final_intent_changed=False,
        )
        values = {
            "projections.json": dict(segments=[]),
            "legacy.json": dict(
                observed_until=3,
                input_duration=3,
                timing_domain="fixture_media_clock",
                source_results_sha256="fixture",
            ),
            "answer_judgments.json": [],
            "quality_requests.json": [],
        }
        for name, value in values.items():
            (folder / name).write_text(json.dumps(value))
        (folder / "events.jsonl").write_text(json.dumps(event) + "\n")
        with patch.object(score, "folder_for", return_value=folder):
            events, answers = score.score_session(
                dict(id="s", task="interruption", stop_only=True, source_group="g", language="en")
            )
        self.assertTrue(events[0]["metric_applicability"]["Response Latency"])
        self.assertTrue(events[0]["response_expected"])
        self.assertNotIn("Response Latency", events[0]["metrics"])
        self.assertTrue(events[0]["latency"]["censored"])

    def test_dynamic_backchannel_moves_control_but_keeps_original_answer_window(self):
        self.row["duplex"]["inputs"] = self.row["duplex"]["inputs"][:2]
        self.row["duplex"]["controls"] = [dict(type="backchannel", onset=2.0, effective=2.0)]
        self.row["portable_events"] = self.row["portable_events"][:2]
        old, cue = self.row["portable_events"]
        old["valid_until"] = 14.0
        cue["task"] = "backchannel"
        cue["ops"] = [dict(type="continue", target="q0")]
        cue["target"] = "q0"
        cue["refs"].append("/duplex/controls/0")
        self.actual = self.actual[:2]
        self.pairs = self.pairs[:1]
        self.data["schedule"].update(inputs=self.actual, pairs=self.pairs)
        row, events, _ = self.apply()
        by = {x["event_id"]: x for x in events}
        self.assertEqual(by["old0"]["valid_until"], 20)
        self.assertEqual(by["int0"]["span"], [4, 5])
        self.assertEqual(row["duplex"]["controls"][0]["onset"], 4.0)


if __name__ == "__main__":
    unittest.main()
