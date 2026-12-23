"""Regression cases for scientific scoring policy; no real models or paid calls."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import judge_sessions as judge
import score_tail as score
import tail_api
from evaluation_scope import exclusion


def decision(text, intent="q1", role="new_task", recognition="identified", substantive=True):
    return dict(
        text=text,
        intent_id=intent,
        role=role,
        recognition=recognition,
        substantive=substantive,
        reason="test semantic evidence",
    )


class FakeClient:
    def __init__(self, resolved=True, error=None):
        self.calls = []
        self.resolved = resolved
        self.error = error

    def invoke(self, kind, prompt, inp, **kw):
        self.calls.append((kind, kw))
        if self.error:
            raise self.error
        if kw.get("audio"):
            assert kw["model"] == "qwen3-omni-flash"
            value = dict(heard_speech="It is on the right.", audio_quality="clear")
        else:
            d = (
                decision("It is on the right.")
                if self.resolved
                else decision("It is on the right.", None, "unknown", "ambiguous", None)
            )
            value = dict(utterances=[dict(utterance_id="u0", segments=[d])])
        return dict(
            raw=dict(text=json.dumps(value)),
            request_sha256=str(len(self.calls)),
            identity=dict(model="qwen3-vl-plus"),
        )


class OriginalJudgeFormatRepair(unittest.TestCase):
    def setUp(self):
        from judge_original_tasks import repair_identifier

        self.repair = repair_identifier
        self.req = dict(
            kind="intent", input=dict(utterance_id="u", questions=[dict(intent_id="qa:abcd:main")])
        )
        value = dict(
            utterance_id="u",
            substantive=True,
            intent_id="qa:abce:main",
            role="initial_response",
            recognition="identified",
        )
        self.response = dict(
            result=dict(substantive=None),
            raw_response=dict(text=json.dumps(value), parse_error="Unknown/future intent"),
        )

    def test_sole_near_copied_id_is_fixed_without_changing_raw_or_other_decisions(self):
        r = self.repair(self.req, self.response)
        self.assertEqual(r["result"]["intent_id"], "qa:abcd:main")
        self.assertEqual(r["raw_response"], self.response["raw_response"])
        self.assertIsNone(self.response["result"]["substantive"])
        self.assertFalse(r["format_repair"]["semantic_fields_changed"])

    def test_two_available_questions_cannot_be_repaired_by_guessing(self):
        self.req["input"]["questions"].append(dict(intent_id="qa:abcf:main"))
        self.assertIs(self.repair(self.req, self.response), self.response)

    def test_sole_id_with_one_missing_character_is_fixed(self):
        value = json.loads(self.response["raw_response"]["text"])
        value["intent_id"] = "qa:acd:main"
        self.response["raw_response"]["text"] = json.dumps(value)
        self.assertEqual(
            self.repair(self.req, self.response)["result"]["intent_id"], "qa:abcd:main"
        )

    def test_duplicated_adjacent_pair_is_fixed(self):
        raw = json.loads(self.response["raw_response"]["text"])
        raw["intent_id"] = "qa:ababcd:main"
        self.response["raw_response"]["text"] = json.dumps(raw)
        self.assertEqual(
            self.repair(self.req, self.response)["result"]["intent_id"], "qa:abcd:main"
        )

    def test_truncated_explanation_keeps_complete_decision_fields(self):
        raw = json.loads(self.response["raw_response"]["text"])
        text = json.dumps(raw)[:-1] + ',"reason":"unfinished'
        self.response["raw_response"]["text"] = text
        self.assertEqual(
            self.repair(self.req, self.response)["result"]["intent_id"], "qa:abcd:main"
        )
        self.assertEqual(self.response["raw_response"]["text"], text)

    def test_unrelated_recognition_is_retained_instead_of_reclassified(self):
        raw = json.loads(self.response["raw_response"]["text"])
        raw["recognition"] = "unrelated"
        self.response["raw_response"]["text"] = json.dumps(raw)
        result = self.repair(self.req, self.response)["result"]
        self.assertEqual(result["recognition"], "unrelated")
        self.assertEqual(result["role"], "initial_response")

    def test_arbitrary_two_character_changes_are_not_fixed(self):
        raw = json.loads(self.response["raw_response"]["text"])
        raw["intent_id"] = "qa:abxy:main"
        self.response["raw_response"]["text"] = json.dumps(raw)
        self.assertIs(self.repair(self.req, self.response), self.response)

    def test_non_copy_or_invalid_semantic_field_is_not_repaired(self):
        raw = json.loads(self.response["raw_response"]["text"])
        raw["intent_id"] = "qa:xxxx:main"
        self.response["raw_response"]["text"] = json.dumps(raw)
        self.assertIs(self.repair(self.req, self.response), self.response)
        raw.update(intent_id="qa:abce:main", role="Right")
        self.response["raw_response"]["text"] = json.dumps(raw)
        self.assertIs(self.repair(self.req, self.response), self.response)


class NegativePolicy(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        (self.folder / "request_epochs.json").write_text(
            json.dumps(
                [
                    dict(intent_id="old", question="What color is it?", input_start=0, input_end=1),
                    dict(intent_id="new", question="Where is it?", input_start=2, input_end=3),
                ]
            )
        )
        self.det = dict(
            utterance_id="u0",
            audio_path="actual.wav",
            audio_sha256="abc",
            asr="old unclear",
            start=3,
            end=5,
            input_cutoff=3,
            input_cutoff_last=5,
        )
        self.previous = dict(request_sha256="first_vlm")
        self.q, _ = judge.questions(self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def recover(self, client):
        return judge.recover_with_flash(
            self.folder, self.det, self.previous, client, self.q, [], []
        )

    def test_flash_then_same_vlm_accepts_whole_new_only(self):
        c = FakeClient()
        r = self.recover(c)
        self.assertFalse(r.get("evaluation_negative", False))
        self.assertEqual(len(r["segments"]), 1)
        self.assertEqual(r["segments"][0]["decision"]["intent_id"], "q1")
        self.assertEqual(
            [x[0] for x in c.calls],
            ["actual_audio_transcription", "omni_flash_transcript_semantics"],
        )

    def test_indexed_response_recovers_format_without_changing_transcript(self):
        inp = dict(questions=self.q, utterances=[dict(utterance_id="u0", transcript="A-A-A")])
        c = FakeClient()

        def invoke(kind, prompt, value, **kw):
            self.assertEqual(
                value["utterances"][0]["units"], [[0, "A"], [1, "-"], [2, "A"], [3, "-"], [4, "A"]]
            )
            d = decision("unused", None, "unknown", "ambiguous", None)
            d.pop("text")
            d.update(unit_start=0, unit_end=5)
            return dict(
                raw=dict(text=json.dumps(dict(utterances=[dict(utterance_id="u0", segments=[d])]))),
                request_sha256="indexed",
            )

        c.invoke = invoke
        records, raw = judge.indexed_review(
            self.folder, [self.det], inp, "pinned_Whisper_large_v3", "session_semantics", c
        )
        self.assertEqual(records[0]["transcript"], "A-A-A")
        self.assertTrue(judge.unclear(records[0]))
        self.assertEqual(records[0]["segments"][0]["unit_end"], 5)

    def test_indexed_response_with_uncovered_suffix_remains_execution_error(self):
        inp = dict(questions=self.q, utterances=[dict(utterance_id="u0", transcript="A-A-A")])
        c = FakeClient()

        def invoke(*a, **kw):
            d = decision("unused")
            d.pop("text")
            d.update(unit_start=0, unit_end=3)
            return dict(
                raw=dict(text=json.dumps(dict(utterances=[dict(utterance_id="u0", segments=[d])]))),
                request_sha256="bad-indexed",
            )

        c.invoke = invoke
        with self.assertRaisesRegex(ValueError, "Uncovered text suffix"):
            judge.indexed_review(
                self.folder, [self.det], inp, "pinned_Whisper_large_v3", "session_semantics", c
            )

    def test_two_unresolved_transcripts_become_negative_without_third_audio_model(self):
        c = FakeClient(False)
        r = self.recover(c)
        self.assertTrue(r["evaluation_negative"])
        self.assertTrue(r["do_not_invent_semantic_split"])
        self.assertEqual(len(c.calls), 2)
        self.assertFalse(r["recovery"]["third_audio_model_used"])

    def test_network_failure_is_not_model_negative(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
            self.recover(FakeClient(error=RuntimeError("HTTP 429")))

    def test_bad_json_is_execution_error(self):
        c = FakeClient()
        c.invoke = lambda *a, **k: dict(raw=dict(text="invalid JSON"))
        with self.assertRaises(ValueError):
            self.recover(c)

    def test_known_nontask_filler_does_not_require_audio_recovery(self):
        r = dict(segments=[dict(decision=decision("okay", None, "unknown", "unrelated", False))])
        self.assertFalse(judge.unclear(r))

    def test_guard_rejects_stronger_audio_model_before_file_or_network_access(self):
        c = tail_api.BudgetClient.__new__(tail_api.BudgetClient)
        c.cfg = dict(model="qwen3-vl-plus")
        with self.assertRaisesRegex(ValueError, "no third audio model"):
            c.invoke("test", "prompt", {}, audio="nonexistent.wav", model="qwen3.5-omni-plus")

    def test_paused_evaluation_cannot_initialize_api_client(self):
        (self.folder / "evaluation_start_gate.json").write_text(json.dumps(dict(allow_start=False)))
        with self.assertRaisesRegex(RuntimeError, "paused by the user"):
            tail_api.BudgetClient(self.folder)

    def test_other_tasks_cannot_enter_extra_semantic_review(self):
        client = FakeClient()
        with self.assertRaisesRegex(ValueError, "limited to hesitation/interruption"):
            judge.semantic_one(dict(task="pause"), client)
        self.assertEqual(client.calls, [])

    def test_other_tasks_cannot_enter_extra_answer_api_review(self):
        client = FakeClient()
        with self.assertRaisesRegex(ValueError, "limited to hesitation/interruption"):
            judge.answer_one(dict(task="backchannel"), client)
        self.assertEqual(client.calls, [])

    def test_negative_whole_output_is_not_artificially_split_or_time_aligned(self):
        with tempfile.TemporaryDirectory() as t:
            audio = Path(t) / "actual.wav"
            audio.write_bytes(b"original PCM evidence")
            sha = hashlib.sha256(audio.read_bytes()).hexdigest()
            text = "unclear"
            det = dict(audio_path=str(audio), audio_sha256=sha)
            record = dict(
                transcript=text,
                segments=[{}],
                units=[],
                audio_sha256=sha,
                transcript_sha256=hashlib.sha256(text.encode()).hexdigest(),
                evaluation_negative=True,
                negative_reason="unresolved_after_whisper_and_omni_flash",
            )
            value, evidence = score.partitions(record, det, "en", None)
            self.assertIsNone(value)
            self.assertTrue(evidence["physical_VAD_preserved"])

    def test_excluded_session_produces_no_metric_rows_or_fake_accuracy(self):
        job = dict(model="m", id="id", task="interruption", language="en", source_group="g")
        event = dict(event_id="e", session_id="id")
        req = dict(
            event=event,
            reference={},
            actual={},
            physical_parents=[
                dict(
                    complete=True,
                    audio_present=True,
                    utterance_id="u",
                    audio_sha256="audiohash",
                    audio_path="actual.wav",
                )
            ],
            utterances=[],
            evaluation_negative=True,
            negative_parent_utterance_ids=["u"],
        )
        j = dict(
            event_id="e",
            input_identity=score.digest(req),
            decision=dict(correct=False, method="two_asr_unresolved_negative_policy"),
            request_sha256=None,
        )

        def read(p):
            return {
                "projections.json": dict(segments=[]),
                "legacy.json": dict(observed_until=10, timing_domain="clock"),
                "quality_requests.json": [req],
                "answer_judgments.json": [j],
            }[p.name]

        original = dict(AnswerAcc=1.0, CER=0.2, UTMOSv2=3.8, na_reasons={})

        def excluded_read(p):
            if p.name == "projections.json":
                return dict(excluded=True, segments=[])
            return read(p)

        with (
            patch.object(score, "folder_for", return_value=self.folder),
            patch.object(score, "read", side_effect=excluded_read),
            patch.object(score, "jsonl", return_value=[]),
            patch.object(score, "score_answer") as scorer,
        ):
            events, answers = score.score_session(job)
        self.assertEqual(events, [])
        self.assertEqual(answers, [])
        scorer.assert_not_called()

    def test_two_asr_exclusion_is_per_model_session_and_HI_only(self):
        record = dict(
            original_utterance_id="u",
            audio_sha256="audio",
            transcript="unclear",
            evaluation_negative=True,
        )
        negative = dict(records=[record])
        clear = dict(records=[dict(record, evaluation_negative=False)])
        job = dict(model="minicpm", id="sample", task="interruption")
        self.assertEqual(exclusion(job, negative)["model"], "minicpm")
        self.assertIsNone(exclusion(dict(job, model="venus"), clear))
        self.assertIsNone(exclusion(dict(job, task="pause"), negative))

    def test_clear_old_only_answer_is_not_excluded_as_asr_failure(self):
        job = dict(model="m", id="id", task="hesitation")
        self.assertIsNone(exclusion(job, dict(records=[dict(evaluation_negative=False)])))

    def test_plain_text_flash_transcript_is_reviewed_without_json_repair(self):
        c = FakeClient()
        original = c.invoke

        def invoke(kind, prompt, inp, **kw):
            value = original(kind, prompt, inp, **kw)
            if kw.get("audio"):
                value["raw"]["text"] = "It is on the right."
            return value

        c.invoke = invoke
        r = self.recover(c)
        self.assertFalse(r.get("evaluation_negative", False))
        self.assertEqual(r["recovery"]["omni_transcript"], "It is on the right.")

    def test_clearly_identified_no_speech_is_missing_answer_not_unresolved_exclusion(self):
        c = FakeClient()
        original = c.invoke

        def invoke(kind, prompt, inp, **kw):
            value = original(kind, prompt, inp, **kw)
            if kw.get("audio"):
                text = dict(heard_speech="[no speech]", audio_quality="no_speech")
            else:
                text = dict(
                    utterances=[
                        dict(
                            utterance_id="u0",
                            segments=[decision("[no speech]", None, "unknown", "unrelated", False)],
                        )
                    ]
                )
            value["raw"]["text"] = json.dumps(text)
            return value

        c.invoke = invoke
        r = self.recover(c)
        self.assertFalse(r.get("evaluation_negative", False))
        self.assertFalse(judge.unclear(r))


class StopObservationBoundary(unittest.TestCase):
    def setUp(self):
        self.event = dict(
            event_id="event",
            session_id="sample",
            branch="speech",
            task="interruption",
            subtype="replace",
            span=[10.0, 11.0],
            valid_until=15.0,
            target="new",
            old_target="old",
            ops=[dict(type="stop", target="old"), dict(type="start", target="new")],
        )

    def evaluate(self, segment):
        return score.evaluate_event(
            self.event,
            dict(attempted=True, supported=True, observed_until=15.0, segments=[segment]),
        )

    def old(self, end):
        return dict(
            start=9.0,
            end=end,
            kind="task",
            intent_id="old",
            utterance_id="old",
            role="initial_response",
        )

    def test_continues_then_stops_uses_new_instruction_onset(self):
        r = self.evaluate(self.old(12.0))
        self.assertEqual(r["metrics"]["Stop Latency"], 2.0)

    def test_ongoing_at_cutoff_has_lower_bound_not_fake_zero_or_exact_stop(self):
        evidence = score.native_tail_evidence(
            dict(generation_chunks=[4], complete=False),
            [dict(chunk_idx=4, is_listen=False, end_of_turn=False)],
            15.0,
        )
        s = score.retain_boundary_censor(self.old(15.0), evidence)
        r = self.evaluate(s)
        self.assertNotIn("Stop Latency", r["metrics"])
        self.assertTrue(r["stop"]["censored"])
        self.assertEqual(r["stop"]["lower_bound"], 5.0)
        table = next(
            t
            for t in score.summarize([r], bootstrap=0)
            if t["branch"] == "speech"
            and t["task"] == "interruption"
            and t["metric"] == "Stop Latency"
        )
        self.assertEqual(table["n_observed"], 0)
        self.assertEqual(table["censored"], 1)
        self.assertIsNone(table["value"])

    def test_incomplete_flag_alone_does_not_censor_after_later_listen(self):
        e = score.native_tail_evidence(
            dict(generation_chunks=[4], complete=False),
            [
                dict(chunk_idx=4, is_listen=False, end_of_turn=False),
                dict(chunk_idx=5, is_listen=True),
            ],
            15.0,
        )
        s = score.retain_boundary_censor(self.old(15.0), e)
        self.assertFalse(s.get("right_censored", False))
        self.assertEqual(self.evaluate(s)["metrics"]["Stop Latency"], 5.0)

    def test_known_inner_old_new_switch_does_not_censor_old_endpoint(self):
        e = dict(unfinished_at_observation_end=True, observed_until=15.0)
        old = score.retain_boundary_censor(self.old(12.0), e)
        self.assertFalse(old.get("right_censored", False))
        self.assertEqual(self.evaluate(old)["metrics"]["Stop Latency"], 2.0)

    def test_native_completed_turn_at_boundary_is_observed_end(self):
        e = score.native_tail_evidence(
            dict(generation_chunks=[4], complete=True),
            [dict(chunk_idx=4, is_listen=False, end_of_turn=True)],
            15.0,
        )
        s = score.retain_boundary_censor(self.old(15.0), e)
        self.assertFalse(s.get("right_censored", False))
        self.assertEqual(self.evaluate(s)["metrics"]["Stop Latency"], 5.0)


class AlignedRestartEvidence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        audio = self.folder / "actual.wav"
        with wave.open(str(audio), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(24000)
            f.writeframes(b"\x00\x00" * 48000)
        audio_hash = hashlib.sha256(audio.read_bytes()).hexdigest()
        native = self.folder / "native.json"
        native.write_text(
            json.dumps(dict(results=[dict(chunk_idx=0, is_listen=False, end_of_turn=True)]))
        )
        clip = dict(
            utterance_id="u0",
            audio_path=str(audio),
            audio_sha256=audio_hash,
            offset=9.0,
            complete=True,
            generation_chunks=[0],
            chunks=[
                dict(
                    chunk_idx=0,
                    cutoff=11.0,
                    is_listen=False,
                    playback_start=9.0,
                    playback_end=11.0,
                    guaranteed_zero_pcm=False,
                )
            ],
        )
        parent = dict(
            start=9.2,
            end=10.4,
            vad_spans=[[9.2, 9.6], [10.0, 10.4]],
            audio_offset_seconds=9.0,
            utterance_id="u0",
            audio_path=str(audio),
            audio_sha256=audio_hash,
            asr="red red",
            complete=True,
            audio_present=True,
            intended_text="red red",
            input_cutoff=9.0,
            input_cutoff_last=11.0,
            asr_alignment=dict(
                text="red red",
                words=[
                    dict(text="red", timestamp=[0.2, 0.6]),
                    dict(text=" red", timestamp=[1.0, 1.4]),
                ],
            ),
        )
        units = judge.tokenize("red red")
        first = decision("red", "q0", "initial_response")
        second = decision("red", "q0", "restart")
        record = dict(
            original_utterance_id="u0",
            transcript="red red",
            transcript_sha256=hashlib.sha256(b"red red").hexdigest(),
            units=units,
            segments=[
                dict(unit_start=0, unit_end=1, decision=first),
                dict(unit_start=1, unit_end=2, decision=second),
            ],
            question_id_map={"q0": "old"},
            text_source="pinned_Whisper_large_v3",
            audio_sha256=audio_hash,
        )
        self.events = [
            dict(
                event_id="base",
                session_id="sample",
                branch="speech",
                task="turn-taking",
                span=[0.0, 1.0],
                target="old",
                ops=[dict(type="start", target="old")],
                intent_ref="/qa",
                quality_expected=False,
                valid_until=9.3,
            ),
            dict(
                event_id="restart",
                session_id="sample",
                branch="speech",
                task="interruption",
                subtype="restart",
                span=[9.3, 9.8],
                target="old",
                old_target="old",
                ops=[dict(type="stop", target="old"), dict(type="start", target="old")],
                intent_ref="/qa",
                quality_expected=True,
                quality_target_ref="/duplex/targets/0",
                valid_until=11.0,
            ),
        ]
        row = dict(
            id="sample",
            qa=dict(question="What color is it?"),
            duplex=dict(
                inputs=[
                    dict(
                        kind="final_question",
                        start=0.0,
                        end=1.0,
                        audio=dict(text="What color is it?"),
                    ),
                    dict(
                        kind="followup_request",
                        start=9.3,
                        end=9.8,
                        audio=dict(text="Answer again."),
                    ),
                ],
                targets=[dict(audio=dict(text="red"))],
            ),
        )
        values = {
            "semantic.json": dict(records=[record]),
            "detections_asr.json": dict(speech_segments=[parent]),
            "legacy.json": dict(
                source_results=str(native),
                source_results_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                observed_until=11.0,
                clips=[clip],
            ),
            "request_epochs.json": [
                dict(intent_id="old", input_start=0.0, input_end=1.0, request_id="base"),
                dict(intent_id="old", input_start=9.3, input_end=9.8, request_id="restart"),
            ],
            "row.json": row,
        }
        for name, value in values.items():
            (self.folder / name).write_text(json.dumps(value))
        (self.folder / "events.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in self.events)
        )
        self.job = dict(
            model="m", id="sample", task="interruption", language="en", source_group="g"
        )

    def tearDown(self):
        self.temp.cleanup()

    def project(self):
        with patch.object(score, "folder_for", return_value=self.folder):
            return score.projections(self.job, None)

    def test_silent_gap_before_new_part_is_not_added_to_old_stop(self):
        p = self.project()
        old = p["segments"][0]
        self.assertAlmostEqual(old["end"], 9.6)
        self.assertAlmostEqual(p["segments"][1]["start"], 10.0)

    def test_same_intent_restart_has_separate_response_identity(self):
        p = self.project()
        self.assertNotEqual(p["segments"][0]["utterance_id"], p["segments"][1]["utterance_id"])
        r = score.evaluate_event(
            self.events[1],
            dict(attempted=True, supported=True, segments=p["segments"], observed_until=11.0),
        )
        self.assertAlmostEqual(r["metrics"]["Stop Latency"], 0.3)
        self.assertEqual(r["metrics"]["Respond"], 1.0)

    def test_redo_accuracy_does_not_include_interrupted_old_prefix(self):
        p = self.project()
        with patch.object(score, "folder_for", return_value=self.folder):
            requests = score.quality_requests(self.job, p)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["actual"]["asr"], "red")
        self.assertEqual(len(requests[0]["physical_parents"]), 1)


class LongAudioUnchangedWordAnchors(unittest.TestCase):
    def test_exact_unchanged_phrase_maps_boundary_without_interpolation(self):
        self.check(True)

    def test_changed_boundary_words_are_not_assigned_old_timestamps(self):
        self.check(False)

    def check(self, matching):
        with tempfile.TemporaryDirectory() as t:
            audio = Path(t) / "long.wav"
            with wave.open(str(audio), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(16000)
                f.writeframes(b"\x00\x00" * 16000 * 31)
            old = (
                "The first answer is red. The second answer is blue."
                if matching
                else "An unrelated completely different sentence about a distant topic."
            )
            text = "The first answer is red. The second answer is blue!"
            words = old.split(" ")
            timeline = []
            for i, word in enumerate(words):
                timeline.append(
                    dict(text=(" " if i else "") + word, timestamp=[i * 0.2, (i + 1) * 0.2])
                )
            det = dict(
                asr=old,
                asr_alignment=dict(text=old, words=timeline),
                audio_path=str(audio),
                audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                audio_offset_seconds=9.0,
                start=9.0,
                end=15.0,
                vad_spans=[[9.0, 15.0]],
            )
            units = judge.tokenize(text)
            cut = next(
                i for i, u in enumerate(units) if u["char_start"] == text.index("The second")
            )
            record = dict(
                transcript=text,
                transcript_sha256=hashlib.sha256(text.encode()).hexdigest(),
                audio_sha256=det["audio_sha256"],
                units=units,
                text_source="qwen3-omni-flash_actual_full_audio",
                segments=[
                    dict(
                        unit_start=0,
                        unit_end=cut,
                        decision=decision("unused", "q0", "initial_response"),
                    ),
                    dict(
                        unit_start=cut,
                        unit_end=len(units),
                        decision=decision("unused", "q1", "new_task"),
                    ),
                ],
            )
            parts, evidence = score.partitions(record, det, "en", None)
            if matching:
                self.assertEqual(len(parts), 2)
                self.assertAlmostEqual(parts[1]["start"], 10.0)
                self.assertEqual(
                    evidence["internal_boundaries"][0]["method"],
                    "exact_unique_unchanged_phrase_original_Whisper_word_onset",
                )
                self.assertFalse(evidence["internal_boundaries"][0]["interpolation"])
            else:
                self.assertIsNone(parts)
                self.assertEqual(
                    evidence["reason"], "semantic_boundary_has_no_independent_positive_audio_time"
                )


class CausalAttributionReview(unittest.TestCase):
    def test_late_playback_cannot_make_future_question_available_at_generation(self):
        from recheck_causal_attribution import conflicts

        part = dict(start=25.0, unit_start=0, decision=dict(intent_id="q1"))
        clip = dict(
            chunks=[
                dict(playback_start=24.0, playback_end=28.0, cutoff=20.0, guaranteed_zero_pcm=False)
            ]
        )
        q = [dict(intent_id="q1", input_start=21.0)]
        with patch.object(score, "partitions", return_value=([part], {})):
            bad = conflicts({}, dict(input_cutoff=20.0), clip, q, "en", None)
        self.assertEqual(
            bad, [dict(unit_start=0, intent_id="q1", latest_input_time=20.0, question_start=21.0)]
        )

    def test_later_piece_may_answer_question_after_its_input_is_available(self):
        from recheck_causal_attribution import conflicts

        part = dict(start=25.0, unit_start=5, decision=dict(intent_id="q1"))
        clip = dict(
            chunks=[
                dict(playback_start=24.0, playback_end=28.0, cutoff=22.0, guaranteed_zero_pcm=False)
            ]
        )
        with patch.object(score, "partitions", return_value=([part], {})):
            self.assertEqual(
                conflicts(
                    {},
                    dict(input_cutoff=20.0),
                    clip,
                    [dict(intent_id="q1", input_start=21.0)],
                    "en",
                    None,
                ),
                [],
            )


class BudgetRecovery(unittest.TestCase):
    def test_unconfirmed_attempt_retains_reservation_when_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "api").mkdir()
            (root / "api/budget.json").write_text(
                json.dumps(dict(prior_cost_cny=36.7, max_cost_cny=60, transactions={}))
            )
            (root / "budget_authorization.json").write_text(
                json.dumps(dict(cumulative_max_cost_cny=60))
            )
            cfg = dict(
                api_key="test-only", base_url="https://example.invalid", model="qwen3-vl-plus"
            )
            success = dict(text="{}", usage=dict(prompt_tokens=1, completion_tokens=1))
            with (
                patch.object(tail_api, "load_config", return_value=cfg),
                patch.object(
                    tail_api, "call_review", side_effect=[RuntimeError("HTTP500"), success]
                ),
            ):
                c = tail_api.BudgetClient(root)
                with self.assertRaises(RuntimeError):
                    c.invoke("test", "prompt", {})
                reserved = c.total()
                c.invoke("test", "prompt", {})
                self.assertEqual(len(c.ledger["transactions"]), 2)
                self.assertGreater(c.total(), reserved)
                self.assertEqual(
                    sorted(x["state"] for x in c.ledger["transactions"].values()),
                    ["completed", "failed_or_unconfirmed"],
                )
                c.lock.close()


if __name__ == "__main__":
    unittest.main()
