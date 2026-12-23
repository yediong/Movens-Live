"""Causal media-clock scheduler: only already emitted PCM can release a question.

This is streaming inference with adaptive input, not wall-clock latency testing.
The paper runner consumes 20 ms input blocks. Question placement within the next
unconsumed block uses the sample clock of the emitted audio playback queue.
"""

from __future__ import annotations
import copy
import math
import numpy as np

INPUT_SR = 16000
OUTPUT_SR = 24000


class Controller:
    def __init__(
        self, row, waveforms, *, wait_seconds=30.0, detection_seconds=0.06, input_block_seconds=1.0
    ):
        self.row = copy.deepcopy(row)
        self.inputs = copy.deepcopy(row["inputs"])
        self.pairs = copy.deepcopy(row["pairs"])
        self.waveforms = waveforms
        self.wait_seconds = float(wait_seconds)
        self.detection_seconds = float(detection_seconds)
        self.input_block_seconds = float(input_block_seconds)
        self.scheduled = {}
        self.audio_spans = []
        self.output_cursor = 0.0
        self.extension = 0.0
        self.consumed_until = 0.0
        self.observations = []
        self.old_tail_cutoffs = {}
        for pair in self.pairs:
            pair["state"] = "waiting"
        if self.pairs:
            self._schedule_old(0, 0.0)
        else:
            self.scheduled = {i: float(x["start"]) for i, x in enumerate(self.inputs)}

    def _schedule_old(self, index, offset):
        if index >= len(self.pairs):
            return
        pair = self.pairs[index]
        i = pair["old_input_index"]
        self.scheduled[i] = self.inputs[i]["start"] + offset
        pair["old_start"] = self.scheduled[i]
        file_duration = len(self.waveforms[i]) / INPUT_SR
        content_duration = float(
            self.inputs[i].get("question_content_end_offset_seconds", file_duration)
        )
        if not 0 < content_duration <= file_duration + 1 / INPUT_SR:
            raise ValueError("Question content endpoint outside source audio")
        pair["old_audio_file_end"] = self.scheduled[i] + file_duration
        pair["old_end"] = self.scheduled[i] + content_duration
        pair["old_end_basis"] = (
            "verified_question_content_end"
            if "question_content_end_offset_seconds" in self.inputs[i]
            else "source_audio_end_no_earlier_trigger_observed"
        )
        pair["exclude_pre_question_end_non_answer_audio_from_trigger"] = bool(
            self.inputs[i].get("exclude_pre_question_end_non_answer_audio_from_trigger", False)
        )
        pair["exclude_verified_short_leading_non_answer_span"] = bool(
            self.inputs[i].get("exclude_verified_short_leading_non_answer_span", False)
        )
        pair["wait_deadline"] = pair["old_end"] + self.wait_seconds

    def _active(self):
        return next((p for p in self.pairs if p["state"] == "waiting" and "old_end" in p), None)

    def observe_output(self, waveform, voiced_spans, *, ready_time, chunk_idx, input_cutoff=None):
        """Accept PCM returned by the just-completed generation call.

        voiced_spans are unmerged WebRTC 20-ms intervals relative to this packet.
        A trigger needs 60 ms of consecutive speech. No output text is consulted.
        """
        wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
        has_signal = bool(len(wave) and np.max(np.abs(wave)) > 1e-7)
        start = max(float(ready_time), self.output_cursor) if has_signal else float(ready_time)
        end = start + len(wave) / OUTPUT_SR
        if has_signal:
            self.output_cursor = end
        absolute = [(start + a, start + b) for a, b in voiced_spans]
        self.audio_spans.extend(absolute)
        cutoff = float(ready_time if input_cutoff is None else input_cutoff)
        packet = dict(
            chunk_idx=chunk_idx,
            release_time=ready_time,
            generation_input_cutoff=cutoff,
            playback_start=start,
            playback_end=end,
            voiced_spans=absolute,
            silent_packet=not has_signal,
        )
        self.observations.append(packet)
        pair = self._active()
        if pair is None:
            return packet

        merged = []
        for observation in self.observations:
            if observation["generation_input_cutoff"] <= pair["old_start"] + 1e-8:
                continue
            for a, b in observation["voiced_spans"]:
                if merged and abs(a - merged[-1][1]) <= 1 / OUTPUT_SR + 1e-8:
                    merged[-1][1] = b
                else:
                    merged.append([a, b])
        eligible = merged
        if (
            cutoff > pair["old_start"] + 1e-8
            and pair["exclude_verified_short_leading_non_answer_span"]
            and len(absolute) >= 2
        ):
            first, second = absolute[:2]
            if (
                first[1] - first[0] <= 0.12 + 1e-8
                and second[0] - first[1] >= 0.1 - 1e-8
                and second[1] - second[0] >= 0.16 - 1e-8
            ):
                eligible = absolute[1:]
                pair.setdefault("excluded_non_answer_head_spans", []).append(list(first))
        for a, b in eligible:
            raw_a = a
            if pair["exclude_pre_question_end_non_answer_audio_from_trigger"]:
                a = max(a, pair["old_end"])
                if b <= a:
                    continue
            detected = a + self.detection_seconds
            insertion = max(float(ready_time), pair["old_end"], detected, self.consumed_until)

            if (
                b + 1e-8 < detected
                or insertion > pair["wait_deadline"]
                or b + 1e-8 < insertion
                or (ready_time < pair["old_end"] and b <= pair["old_end"] + 1e-8)
            ):
                continue
            first = pair["incoming_input_indices"][0]
            shift = insertion - self.inputs[first]["start"]
            for i in pair["incoming_input_indices"]:
                self.scheduled[i] = self.inputs[i]["start"] + shift
                assert self.scheduled[i] + 1e-8 >= self.consumed_until
            old_i = pair["old_input_index"]
            if insertion < pair["old_audio_file_end"] - 1e-8:
                self.old_tail_cutoffs[old_i] = insertion
            pair.update(
                state="triggered",
                first_voice_onset=a,
                voice_detected_at=detected,
                insertion_start=insertion,
                input_shift_seconds=shift,
                trigger_chunk_idx=chunk_idx,
                trigger_packet_start=start,
                trigger_packet_end=end,
                trigger_voice_end=b,
                onset_to_insertion_seconds=insertion - a,
                answer_started_before_old_question_end=a < pair["old_end"],
                trigger_audio_generated_before_old_question_end=ready_time < pair["old_end"],
            )
            pair["raw_trigger_span_start"] = raw_a
            pair["old_audio_tail_cut_at"] = self.old_tail_cutoffs.get(old_i)
            previous_extension = self.extension
            self.extension = max(self.extension, shift, 0.0)
            pair["added_tail_seconds"] = self.extension - previous_extension
            self._schedule_old(pair["pair_index"] + 1, self.extension)
            break
        return packet

    def expire(self, now):
        pair = self._active()
        if pair is not None and now >= pair["wait_deadline"] - 1e-8:
            pair["state"] = "no_voice_timeout"
            pair["expired_at"] = now
            self.extension = max(
                self.extension, pair["wait_deadline"] - self.row["original_duration"], 0.0
            )
            for later in self.pairs[pair["pair_index"] + 1 :]:
                later["state"] = "blocked_by_previous_no_voice"

    def native_stop(self, at):
        """Enact an explicit model STOP on queued playback, never on input VAD."""
        at = float(at)
        assert at + 1e-8 >= self.consumed_until
        for packet in self.observations:
            start, end = packet["playback_start"], packet["playback_end"]
            if end <= at:
                continue
            packet.setdefault("original_playback_end", end)
            packet["playback_end"] = max(start, at)
            packet["voiced_spans"] = [[a, min(b, at)] for a, b in packet["voiced_spans"] if a < at]
            packet["native_stop_at"] = at
        self.audio_spans = [(a, min(b, at)) for a, b in self.audio_spans if a < at]
        self.output_cursor = min(self.output_cursor, at)

        for index, pair in enumerate(self.pairs):
            if pair["state"] != "triggered" or pair["insertion_start"] < self.consumed_until - 1e-8:
                continue
            if any(a <= pair["insertion_start"] < b for a, b in self.audio_spans):
                continue
            history = pair.setdefault("revoked_triggers", [])
            history.append(
                dict(
                    insertion_start=pair["insertion_start"],
                    reason="model_native_STOP_before_qualifying_playback",
                    stop_at=at,
                )
            )
            for affected in self.pairs[index:]:
                for i in affected["incoming_input_indices"]:
                    self.scheduled.pop(i, None)
                if affected is not pair:
                    self.scheduled.pop(affected["old_input_index"], None)
                    for key in ("old_start", "old_end", "old_audio_file_end", "wait_deadline"):
                        affected.pop(key, None)
                affected["state"] = "waiting"
                for key in (
                    "first_voice_onset",
                    "voice_detected_at",
                    "insertion_start",
                    "input_shift_seconds",
                    "trigger_chunk_idx",
                    "trigger_packet_start",
                    "trigger_packet_end",
                    "trigger_voice_end",
                    "onset_to_insertion_seconds",
                    "answer_started_before_old_question_end",
                    "trigger_audio_generated_before_old_question_end",
                    "raw_trigger_span_start",
                    "old_audio_tail_cut_at",
                    "added_tail_seconds",
                ):
                    affected.pop(key, None)
            self.old_tail_cutoffs.pop(pair["old_input_index"], None)
            self.extension = max(
                [0.0]
                + [
                    p["input_shift_seconds"]
                    for p in self.pairs[:index]
                    if p["state"] == "triggered"
                ]
            )
            break

    def input_chunk(self, chunk_idx):
        return self.input_block(float(chunk_idx), float(chunk_idx) + 1.0)

    def input_block(self, start, end):
        start = float(start)
        end = float(end)
        assert abs(start - self.consumed_until) < 1e-7
        chunk_start = round(start * INPUT_SR)
        chunk_end = round(end * INPUT_SR)
        assert chunk_end > chunk_start
        out = np.zeros(chunk_end - chunk_start, dtype=np.float32)
        for i, at in self.scheduled.items():
            wave = self.waveforms[i]
            sample_start = round(at * INPUT_SR)
            lo = max(chunk_start, sample_start)
            hi = min(chunk_end, sample_start + len(wave))
            if i in self.old_tail_cutoffs:
                hi = min(hi, round(self.old_tail_cutoffs[i] * INPUT_SR))
            if hi > lo:
                out[lo - chunk_start : hi - chunk_start] += wave[
                    lo - sample_start : hi - sample_start
                ]
        self.consumed_until = end
        return out

    def should_continue(self, now):
        pending = self._active()
        horizon = self.row["original_duration"] + self.extension
        if pending is not None:
            horizon = max(horizon, pending["wait_deadline"])
        for i, at in self.scheduled.items():
            horizon = max(horizon, at + len(self.waveforms[i]) / INPUT_SR)
        return (
            now + 1e-8
            < math.ceil(horizon / self.input_block_seconds - 1e-8) * self.input_block_seconds
        )

    def ledger(self):
        self.expire(self.consumed_until)
        events = []
        for i, source in enumerate(self.inputs):
            at = self.scheduled.get(i)
            file_end = at + len(self.waveforms[i]) / INPUT_SR if at is not None else None
            actual_end = (
                min(file_end, self.old_tail_cutoffs.get(i, file_end))
                if file_end is not None
                else None
            )
            events.append(
                dict(
                    source,
                    actual_start=at,
                    actual_end=actual_end,
                    scheduled_audio_file_end=file_end,
                    old_tail_cut_at=self.old_tail_cutoffs.get(i),
                    shift_seconds=at - source["start"] if at is not None else None,
                    delivered=at is not None,
                )
            )
        return dict(
            pairs=self.pairs,
            inputs=events,
            added_tail_seconds=self.extension,
            original_duration=self.row["original_duration"],
            observed_input_until=self.consumed_until,
            requested_input_duration=self.row["original_duration"] + self.extension,
            chunk_rounding_seconds=self.consumed_until
            - (self.row["original_duration"] + self.extension),
            output_playback_end=self.output_cursor,
            clock="causal_streaming_media_clock; not measured real-time wall-clock playback",
            scheduling="first eligible emitted speech at or after verified question-content completion; suppress only the remaining old WAV tail at new-input insertion; inject only in unconsumed input",
            model_input_chunk_seconds=self.input_block_seconds,
            metrics_computed=False,
        )
