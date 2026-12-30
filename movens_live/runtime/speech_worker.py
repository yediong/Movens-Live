from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import os
import time
import numpy as np
import torch


class IncompleteSpeechError(RuntimeError):
    pass


class SpeechWorker:
    def __init__(self, model, backbone, output):
        from transformers import Qwen2_5OmniForConditionalGeneration
        from movens_live.runtime.speech import SpeechRuntimeConfig

        self.model, self.output = (model, Path(output))
        self.output.mkdir(parents=True, exist_ok=True)
        self.config = SpeechRuntimeConfig(
            solver=os.environ.get("MOVENS_SPEECH_SOLVER", "euler"),
            solver_steps=int(os.environ.get("MOVENS_SPEECH_SOLVER_STEPS", "6")),
            codec_chunk_codes=int(os.environ.get("MOVENS_SPEECH_CODEC_CHUNK_CODES", "36")),
            first_chunk_codes=int(os.environ.get("MOVENS_SPEECH_FIRST_CHUNK_CODES", "36")),
            playback_buffer_seconds=float(
                os.environ.get("MOVENS_SPEECH_PLAYBACK_BUFFER_SECONDS", ".20")
            ),
        ).validate()
        self.native = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            str(backbone), dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        self.native.thinker.audio_tower = None
        self.native.thinker.visual = None
        from movens_live.runtime.voice_weight_sharing import share_identical_voice_weights

        shared = share_identical_voice_weights(self.native.thinker, model)
        self.voice_weights_shared_bytes = shared
        required = float(os.environ.get("MOVENS_VOICE_SHARE_MIN_GIB", "0")) * 1024**3
        if shared < required:
            raise RuntimeError(
                f"Voice sharing saved {shared / 1024**3:.2f} GiB, below admission budget"
            )
        print(
            f"[speech] shared frozen weights: {shared / 1024**3:.2f} GiB; independent voice modules/KV",
            flush=True,
        )
        self.native.to(model.device).eval().requires_grad_(False)
        self.native.token2wav.float()
        self.native.voice_thinker = self.native.thinker
        self.stream = torch.cuda.Stream(device=model.device)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speech-answer")
        self.jobs = []
        self.failures = []
        self.cancellations = []
        engine = os.environ.get("MOVENS_SPEECH_ENGINEERING", "1")
        self.parallel_text = os.environ.get("MOVENS_SPEECH_PARALLEL_TEXT", engine) == "1"
        self.owned_snapshot = os.environ.get("MOVENS_SPEECH_OWNED_SNAPSHOT", engine) == "1"
        self.replace_pending = os.environ.get("MOVENS_SPEECH_REPLACE_PENDING", engine) == "1"
        self.text_prefetch = int(os.environ.get("MOVENS_SPEECH_TEXT_PREFETCH", "2"))
        self.voice_prefix = None
        self.voice_graph = None
        self.talker_graph = None
        self.parallel_learner = os.environ.get("MOVENS_SPEECH_PARALLEL_LEARNER", engine) == "1"
        if os.environ.get("MOVENS_SPEECH_REUSE_PREFIX", engine) == "1":
            from movens_live.runtime.native_streaming_speech import prepare_native_voice_prefix

            with (
                torch.cuda.stream(self.stream),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                self.voice_prefix = prepare_native_voice_prefix(
                    self.native.voice_thinker, model.vlm_processor.tokenizer
                )
            self.stream.synchronize()
        if os.environ.get("MOVENS_SPEECH_TALKER_GRAPH", engine) == "1":
            from movens_live.runtime.native_streaming_speech import (
                prepare_native_voice_prefix,
                prepare_native_talker_graph,
            )

            with (
                torch.cuda.stream(self.stream),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                if self.voice_prefix is None:
                    self.voice_prefix = prepare_native_voice_prefix(
                        self.native.voice_thinker, model.vlm_processor.tokenizer
                    )
                self.talker_graph = prepare_native_talker_graph(
                    self.native,
                    model.vlm_processor.tokenizer,
                    self.voice_prefix,
                    max_codec_tokens=int(os.environ.get("MOVENS_SPEECH_MAX_CODEC_TOKENS", "1500")),
                )
            self.stream.synchronize()
        if os.environ.get("MOVENS_SPEECH_VOICE_GRAPH", "0") == "1":
            from movens_live.runtime.native_streaming_speech import prepare_native_voice_graph

            if self.voice_prefix is None:
                raise ValueError("Voice graph requires the fixed voice prefix")
            with (
                torch.cuda.stream(self.stream),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                self.voice_graph = prepare_native_voice_graph(
                    self.native.voice_thinker, self.voice_prefix
                )
            self.stream.synchronize()

    def submit(self, cache, *, window, seconds, block_on_full=True):
        """Queue a reply, returning False when a real-time caller reaches capacity."""
        pending = [job for job in self.jobs if not job.done()]
        if len(pending) >= 4 and not block_on_full:
            # Keep admitted replies intact when there is no room for the new one.
            return False

        from movens_live.runtime.native_streaming_speech import _clone_selected_cache

        submitted = time.monotonic()
        from movens_live.runtime.speech_pipeline import UtteranceCancellation

        if self.replace_pending:
            for old in self.cancellations:
                old.cancel(seconds)
        token = UtteranceCancellation()
        self.cancellations.append(token)
        answer_model = getattr(self.model, "qa_model", None) or self.model
        answer_cache = cache.qa_cache if answer_model is not self.model else cache
        if answer_cache is None:
            raise RuntimeError("Speech requires the independently encoded QA history")
        snapshot = replace(
            answer_cache,
            past_key_values=_clone_selected_cache(
                answer_cache.past_key_values, torch.tensor([0], device=self.model.device)
            ),
            attention_mask=answer_cache.attention_mask.clone(),
            qa_cache=None,
        )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.model.device))
        if len(pending) >= 4:
            try:
                pending[0].result()
            except IncompleteSpeechError:
                pass
        ordinal = len(self.jobs)
        self.jobs.append(
            self.pool.submit(
                self._generate,
                snapshot,
                ready,
                ordinal,
                window,
                seconds,
                submitted,
                answer_model,
                token,
            )
        )
        return True

    def _generate(self, snapshot, ready, ordinal, window, seconds, submitted, answer_model, token):
        from scipy.io import wavfile
        from movens_live.runtime.native_streaming_speech import stream_native_reply, SpeechGeometry
        from movens_live.runtime.speech_pipeline import NativeSpeechTrace

        trace = NativeSpeechTrace()
        trace.set("job_queue_wait_seconds", time.monotonic() - submitted)
        if token.is_set():
            return dict(
                text="",
                ids=[],
                eos=False,
                complete=False,
                native_speech=True,
                talker_eos=False,
                samples=0,
                pcm_releases=[],
                audio_chunks=[],
                window=window,
                seconds=seconds,
                audio_path="",
                sample_rate=self.config.sample_rate,
                playback_buffer_seconds=self.config.playback_buffer_seconds,
                **token.snapshot(),
            )
        chunks, releases = ([], [])

        def on_pcm(pcm, event):
            if token.is_set():
                return
            data = pcm.detach().float().cpu().numpy().copy()
            if data.ndim != 1 or not len(data) or (not np.isfinite(data).all()):
                raise RuntimeError("Invalid native answer PCM")

            def enqueue():
                chunks.append(data)
                releases.append(
                    {
                        "sample_start": int(event["sample_start"]),
                        "sample_end": int(event["sample_end"]),
                        "available_seconds": seconds + time.monotonic() - submitted,
                    }
                )

            token.accept(enqueue)

        with (
            torch.cuda.device(self.model.device),
            torch.cuda.stream(self.stream),
            torch.inference_mode(),
        ):
            self.stream.wait_event(ready)
            from movens_live.runtime.speech_pipeline import record_snapshot_stream

            record_snapshot_stream(snapshot, self.stream)
            record = stream_native_reply(
                self.native,
                answer_model,
                snapshot,
                [],
                seed=26091900 + ordinal,
                on_pcm=on_pcm,
                native_text_conditioning=True,
                solver=self.config.solver,
                num_steps=self.config.solver_steps,
                geometry=SpeechGeometry(chunk_codes=self.config.codec_chunk_codes),
                first_chunk_codes=self.config.first_chunk_codes,
                fused_flash_kv=True,
                parallel_decoder=True,
                parallel_text=self.parallel_text,
                text_prefetch=self.text_prefetch,
                owned_snapshot=self.owned_snapshot,
                voice_prefix=self.voice_prefix,
                voice_graph=self.voice_graph,
                cancel=token,
                trace=trace,
                talker_graph=self.talker_graph,
                parallel_learner=self.parallel_learner,
                max_codec_tokens=int(os.environ.get("MOVENS_SPEECH_MAX_CODEC_TOKENS", "1500")),
            )
            self.stream.synchronize()
        record.pop("branch_tape", None)
        record["voice_weights_shared_bytes"] = self.voice_weights_shared_bytes
        record["speech_profile"] = trace.report()
        record.update(token.snapshot())
        cancelled = record.get("cancelled", False)
        if cancelled:
            record["samples"] = sum((len(x) for x in chunks))
            record["complete"] = False
            record.update(
                window=window,
                seconds=seconds,
                audio_path="",
                sample_rate=self.config.sample_rate,
                pcm_releases=releases,
                playback_buffer_seconds=self.config.playback_buffer_seconds,
            )
            if not chunks:
                return record
        if not cancelled and (not record.get("native_speech") or not chunks):
            raise RuntimeError(f"Native speech produced no audio: {record.get('text')}")
        if not cancelled and (not record.get("talker_eos")):
            import json

            diagnostic = dict(
                record,
                complete=False,
                window=window,
                seconds=seconds,
                error="codec_limit_before_eos",
            )
            (self.output / f"incomplete_speech_{ordinal:03d}.json").write_text(
                json.dumps(diagnostic, ensure_ascii=False, default=str)
            )
            raise IncompleteSpeechError(
                "Native speech hit codec limit before EOS; refusing truncated answer"
            )
        audio = np.concatenate(chunks)
        if len(audio) != record["samples"] or (
            not cancelled and float(np.max(np.abs(audio))) < 1e-05
        ):
            raise RuntimeError("Native speech PCM count mismatch or silent answer")
        path = self.output / f"answer_{ordinal:03d}_24k.wav"
        wavfile.write(path, self.config.sample_rate, audio)
        record.update(
            window=window,
            seconds=seconds,
            audio_path=path.name,
            sample_rate=self.config.sample_rate,
            pcm_releases=releases,
            playback_buffer_seconds=self.config.playback_buffer_seconds,
        )
        print(f"[speech] {record['text']!r}: {len(audio) / 24000:.2f}s -> {path}", flush=True)
        return record

    def finish(self, *, allow_incomplete=False):
        try:
            answers = []
            self.failures = []
            for ordinal, job in enumerate(self.jobs):
                try:
                    value = job.result()
                    tokens = getattr(self, "cancellations", [])
                    if ordinal < len(tokens):
                        value.update(tokens[ordinal].snapshot())
                    answers.append(value)
                except IncompleteSpeechError as exc:
                    if not allow_incomplete:
                        raise
                    self.failures.append(dict(ordinal=ordinal, error=str(exc)))
                    print(f"[speech-speech:incomplete] answer {ordinal}: {exc}", flush=True)
            return answers
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def schedule_speech(answers, sample_rate=24000):
    end = 0
    segments = []
    for answer in answers:
        if int(answer.get("sample_rate", sample_rate)) != sample_rate:
            raise ValueError("Answer PCM sample rate differs from playback clock")
        cancelled = bool(answer.get("cancelled", False))
        cutoff = None
        if cancelled:
            seconds = answer.get("cancelled_at_seconds")
            if seconds is None or not np.isfinite(seconds) or seconds < answer["seconds"]:
                raise ValueError("Invalid causal speech cancellation time")
            cutoff = int(np.ceil(float(seconds) * sample_rate))
        cursor = 0
        last_available = float(answer["seconds"])
        for i, chunk in enumerate(answer["pcm_releases"]):
            if chunk["sample_start"] != cursor or chunk["sample_end"] <= cursor:
                raise ValueError("Answer PCM has gaps or duplicated chunks")
            available = float(chunk["available_seconds"])
            if not np.isfinite(available) or available < last_available:
                raise ValueError("Answer audio precedes its causal trigger")
            last_available = available
            if i == 0:
                available += float(answer["playback_buffer_seconds"])
            start = max(end, int(np.ceil(available * sample_rate)))
            size = chunk["sample_end"] - cursor
            playable = size if cutoff is None else max(0, min(size, cutoff - start))
            if playable:
                segments.append(
                    dict(
                        path=answer["audio_path"],
                        source_start=cursor,
                        source_end=cursor + playable,
                        start=start,
                        end=start + playable,
                    )
                )
                end = start + playable
            cursor = chunk["sample_end"]
        if cursor != int(answer["samples"]):
            raise ValueError("Answer playback would truncate generated samples")
    return segments
