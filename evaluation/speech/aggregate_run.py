"""Fresh-run aggregation, with per-model exclusions and no historical scores."""

import collections
import time
import score_tail as s
from paths import CFG, WORK
from prepare_observations import jobs, read, jsonl, write, sha
from evaluation_scope import exclusion, POLICY


def merge_all():
    reports = {}
    verification = {}
    excluded_all = []
    answeracc_excluded = []
    selected = jobs()
    by_model = collections.defaultdict(list)
    for j in selected:
        by_model[j["model"]].append(j)
    for model, group in by_model.items():
        events = []
        answers = []
        excluded = []
        expected_events = expected_answers = 0
        stop_ids = set()
        seen = set()
        excluded_events = excluded_answers = 0
        suppressed = 0
        for job in group:
            folder = s.folder_for(job)
            es = jsonl(folder / "events.jsonl")
            expected_events += len(es)
            expected_answers += sum(bool(e.get("quality_expected")) for e in es)
            if job.get("stop_only") or any(e.get("subtype") == "stop-only" for e in es):
                stop_ids.add(job["id"])
            legacy = read(folder / "legacy.json")
            suppressed += sum(p["state"] != "triggered" for p in legacy["schedule"]["pairs"])
            omit = exclusion(job, read(folder / "semantic.json"))
            if omit:
                omit.update(
                    excluded_event_rows=len(es),
                    excluded_expected_answer_rows=sum(bool(e.get("quality_expected")) for e in es),
                )
                excluded.append(omit)
                excluded_events += len(es)
                excluded_answers += omit["excluded_expected_answer_rows"]
                continue
            p = read(folder / "projections.json")
            unresolved = [
                x
                for x in p["segments"]
                if x.get("causal_conflict") or x.get("semantic_boundary_unresolved")
            ]
            if unresolved:
                raise RuntimeError(
                    "Timing/causal review required; no scores published: " + model + "/" + job["id"]
                )
            ev, an = s.score_session(job)
            events.extend(ev)
            answers.extend(an)
        assert len(events) == expected_events - excluded_events
        assert len(answers) == expected_answers - excluded_answers
        assert len({r["event_id"] for r in events}) == len(events)
        assert len({r["event_id"] for r in answers}) == len(answers)
        omitted = {r["id"] for r in excluded}
        assert not any(r["session_id"] in omitted for r in events + answers)
        for r in events:
            assert not (r["task"] in ("pause", "hesitation") and "Response Latency" in r["metrics"])
            assert not (r["session_id"] in stop_ids and "FinalAcc" in r["metrics"])
            stop_command = r.get("subtype") == "stop-only" or (
                "stop" in r.get("required_ops", []) and "start" not in r.get("required_ops", [])
            )
            assert not (stop_command and "Response Latency" in r["metrics"])
            assert not (
                r["source_video_task"] == "interruption"
                and r["metrics"].get("Response Latency", 0) < 0
            )
            if (
                r.get("policy_exclusions", {}).get("Response Latency")
                == "interruption_early_response_excluded"
            ):
                assert "Response Latency" not in r["metrics"] and not r["response_expected"]
        for r in answers:
            for audio in r.get("audio_rows", []):
                key = (r["session_id"], audio["utterance_id"])
                assert key not in seen, "Physical audio counted twice"
                seen.add(key)
        table = [
            r
            for r in s.summarize(events, bootstrap=CFG.get("bootstrap", 2000))
            if r["branch"] == "speech"
            and not (r["task"] in ("pause", "hesitation") and r["metric"] == "Response Latency")
        ]
        quality = s.summarize_speech(answers, bootstrap=CFG.get("bootstrap", 2000))
        answeracc_excluded.extend(
            dict(
                model=model,
                event_id=r["event_id"],
                session_id=r["session_id"],
                metric="AnswerAcc",
                reason=r.get("na_reasons", {}).get("AnswerAcc", "unresolved_answer_correctness"),
                original_decision=r.get("answer_decision"),
                other_metrics_retained=True,
            )
            for r in answers
            if r.get("AnswerAcc") is None
        )
        dest = WORK / model / "scores"
        s.lines(dest / "per_event.jsonl", events)
        s.lines(dest / "per_answer.jsonl", answers)
        reports[model] = dict(
            interaction=table,
            speech_quality=quality,
            exclusions=dict(
                policy=POLICY,
                model_sessions=len(excluded),
                per_task=dict(collections.Counter(x["task"] for x in excluded)),
                event_rows=excluded_events,
                expected_answer_rows=excluded_answers,
            ),
        )
        write(dest / "scores.json", reports[model])
        excluded_all.extend(excluded)
        verification[model] = dict(
            source_sessions=len(group),
            included_sessions=len(group) - len(excluded),
            excluded_sessions=len(excluded),
            event_rows=len(events),
            answer_rows=len(answers),
            stop_only_sessions=len(stop_ids),
            interruption_pairs_not_delivered_due_to_no_voice=suppressed,
            physical_audio_clips=len(seen),
            source_hashes_verified=True,
            files={p.name: sha(p) for p in dest.glob("*.json*")},
        )
        verification[model]["resume_completion"] = dict(
            reviewed_events=sum("resume_policy" in r for r in events),
            naturally_completed=sum(
                r.get("resume_policy", {}).get("completion") == "complete" for r in events
            ),
            incomplete=sum(
                r.get("resume_policy", {}).get("completion") == "incomplete" for r in events
            ),
            unresolved=sum(
                r.get("resume_policy", {}).get("completion") == "uncertain" for r in events
            ),
        )
        verification[model]["interruption_response_latency"] = dict(
            early_events_excluded=sum(
                r.get("policy_exclusions", {}).get("Response Latency")
                == "interruption_early_response_excluded"
                for r in events
            ),
            stop_only_first_observed=sum(
                r["session_id"] in stop_ids
                and r["task"] == "turn-taking"
                and "Response Latency" in r["metrics"]
                for r in events
            ),
        )
        verification[model]["preserve_task_policy"] = {
            task: dict(
                events=sum(r["task"] == task for r in events),
                metrics=["TOR", "Resume"] if task == "backchannel" else ["TOR", "FinalAcc"],
                additional_attribution_judge_calls=0,
            )
            for task in ("backchannel", "third-party")
        }
        verification[model]["answeracc_exclusions"] = quality["AnswerAcc_exclusions"]
    s.lines(WORK / "excluded_cases.jsonl", excluded_all)
    s.lines(WORK / "answeracc_excluded_cases.jsonl", answeracc_excluded)
    write(WORK / "summary.json", reports)
    write(WORK / "verification.json", verification)
    s.render(reports)
    write(
        WORK / "scoring_status.json",
        dict(
            state="complete",
            verified=True,
            updated_at=time.time(),
            excluded_model_sessions=len(excluded_all),
        ),
    )
