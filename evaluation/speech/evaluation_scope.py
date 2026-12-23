"""User-approved exclusion of unresolved two-transcript H/I model-sessions."""

TASKS = frozenset(("hesitation", "interruption"))
POLICY = "exclude_two_asr_unresolved_model_session_20261102"


def exclusion(job, semantic):
    if job["task"] not in TASKS:
        return None
    failed = [r for r in semantic.get("records", []) if r.get("evaluation_negative")]
    if not failed:
        return None
    return dict(
        model=job["model"],
        id=job["id"],
        task=job["task"],
        policy=POLICY,
        reason="unresolved_after_whisper_and_omni_flash",
        scope="model_session_all_metric_numerators_and_denominators",
        utterances=[
            dict(
                utterance_id=r["original_utterance_id"],
                audio_sha256=r["audio_sha256"],
                whisper_transcript=r.get("recovery", {}).get("whisper_transcript"),
                omni_flash_transcript=r["transcript"],
                review_request_sha256=r.get("request_sha256"),
                recovery=r.get("recovery", {}),
            )
            for r in failed
        ],
    )
