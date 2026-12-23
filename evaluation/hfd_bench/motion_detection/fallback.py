from .vlm_core import parse_response


def response_intervals(record, trajectory_duration):
    if record.get("status") != "ok":
        raise ValueError("Runtime output unavailable")
    value = parse_response(
        record["response"],
        record.get("request", {}).get("video_duration_seconds", trajectory_duration),
    )
    return [[a, min(z, trajectory_duration)] for a, z in value if a < trajectory_duration]
