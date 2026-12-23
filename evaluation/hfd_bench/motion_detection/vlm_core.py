import json
import math
import re

TARGET_PROMPT = """Locate this specific target action in the video:
TARGET ACTION: {query}

The video shows ONE Unitree G1 robot, using the same single fixed-angle camera as HFD inference. The camera follows the robot's position; its angle and distance do not switch.
The robot may move while LISTENING or waiting for a command: shifting its weight, moving its arms, changing its stance, making balance corrections, or preparing to act. These movements are NOT automatically the target action.
First identify what body movement would distinguish the TARGET ACTION from those unrelated listening/waiting movements. Mark a start only when that target-specific movement is visibly present and develops into the target action. Do not mark the first body movement or the start of the video by default.
Search the entire video. The target may start late, end early, repeat, overlap another action, or be absent. If the description says "from the beginning to the end", it describes the action, NOT a guarantee that the action occupies this whole session.
End an interval when the target-specific action actually stops or gives way to an unrelated action. A pose deliberately held as part of the target can remain active at zero speed. Ordinary standing or a generic preparation pose is not sufficient evidence.
Judge only visible body motion. Do not infer unseen props, object identity, weight, color, user intent, or hidden actions. If the action cannot be identified from visible motion, Return [].
Use the video's elapsed time in seconds, with decimal timestamps when supported by the frames. Return ALL target intervals, each as [start, end], where 0 <= start < end <= the video duration. Return only a JSON array; no explanation.
TARGET ACTION: {query}
"""


def frame_budget(duration, fps=5.0):
    """Keep at least fps frames/second; Qwen requires an even frame count."""
    if not math.isfinite(duration) or duration <= 0 or fps < 5:
        raise ValueError("Positive duration and at least 5 video frames/second required")
    return max(2, 2 * math.ceil(duration * fps / 2))


def merge_spans(spans):
    result = []
    for start, end in sorted(spans):
        if not all(math.isfinite(float(x)) for x in [start, end]) or start < 0 or end <= start:
            raise ValueError("Invalid interval")
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([float(start), float(end)])
    return result


def parse_response(text, duration):

    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("Unclosed JSON fence")
        s = "\n".join(lines[1:-1])
    data = json.loads(s)
    if not isinstance(data, list):
        raise ValueError("Expected an array")

    def numeric(x):
        return not isinstance(x, bool) and (
            isinstance(x, (int, float))
            or isinstance(x, str)
            and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", x.strip())
            is not None
        )

    if len(data) == 2 and all(numeric(x) for x in data):
        data = [data]
    spans = []
    for pair in data:
        if isinstance(pair, dict):
            if set(pair) == {"start", "end"}:
                pair = [pair["start"], pair["end"]]
            elif set(pair) == {"start_time", "end_time"}:
                pair = [pair["start_time"], pair["end_time"]]
            elif set(pair) == {"start_seconds", "end_seconds"}:
                pair = [pair["start_seconds"], pair["end_seconds"]]
        if not isinstance(pair, list) or len(pair) != 2 or not all(numeric(x) for x in pair):
            raise ValueError("Expected explicit numeric start/end timestamps")
        start, end = map(float, pair)
        if not math.isfinite(start + end) or start < 0 or end > duration + 0.02 or end <= start:
            raise ValueError("Out-of-video or invalid interval")
        spans.append([start, end])
    return merge_spans(spans)
