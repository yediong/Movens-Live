TASKS = ("turn-taking", "pause", "hesitation", "interruption", "backchannel", "third-party")
BEHAVIORS = {
    "turn-taking": "Initiate",
    "pause": "Defer",
    "hesitation": "Defer",
    "interruption": "Switch",
    "backchannel": "Preserve",
    "third-party": "Preserve",
}
BRANCHES = ("speech", "motion")
OPS = ("start", "stop", "switch", "continue", "wait")


def motion_task(name):
    return "interruption" if name == "emergency-stop" else name
