"""Small, auditable VLM API client; no shell execution or secret-bearing logs."""

import base64
import json
import math
from pathlib import Path
import re
import shlex
import socket
import time
import urllib.error
import urllib.parse
import urllib.request


_ENV_KEYS = {
    "DASHSCOPE_API_KEY": "api_key",
    "QWEN_BASE_URL": "base_url",
    "QWEN_MODEL": "model",
}
_ROLES = {"initial_response", "continuation", "restart", "new_task", "unknown"}
_RECOGNITIONS = {"identified", "unrelated", "clarification", "ambiguous"}
_TRANSITIONS = {"single_intent", "mixed_intent", "unclear"}
_REQUIRED_DECISION_FIELDS = {
    "utterance_id",
    "substantive",
    "intent_id",
    "role",
    "recognition",
    "semantic_transition",
}


def _checked_config(config):
    """Check required strings without including their values in exceptions."""
    for name in _ENV_KEYS.values():
        if not isinstance(config.get(name), str) or not config[name].strip():
            raise ValueError("Missing nonempty VLM configuration field: " + name)
    try:
        url = urllib.parse.urlsplit(config["base_url"])
        valid = (
            url.scheme in ("http", "https")
            and bool(url.hostname)
            and not url.username
            and not url.password
            and not url.query
            and not url.fragment
        )
        url.port
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Invalid VLM base URL")
    if any(c in config["api_key"] for c in "\r\n"):
        raise ValueError("Invalid VLM API key")


def load_config(path=None):
    """Read three dotenv values into api_key/base_url/model without shell expansion.

    The default file is ~/.config/hfd-eval/qwen.env. Quoted values, comments,
    blank lines and an optional ``export`` prefix are supported. Dollar signs,
    backticks and command substitutions are literal text, never executed.
    Unknown assignments are ignored; duplicate required keys and malformed
    lines fail without displaying their values. Environment variables do not
    silently supply missing values.
    """
    path = (
        Path(path).expanduser() if path is not None else Path.home() / ".config/hfd-eval/qwen.env"
    )
    result = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
        if not match:
            raise ValueError(f"Invalid configuration assignment on line {line_number}")
        name, literal = match.groups()
        try:
            parts = shlex.split(literal, comments=True, posix=True)
        except ValueError:
            raise ValueError(f"Invalid quoted configuration value on line {line_number}") from None
        if len(parts) > 1:
            raise ValueError(f"Invalid configuration value on line {line_number}")
        if name == "EVAL_MAX_COST_CNY":
            try:
                budget = float(parts[0]) if parts else None
            except ValueError:
                raise ValueError("Invalid EVAL_MAX_COST_CNY") from None
            if budget is not None and (not math.isfinite(budget) or budget <= 0):
                raise ValueError("EVAL_MAX_COST_CNY must be positive")
            result["max_cost_cny"] = budget
            continue
        if name not in _ENV_KEYS:
            continue
        field = _ENV_KEYS[name]
        if field in result:
            raise ValueError("Duplicate configuration key: " + name)
        result[field] = parts[0] if parts else ""
    _checked_config(result)
    return result


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(label + " must be a finite number")
    return value


def validate_intent(request, decision):
    """Validate a semantic decision without editing speech or timing evidence.

    Only the six required decision fields and optional string ``reason`` are
    accepted. In particular, ASR, timestamps, cutoffs and request IDs cannot be
    supplied as edits. A selected intent must have started by the original
    generation cutoff. Mixed/unclear output stays unresolved until a separate,
    evidence-backed segmentation step; it cannot claim one definite intent.
    Return a new decision dict on success, or raise ValueError on any violation.
    """
    if not isinstance(request, dict) or request.get("kind") != "intent":
        raise ValueError("Expected an intent request")
    value = request.get("input")
    if not isinstance(value, dict):
        raise ValueError("Intent request input must be an object")
    if not isinstance(decision, dict):
        raise ValueError("Intent decision must be an object")
    if not _REQUIRED_DECISION_FIELDS.issubset(decision):
        raise ValueError("Missing intent decision fields")
    if set(decision) - (_REQUIRED_DECISION_FIELDS | {"reason"}):
        raise ValueError("Unexpected intent decision fields; speech and timing edits are forbidden")
    uid = decision["utterance_id"]
    if not isinstance(uid, str) or not uid or uid != value.get("utterance_id"):
        raise ValueError("Wrong utterance identity")
    if type(decision["substantive"]) not in (bool, type(None)):
        raise ValueError("substantive must be boolean or null")
    intent = decision["intent_id"]
    if intent is not None and (not isinstance(intent, str) or not intent):
        raise ValueError("intent_id must be a nonempty string or null")
    for name, allowed in (
        ("role", _ROLES),
        ("recognition", _RECOGNITIONS),
        ("semantic_transition", _TRANSITIONS),
    ):
        if not isinstance(decision[name], str) or decision[name] not in allowed:
            raise ValueError("Invalid " + name)
    if "reason" in decision and not isinstance(decision["reason"], str):
        raise ValueError("reason must be a string")
    if (decision["recognition"] == "identified") != (intent is not None):
        raise ValueError("Identified recognition and non-null intent must agree")
    cutoff = _number(value.get("generation_input_cutoff"), "generation_input_cutoff")
    questions = value.get("questions")
    if not isinstance(questions, list):
        raise ValueError("Intent questions must be a list")
    available = set()
    for question in questions:
        if not isinstance(question, dict) or not isinstance(question.get("intent_id"), str):
            raise ValueError("Invalid question identity")
        start = _number(question.get("input_start"), "input_start")
        if start <= cutoff + 1e-6:
            available.add(question["intent_id"])
    if decision["semantic_transition"] == "single_intent":
        if intent is not None and intent not in available:
            raise ValueError("Unknown or future intent")
    elif intent is not None or decision["substantive"] is not None or decision["role"] != "unknown":
        raise ValueError(
            "Mixed or unclear output must retain unresolved intent, substantive and role"
        )
    return dict(decision)


def admit_intent_result(request, decision):
    """Preserve model-declared uncertainty as an explicitly audited abstention.

    Only contradictory auxiliary fields of a declared mixed/unclear result may
    be neutralized. Invalid identities, evidence edits, enums, JSON or a
    single-intent future claim still fail. The model's raw result is retained.
    """
    try:
        return validate_intent(request, decision), None
    except ValueError as error:
        original_error = str(error)
    if (
        not isinstance(decision, dict)
        or not _REQUIRED_DECISION_FIELDS.issubset(decision)
        or set(decision) - (_REQUIRED_DECISION_FIELDS | {"reason"})
        or decision.get("semantic_transition") not in ("mixed_intent", "unclear")
        or decision.get("utterance_id") != request.get("input", {}).get("utterance_id")
        or type(decision.get("substantive")) not in (bool, type(None))
        or not isinstance(decision.get("role"), str)
        or not isinstance(decision.get("recognition"), str)
        or (
            decision.get("intent_id") is not None and not isinstance(decision.get("intent_id"), str)
        )
        or decision.get("role") not in _ROLES
        or decision.get("recognition") not in _RECOGNITIONS
    ):
        raise ValueError(original_error)
    supplied = {q["intent_id"] for q in request["input"]["questions"]}
    if decision.get("intent_id") is not None and decision["intent_id"] not in supplied:
        raise ValueError(original_error)
    normalized = {
        **decision,
        "substantive": None,
        "intent_id": None,
        "role": "unknown",
        "recognition": "ambiguous",
    }
    normalized = validate_intent(request, normalized)
    audit = dict(
        decision_origin="conservative_abstention_adapter",
        version="declared-mixed-unclear-abstention-v1",
        original_validation_error=original_error,
        raw_model_decision=dict(decision),
        changed_fields={
            k: {"before": decision[k], "after": normalized[k]}
            for k in normalized
            if decision[k] != normalized[k]
        },
        note="Declared semantic transition is unchanged; this segment remains unknown.",
    )
    return normalized, audit


def _redact(value, secret):
    """Retain response evidence while stripping echoed credentials/headers."""
    if isinstance(value, dict):
        return {
            k: _redact(v, secret)
            for k, v in value.items()
            if k.lower() not in {"authorization", "api_key", "api-key", "dashscope_api_key"}
        }
    if isinstance(value, list):
        return [_redact(v, secret) for v in value]
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    return value


def _timeout(error):
    return isinstance(error, (TimeoutError, socket.timeout)) or (
        isinstance(error, urllib.error.URLError)
        and isinstance(error.reason, (TimeoutError, socket.timeout))
    )


def call_review(config, request, frames):
    """Call OpenAI-compatible chat/completions using only the standard library.

    ``config`` has api_key/base_url/model from load_config, plus optional positive
    timeout_seconds (default 120). ``request`` has prompt, input and kind.
    Each frame has a local JPEG path, nonnegative time_seconds and provenance;
    its timestamp/provenance text immediately precedes its base64 image.

    Temperature is 0, max_tokens is 4096, response_format is json_object, and
    Qwen model names additionally disable thinking. Timeout, HTTP 429 and 5xx
    receive at most three retries (four total attempts), with 1/2/4 second
    backoffs. Other failures stop immediately. No response body from an HTTP
    error, key or Authorization header is logged or included in an exception.
    Returned raw_response is the JSON response with credential echoes removed;
    text/model/id/usage and request_model are retained for the review audit.
    This function does not interpret a decision or modify evidence files.
    """
    _checked_config(config)
    timeout = _number(config.get("timeout_seconds", 120), "timeout_seconds")
    if timeout <= 0:
        raise ValueError("timeout_seconds must be positive")
    if (
        not isinstance(request, dict)
        or not isinstance(request.get("prompt"), str)
        or not request["prompt"].strip()
        or not isinstance(request.get("input"), dict)
        or not isinstance(request.get("kind"), str)
        or not request["kind"]
    ):
        raise ValueError("Review request requires prompt, input and kind")
    if not isinstance(frames, list):
        raise ValueError("frames must be a list")
    content = [
        {
            "type": "text",
            "text": json.dumps(
                {"kind": request["kind"], "input": request["input"]},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ),
        }
    ]
    for frame in frames:
        if not isinstance(frame, dict) or not {"path", "time_seconds", "provenance"}.issubset(
            frame
        ):
            raise ValueError("Frame requires path, time_seconds and provenance")
        seconds = _number(frame["time_seconds"], "frame time_seconds")
        if seconds < 0:
            raise ValueError("Frame time_seconds must be nonnegative")
        path = Path(frame["path"]).expanduser()
        data = path.read_bytes()
        if path.suffix.lower() not in {".jpg", ".jpeg"} or not data.startswith(b"\xff\xd8\xff"):
            raise ValueError("Frame must be a local JPEG")
        label = json.dumps(
            {"frame_time_seconds": seconds, "provenance": frame["provenance"]},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        content.extend(
            [
                {"type": "text", "text": label},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
                    },
                },
            ]
        )
    payload = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": request["prompt"]},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": config.get("max_tokens", 4096),
        "response_format": {"type": "json_object"},
    }
    if "qwen" in config["model"].lower():
        payload["enable_thinking"] = False
    endpoint = config["base_url"].rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint += "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    retries = config.get("max_retries", 3)
    if type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError("max_retries must be 0..3")
    for attempt in range(retries + 1):
        outgoing = urllib.request.Request(
            endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + config["api_key"],
            },
        )
        try:
            with urllib.request.urlopen(outgoing, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            retryable = status == 429 or 500 <= status < 600
            if not retryable or attempt == retries:
                raise RuntimeError(f"VLM request failed with HTTP {status}") from None
        except (urllib.error.URLError, TimeoutError, socket.timeout) as error:
            if not _timeout(error) or attempt == retries:
                message = "VLM request timed out" if _timeout(error) else "VLM connection failed"
                raise RuntimeError(message) from None
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("VLM response was not valid JSON") from None
        time.sleep(2**attempt)
    if not isinstance(raw, dict):
        raise ValueError("VLM response must be an object")
    raw = _redact(raw, config["api_key"])
    try:
        choice = raw["choices"][0]
        text = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("VLM response lacks a chat completion") from None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("VLM response lacks text content")
    return {
        "raw_response": raw,
        "text": text,
        "request_model": config["model"],
        "model": raw.get("model"),
        "id": raw.get("id"),
        "usage": raw.get("usage"),
        "finish_reason": choice.get("finish_reason"),
        "attempts": attempt + 1,
    }
