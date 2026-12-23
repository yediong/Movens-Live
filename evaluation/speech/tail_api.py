"""One resumable, conservative budget ledger for this entire rescoring run."""

import base64
import fcntl
import hashlib
import json
import math
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import wave

from vlm_api import load_config, call_review


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def parse(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


class BudgetClient:
    def __init__(self, work):
        self.work = Path(work)
        self.path = self.work / "api/budget.json"
        gate = self.work / "evaluation_start_gate.json"
        if gate.exists() and json.loads(gate.read_text()).get("allow_start") is False:
            raise RuntimeError("Evaluation is paused by the user; no API client may start")
        self.lock = (self.work / "api/execution.lock").open("a+")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.mutex = threading.Lock()
        self.condition = threading.Condition(self.mutex)
        self.pending = set()
        self.ledger = json.loads(self.path.read_text())
        self.ceiling = json.loads((self.work / "budget_authorization.json").read_text())[
            "cumulative_max_cost_cny"
        ]
        assert 0 < self.ceiling and self.ledger["max_cost_cny"] == self.ceiling
        from paths import CFG, resolve

        config_path = resolve(CFG.get("qwen_env", "~/.config/hfd-eval/qwen.env"))
        self.cfg = load_config(config_path)

        self.cfg.update(max_retries=0, timeout_seconds=120)

    def total(self):
        return self.ledger["prior_cost_cny"] + sum(
            t["charged_or_reserved_cny"] for t in self.ledger["transactions"].values()
        )

    def invoke(self, kind, prompt, inp, *, audio=None, model=None, max_tokens=4096, attempt=0):
        cfg = dict(self.cfg)
        cfg.update(model=model or cfg["model"], max_tokens=max_tokens)
        if audio:
            if cfg["model"] != "qwen3-omni-flash":
                raise ValueError(
                    "Current evaluation policy permits only qwen3-omni-flash for audio; no third audio model"
                )
            audio = Path(audio)
            with wave.open(str(audio)) as f:
                seconds = f.getnframes() / f.getframerate()
            assert 0 < seconds <= 120
            identity = dict(
                kind=kind,
                prompt=prompt,
                input=inp,
                model=cfg["model"],
                max_tokens=max_tokens,
                audio_sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                attempt=attempt,
            )
            price_in, price_out = 40, 20
            bound = (
                len((prompt + json.dumps(inp, ensure_ascii=False)).encode())
                + math.ceil(seconds * 100)
                + 1024
            )
        else:
            identity = dict(
                kind=kind,
                prompt=prompt,
                input=inp,
                model=cfg["model"],
                max_tokens=max_tokens,
                attempt=attempt,
            )
            assert cfg["model"] == "qwen3-vl-plus", (
                "Unpriced model requires explicit pricing configuration"
            )
            price_in, price_out = 1, 10
            bound = len((prompt + json.dumps(inp, ensure_ascii=False)).encode()) + 1024
            assert bound <= 32000, "Request exceeds priced token tier"
        key = digest(identity)
        cache = self.work / "api/cache" / (key + ".json")
        with self.mutex:
            while key in self.pending:
                self.condition.wait()
            if cache.exists():
                return json.loads(cache.read_text())
            tx = (
                key
                if key not in self.ledger["transactions"]
                else key + "-retry-" + str(time.time_ns())
            )
            reservation = (bound * price_in + max_tokens * price_out) / 1e6
            if self.total() + reservation > self.ceiling:
                raise RuntimeError("Cumulative API budget reached")
            self.ledger["transactions"][tx] = dict(
                state="reserved",
                kind=kind,
                model=cfg["model"],
                charged_or_reserved_cny=reservation,
                request_sha256=key,
                input_token_bound=bound,
                output_token_bound=max_tokens,
                pricing_cny_per_million=[price_in, price_out],
            )
            self.pending.add(key)
            write(self.path, self.ledger)
        try:
            if audio:
                raw = self.audio_call(cfg, prompt, inp, audio)
            else:
                raw = call_review(cfg, dict(kind=kind, prompt=prompt, input=inp), [])
            usage = raw.get("usage")
            charge = reservation
            if usage:
                assert usage["prompt_tokens"] <= bound and usage["completion_tokens"] <= max_tokens
                charge = (
                    usage["prompt_tokens"] * price_in + usage["completion_tokens"] * price_out
                ) / 1e6
            record = dict(identity=identity, request_sha256=key, raw=raw, completed_at=time.time())
            with self.mutex:
                write(cache, record)
                self.ledger["transactions"][tx].update(
                    state="completed", charged_or_reserved_cny=charge, usage=usage
                )
                write(self.path, self.ledger)
            return record
        except Exception as err:
            with self.mutex:
                self.ledger["transactions"][tx].update(
                    state="failed_or_unconfirmed", error=repr(err)
                )
                write(self.path, self.ledger)
            raise
        finally:
            with self.mutex:
                self.pending.discard(key)
                self.condition.notify_all()

    @staticmethod
    def audio_call(cfg, prompt, inp, audio):
        content = [
            dict(
                type="input_audio",
                input_audio=dict(
                    data="data:audio/wav;base64," + base64.b64encode(audio.read_bytes()).decode(),
                    format="wav",
                ),
            ),
            dict(type="text", text=json.dumps(inp, ensure_ascii=False)),
        ]
        body = dict(
            model=cfg["model"],
            messages=[dict(role="system", content=prompt), dict(role="user", content=content)],
            modalities=["text"],
            stream=True,
            stream_options=dict(include_usage=True),
            temperature=0,
            max_tokens=cfg["max_tokens"],
        )
        if cfg["model"] == "qwen3-omni-flash":
            body["enable_thinking"] = False
        endpoint = cfg["base_url"].rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + cfg["api_key"],
            },
        )
        text = ""
        usage = None
        finish = None
        chunks = []
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                for line in response:
                    value = line.decode().strip()
                    if not value.startswith("data:"):
                        continue
                    value = value[5:].strip()
                    if value == "[DONE]":
                        break
                    item = json.loads(value)
                    chunks.append(item)
                    if item.get("usage"):
                        usage = item["usage"]
                    for c in item.get("choices", []):
                        text += c.get("delta", {}).get("content") or ""
                        finish = c.get("finish_reason") or finish
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            raise RuntimeError("Audio API HTTP " + str(code)) from None
        assert finish == "stop", "Truncated audio judge JSON"
        return dict(text=text, usage=usage, finish_reason=finish, raw_stream=chunks)
