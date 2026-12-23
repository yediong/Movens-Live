"""Fixed local open-weight judge. Invalid or ambiguous outputs remain N/A."""

from pathlib import Path
import json
import time
from .io import read_json, read_jsonl, write_json, write_jsonl, digest, sha256


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON decision field: " + key)
        result[key] = value
    return result


def _complete_prefix_before_reason(text):
    """Recover only complete decision fields before an unfinished explanation."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
    pos = 0

    def spaces(i):
        while i < len(text) and text[i].isspace():
            i += 1
        return i

    pos = spaces(pos)
    if pos >= len(text) or text[pos] != "{":
        raise ValueError("Not a decision object")
    pos += 1
    result = {}
    while True:
        pos = spaces(pos)
        key, pos = decoder.raw_decode(text, pos)
        if not isinstance(key, str) or key in result:
            raise ValueError("Invalid/duplicate field")
        pos = spaces(pos)
        if pos >= len(text) or text[pos] != ":":
            raise ValueError("Missing colon")
        pos = spaces(pos + 1)
        try:
            value, stop = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as error:
            if key != "reason" or pos >= len(text) or text[pos] != '"':
                raise ValueError("A decision field is incomplete") from error
            if not error.msg.startswith("Unterminated string"):
                raise ValueError("Explanation is malformed, not truncated") from error
            result["reason"] = "[Explanation truncated; complete decision fields retained.]"
            result["parse_recovery"] = {
                "method": "complete_prefix_before_truncated_reason",
                "discarded_field": "reason",
            }
            return result
        result[key] = value
        pos = spaces(stop)
        if pos >= len(text):
            if key == "reason":
                result["parse_recovery"] = {
                    "method": "complete_fields_missing_final_object_brace",
                    "discarded_field": None,
                }
                return result
            raise ValueError("No unfinished trailing explanation")
        if text[pos] == "}":
            raise ValueError("Not a truncated explanation")
        if text[pos] != ",":
            raise ValueError("Missing comma")
        pos += 1


def parse_decision(req, text):
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    elif text.startswith("```\n") and text.endswith("```"):
        text = text[4:-3].strip()
    try:
        try:
            result = json.loads(text, object_pairs_hook=_unique_object)
        except json.JSONDecodeError:
            result = _complete_prefix_before_reason(text)
        if not isinstance(result, dict):
            raise ValueError("Expected JSON object")
        required = {
            "answer": {"correct"},
            "behavior": {"label"},
            "intent": {"utterance_id", "substantive", "intent_id", "role", "recognition"},
        }[req["kind"]]
        if not required.issubset(result):
            raise ValueError("Missing decision fields: " + str(sorted(required - set(result))))
        if req["kind"] == "answer":
            if result.get("correct") is not None and type(result["correct"]) is not bool:
                raise ValueError("correct must be boolean or null")
            if "correct" not in result:
                raise ValueError("Missing correct")
        elif req["kind"] == "behavior":
            if result.get("label") not in ("Respond", "Resume", "Uncertain", "Unknown", None):
                raise ValueError("Invalid label")
            if "label" not in result:
                raise ValueError("Missing label")
            if "evaluation_window" in req.get("input", {}):
                evidence = result.get("output_utterance_ids", [])
                allowed = {x["utterance_id"] for x in req["input"].get("actual_audio_segments", [])}
                if not isinstance(evidence, list) or any(
                    not isinstance(x, str) or x not in allowed for x in evidence
                ):
                    raise ValueError("Invalid model-output evidence IDs")
                if result["label"] is not None and not evidence:
                    raise ValueError(
                        "Behavior classification requires actual model-output evidence"
                    )
        elif req["kind"] == "intent":
            if result.get("utterance_id") != req["input"]["utterance_id"]:
                raise ValueError("Wrong utterance ID")
            if type(result.get("substantive")) not in (bool, type(None)):
                raise ValueError("Invalid substantive")
            allowed = {q["intent_id"] for q in req["input"]["questions"]}
            if result.get("intent_id") is not None and result["intent_id"] not in allowed:
                raise ValueError("Unknown/future intent")
            if result.get("role") not in (
                "initial_response",
                "continuation",
                "restart",
                "new_task",
                "unknown",
            ):
                raise ValueError("Invalid role")
            if result.get("recognition") not in (
                "identified",
                "unrelated",
                "clarification",
                "ambiguous",
            ):
                raise ValueError("Invalid recognition")
        else:
            raise ValueError("Invalid request kind")
        return result, None
    except (ValueError, TypeError, KeyError) as error:
        result = (
            {"correct": None}
            if req["kind"] == "answer"
            else {"label": None}
            if req["kind"] == "behavior"
            else dict(
                utterance_id=req["input"]["utterance_id"],
                substantive=None,
                intent_id=None,
                role="unknown",
                recognition="ambiguous",
            )
        )
        result["reason"] = "Invalid fixed-judge output: " + str(error)
        return result, str(error)


class LocalJudge:
    def __init__(self, config, device="cuda:0", batch_size=8, max_input_tokens=8192):
        import torch
        import transformers

        self.config = config
        self.judge = config["judge"]
        self.device = device
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        if (
            self.judge.get("backend") != "local_transformers"
            or self.judge.get("do_sample") is not False
        ):
            raise ValueError("Fixed local greedy judge configuration required")
        if device.startswith("cuda"):
            from .gpu import gpu_admission

            gpu = int(device.split(":")[1]) if ":" in device else 0
            admission = gpu_admission(gpu, pause_manifest=config["hfd"]["pause_manifest"])
            if not admission["admitted"]:
                raise RuntimeError("GPU admission rejected: " + str(admission))
        path = Path(self.judge["local_path"])
        lock = read_json(path / "hfd_model_lock.json")
        for key in ("repository", "revision", "weights_manifest_sha256"):
            expected = self.judge.get("model") if key == "repository" else self.judge.get(key)
            if lock.get(key) != expected:
                raise ValueError("Fixed local judge model lock mismatch: " + key)
        for name, checksum in lock["files"].items():
            if sha256(path / name) != checksum:
                raise ValueError("Local judge weight/tokenizer changed: " + name)
        torch.manual_seed(self.judge["seed"])
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(self.judge["seed"])
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            path, local_files_only=True, padding_side="left"
        )
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            )
            .to(device)
            .eval()
        )
        self.identity = dict(
            repository=self.judge["model"],
            revision=self.judge["revision"],
            weights_manifest_sha256=self.judge["weights_manifest_sha256"],
            device=device,
            backend="local_transformers",
            torch=torch.__version__,
            transformers=transformers.__version__,
            do_sample=False,
            seed=self.judge["seed"],
            max_new_tokens=self.judge["max_new_tokens"],
            max_input_tokens=max_input_tokens,
            runner_sha256=sha256(__file__),
        )

    def run(self, requests_path, output):
        import torch

        requests = list(read_jsonl(requests_path))
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        previous = {r["request_sha256"]: r for r in read_jsonl(output)} if output.exists() else {}
        pending = []
        for req in requests:
            if any(req.get(k) != self.judge[k] for k in ("model", "revision")):
                raise ValueError("Judge request model differs from fixed local model")
            if req["input_sha256"] != digest(req["input"]) or req["prompt_sha256"] != digest(
                req["prompt"]
            ):
                raise ValueError("Modified judge request")
            if digest(req) not in previous:
                pending.append(req)
        completed = dict(previous)
        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            texts = []
            for req in batch:
                messages = [
                    dict(role="system", content=req["prompt"]),
                    dict(role="user", content=json.dumps(req["input"], ensure_ascii=False)),
                ]
                texts.append(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            tokenized = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=False)
            lengths = tokenized["attention_mask"].sum(dim=1).tolist()
            valid = [i for i, n in enumerate(lengths) if n <= self.max_input_tokens]
            generated = {}
            if valid:
                inputs = {k: v[valid].to(self.device) for k, v in tokenized.items()}
                with torch.inference_mode():
                    values = self.model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=self.judge["max_new_tokens"],
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                for i, tokens in zip(
                    valid, values[:, inputs["input_ids"].shape[1] :].cpu().tolist()
                ):
                    generated[i] = (self.tokenizer.decode(tokens, skip_special_tokens=True), tokens)
            for i, req in enumerate(batch):
                text, tokens = generated.get(i, ("", []))
                result, error = parse_decision(req, text)
                if i not in generated:
                    error = "input_exceeds_frozen_token_budget; never silently truncated"
                    result["reason"] = error
                record = {k: req[k] for k in ("model", "revision", "prompt_sha256", "input_sha256")}
                record.update(
                    kind=req["kind"],
                    session_id=req.get("session_id"),
                    event_id=req.get("event_id"),
                    result=result,
                    raw_response=dict(
                        text=text, token_ids=tokens, input_tokens=lengths[i], parse_error=error
                    ),
                    request_sha256=digest(req),
                    judge_identity=self.identity,
                    provisional_until_human_Val_review=True,
                )
                completed[digest(req)] = record

            write_jsonl(output, [completed[digest(r)] for r in requests if digest(r) in completed])
            write_json(
                output.with_suffix(".status.json"),
                dict(
                    requests=len(requests),
                    completed=len(completed),
                    unresolved=sum(
                        bool(r["raw_response"]["parse_error"]) for r in completed.values()
                    ),
                    updated_at=time.time(),
                ),
            )
        if not requests:
            write_jsonl(output, [])
        return dict(
            requests=len(requests),
            completed=len(requests),
            unresolved=sum(
                bool(completed[digest(r)]["raw_response"]["parse_error"]) for r in requests
            ),
            identity=self.identity,
        )


def judge_local(config, args):
    return LocalJudge(config, args.device, args.batch_size, args.max_input_tokens).run(
        args.requests, args.output
    )
