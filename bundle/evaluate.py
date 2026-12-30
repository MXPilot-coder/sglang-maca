"""Run independent HTTP checks against the SGLang C500 deployment."""

from concurrent.futures import ThreadPoolExecutor
import json
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen


CHAT = "/v1/chat/completions"
PROMPTS = ("What is 2 + 2? Give a short answer.", "Name one fruit. Give a short answer.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(origin, route, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    return urlopen(Request(origin + route, data=data, headers=headers), timeout=60)


def chat_body(model, prompt):
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}}


def completion(origin, model, prompt):
    with request(origin, CHAT, chat_body(model, prompt)) as response:
        record = json.load(response)
    choice, = record["choices"]
    content, reason, usage = choice["message"]["content"], choice["finish_reason"], record["usage"]
    require(record["model"] == model and choice["message"]["role"] == "assistant", "Unexpected model or role")
    require(isinstance(content, str) and content.strip() and reason in ("stop", "length"), "Invalid completion")
    require(0 < usage["completion_tokens"] <= 32 and usage["prompt_tokens"] > 0 and
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "Invalid token accounting")
    return {"text": content, "finish_reason": reason, "usage": usage}


def stream(origin, model, expected):
    output, reasons, done = [], [], False
    with request(origin, CHAT, {**chat_body(model, PROMPTS[0]), "stream": True}) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Expected an SSE stream")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            frame = line[5:].strip()
            if frame == b"[DONE]":
                done = True
                break
            record = json.loads(frame)
            require(record["model"] == model, "Unexpected stream model")
            for choice in record["choices"]:
                delta = choice["delta"].get("content")
                if delta:
                    require(not reasons, "Stream produced text after finish")
                    output.append(delta)
                if choice["finish_reason"] is not None:
                    reasons.append(choice["finish_reason"])
    text = "".join(output)
    require(done and text == expected["text"] and reasons == [expected["finish_reason"]], "SSE differed from serial output")
    return {"text": text, "finish_reason": reasons[0], "done": done}


def evaluate(origin, model):
    checks = {}

    def record(name, probe, *args):
        try:
            checks[name] = {"passed": True, **probe(*args)}
        except (OSError, ValueError, TypeError, KeyError) as error:
            checks[name] = {"passed": False, "error": f"{type(error).__name__}: {error}"}
        return checks[name]

    def models():
        with request(origin, "/v1/models") as response:
            ids = [row["id"] for row in json.load(response)["data"]]
        require(ids == [model], "Unexpected advertised model")
        return {"model_ids": ids}

    def missing_model():
        try:
            with request(origin, "/v1/models/invalid-model"):
                raise ValueError("Unknown model succeeded")
        except HTTPError as error:
            with error:
                detail = json.load(error)["error"]
                require(error.code == 404 and detail["code"] == "model_not_found", "Expected structured model 404")
                return {"status": error.code, "code": detail["code"]}

    def metrics():
        with request(origin, "/metrics") as response:
            samples = [float(line.rsplit(maxsplit=1)[-1]) for line in response.read().decode().splitlines()
                       if line.startswith("sglang:generation_tokens_total{")]
        require(sum(samples) > 0, "No generated tokens reported")
        return {"generated_tokens": sum(samples)}

    def parallel(first, second):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda prompt: completion(origin, model, prompt), PROMPTS))
        expected = [first["text"], second["text"]]
        return {"passed": [row["text"] for row in results] == expected, "results": results, "serial_texts": expected}

    record("models", models)
    first = record("completion_first", completion, origin, model, PROMPTS[0])
    second = record("completion_second", completion, origin, model, PROMPTS[1])
    if first["passed"] and not re.search(r"(?<!\d)4(?!\d)|\bfour\b", first["text"], re.IGNORECASE):
        first.update(passed=False, error="Arithmetic output should include four")
    if first["passed"]:
        record("stream_consistency", stream, origin, model, first)
    if first["passed"] and second["passed"]:
        record("parallel_consistency", parallel, first, second)
    record("unknown_model", missing_model)
    record("engine_metrics", metrics)
    return checks
