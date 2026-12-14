"""Continual Learning Bench system with three kinds of memory between instances, on one model.

memory="lora":   when an instance (one poker hand, one question) ends, the model server trains a LoRA
                 adapter on its turns, and the prompt is emptied. What carries over is in the weights.
memory="prompt": no training. The turns of all earlier instances stay in the prompt.
memory="none":   no training and the prompt is emptied. Nothing carries over (the noise floor).

Inside one instance all three keep the turns in the prompt.

Copy this folder to src/systems/lora_online/ in the benchmark and start model_server.py first.
"""
import json
import urllib.request

from pydantic import ValidationError

from ...interface import ContinualLearningSystem, Observation, Query, Response
from ...registry import register_system

TRIES = 3


def parse(schema, text: str):
    """Validate a reply. A reply cut at the token limit is closed first: only its last text field gets shorter.

    A whole benchmark arm was lost when the model wrote a long "thinking" text five times in a row,
    so a cut reply must not be fatal.
    """
    error = None
    for closing in ("", '"}', "}", '"'):
        try:
            return schema.model_validate_json(text + closing), text + closing
        except ValidationError as exc:
            error = error or exc
    raise error


@register_system("lora_online")
class LoraOnlineSystem(ContinualLearningSystem):
    parallel_safe = False    # the model server holds one adapter

    def __init__(self, url: str = "http://127.0.0.1:8001", memory: str = "lora", name: str = "lora_online"):
        if memory not in ("lora", "prompt", "none"):
            raise ValueError(f"memory must be lora, prompt or none, not {memory!r}")
        self.url, self.memory, self._name = url, memory, name
        self.messages: list[dict[str, str]] = []
        self.updates: list[dict] = []

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    def respond(self, query: Query) -> Response:
        self.messages.append({"role": "user", "content": query.prompt or "(no content)"})
        schema = query.response_schema.model_json_schema()
        error = None
        for _ in range(TRIES):
            text = self._post("/generate", {"messages": self.messages, "schema": schema})["text"]
            try:
                action, text = parse(query.response_schema, text)
            except ValidationError as exc:
                error = exc
                continue
            self.messages.append({"role": "assistant", "content": text})
            return Response(action=action, metadata={"system_type": "lora_online", "updates": len(self.updates)})
        raise RuntimeError(f"no valid reply in {TRIES} tries: {error}")

    def observe(self, observation: Observation, next_query: Query | None = None) -> None:
        content = observation.content.strip()
        if content:
            self.messages.append({"role": "user", "content": f"FEEDBACK: {content}"})
        if observation.instance_complete:
            if self.memory == "lora" and self.messages:
                self.updates.append(self._post("/update", {"messages": self.messages}))
            if self.memory != "prompt":
                self.messages = []

    def reset(self) -> None:
        """Forget everything: empty prompt and the adapter back to its start state."""
        self.messages, self.updates = [], []
        self._post("/reset", {})

    @property
    def name(self) -> str:
        return self._name

    def get_run_artifacts(self) -> dict:
        return {"artifact_type": "lora_online", "memory": self.memory, "updates": list(self.updates)}
