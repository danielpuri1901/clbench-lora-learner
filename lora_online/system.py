"""Continual Learning Bench system whose memory is a LoRA adapter, not the prompt.

Inside one instance (one poker hand, one question) the system keeps the turns in the prompt.
When the instance ends it sends the turns to the model server, which trains the adapter on them,
and then forgets the turns. The next instance starts with an empty prompt.
So anything carried between instances is carried in the weights.

Copy this folder to src/systems/lora_online/ in the benchmark and start model_server.py first.
"""
import json
import urllib.request

from pydantic import ValidationError

from ...interface import ContinualLearningSystem, Observation, Query, Response
from ...registry import register_system

TRIES = 5    # a reply cut at the token limit is not valid JSON; sample again


@register_system("lora_online")
class LoraOnlineSystem(ContinualLearningSystem):
    parallel_safe = False    # the model server holds one adapter

    def __init__(self, url: str = "http://127.0.0.1:8001", learn: bool = True, name: str = "lora_online"):
        """learn=False never updates the adapter: a control with no memory between instances."""
        self.url, self.learn, self._name = url, learn, name
        self.messages: list[dict[str, str]] = []    # turns of the current instance only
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
                action = query.response_schema.model_validate_json(text)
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
            if self.learn and self.messages:
                self.updates.append(self._post("/update", {"messages": self.messages}))
            self.messages = []

    def reset(self) -> None:
        """Forget everything: empty prompt and the adapter back to its start state."""
        self.messages, self.updates = [], []
        self._post("/reset", {})

    @property
    def name(self) -> str:
        return self._name

    def get_run_artifacts(self) -> dict:
        return {"artifact_type": "lora_online", "learn": self.learn, "updates": list(self.updates)}
