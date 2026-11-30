from __future__ import annotations

import math
import threading
import time
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from workbench.config import get_settings
from workbench.models import ReplayMode

T = TypeVar("T", bound=BaseModel)


class ReplayMissError(Exception):
    status_code: int = 412

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class GatewayLLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        client_key: str | None = None,
        gen_model: str | None = None,
        embed_model: str | None = None,
        embed_dims: int = 768,
        min_interval_s: float = 0.0,
    ) -> None:
        settings = get_settings()
        self.base_url = base_url or settings.replay_cache_url
        self.client_key = client_key or settings.replay_client_key
        self.gen_model = gen_model or settings.gen_model
        self.embed_model = embed_model or settings.embed_model
        self.embed_dims = embed_dims
        # Spacing between generate calls to respect upstream RPM; 0 disables.
        self.min_interval_s = min_interval_s
        self._rate_lock = threading.Lock()
        self._next_slot = 0.0
        self._lock = threading.Lock()
        # Keep strong Client references: a GC'd genai.Client closes its httpx transport mid-call.
        self._clients: dict[ReplayMode, genai.Client] = {}

    def _client_for(self, replay_mode: ReplayMode) -> genai.Client:
        with self._lock:
            client = self._clients.get(replay_mode)
            if client is None:
                client = genai.Client(
                    api_key=self.client_key,
                    http_options=types.HttpOptions(
                        api_version="v1beta",
                        base_url=self.base_url,
                        headers={"x-replay-mode": replay_mode},
                    ),
                )
                self._clients[replay_mode] = client
            return client

    def _throttle(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait = self._next_slot - now
            if wait > 0:
                time.sleep(wait)
            self._next_slot = max(now, self._next_slot) + self.min_interval_s

    def generate_structured(
        self,
        prompt: str,
        *,
        system_instruction: str,
        response_schema: type[T],
        replay_mode: ReplayMode = "auto",
    ) -> T:
        if self.min_interval_s > 0 and replay_mode != "replay":
            self._throttle()  # cache hits are throttled too: the client cannot tell hit from miss
        client = self._client_for(replay_mode)
        cfg = types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            # Raw JSON Schema: the SDK converts extra="forbid" models to additional_properties, which v1beta rejects (400).
            response_json_schema=response_schema.model_json_schema(),
        )
        try:
            resp = client.models.generate_content(
                model=self.gen_model,
                contents=prompt,
                config=cfg,
            )
        except genai_errors.APIError as exc:
            if getattr(exc, "code", None) == 412:
                raise ReplayMissError(str(exc)) from exc
            raise

        if not resp.text:
            raise ValueError("Empty model response text for structured output")
        return response_schema.model_validate_json(resp.text)

    def embed_text(
        self,
        text: str,
        *,
        task_type: str = "RETRIEVAL_QUERY",
        replay_mode: ReplayMode = "auto",
    ) -> list[float]:
        client = self._client_for(replay_mode)
        cfg = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.embed_dims,
        )
        try:
            resp = client.models.embed_content(
                model=self.embed_model,
                contents=text,
                config=cfg,
            )
        except genai_errors.APIError as exc:
            if getattr(exc, "code", None) == 412:
                raise ReplayMissError(str(exc)) from exc
            raise

        if not resp.embeddings or resp.embeddings[0].values is None:
            raise ValueError("Missing embedding values in response")
        vals = [float(v) for v in resp.embeddings[0].values]
        # Truncated (<3072) embeddings are not unit length; normalize.
        norm = math.hypot(*vals)
        return [v / norm for v in vals] if norm > 0.0 else vals

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
