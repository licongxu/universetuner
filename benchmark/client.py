"""Chat client for a local OpenAI-compatible server."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import time

import httpx
from openai import OpenAI


@dataclass(frozen=True)
class Generation:
    """One completion and the wall-clock cost of producing it."""

    content: str
    reasoning: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None
    seconds: float

    @property
    def tokens_per_s(self) -> float:
        """Completion tokens divided by request time, including prefill."""
        if self.seconds <= 0:
            return 0.0
        return self.completion_tokens / self.seconds

    @property
    def truncated(self) -> bool:
        """True when the server stopped because the context window was full."""
        return self.finish_reason == "length"


class InferenceClient:
    """Sends chat completions. This TPU stack rejects a per-request seed."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "gemma-4-E2B-it",
        system: str = "You are a helpful assistant.",
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        presence_penalty: float = 0.0,
        enable_thinking: bool = True,
        api_key: str = "not-needed",
        concurrency: int = 20,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        self.model = model
        self.system = system
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.enable_thinking = enable_thinking
        self.concurrency = concurrency
        self._http = httpx.Client(
            limits=httpx.Limits(
                max_connections=concurrency,
                max_keepalive_connections=concurrency,
            ),
            timeout=httpx.Timeout(1800.0, connect=10.0),
        )
        self._client = OpenAI(base_url=base_url, api_key=api_key, http_client=self._http)

    def complete(self, user: str, max_tokens: int | None = None) -> Generation:
        """Generate until the model stops.

        `max_tokens=None` leaves the length to the server: it stops on the
        model's end token, or when the prompt plus the reply fills the
        context window. A number is an optional shorter cap.
        """
        started = time.perf_counter()
        request: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "extra_body": {
                "top_k": self.top_k,
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            },
        }
        if max_tokens is not None:
            request["max_tokens"] = max_tokens
        response = self._client.chat.completions.create(**request)
        seconds = time.perf_counter() - started
        choice = response.choices[0]
        message = choice.message
        usage = response.usage
        return Generation(
            content=message.content or "",
            reasoning=getattr(message, "reasoning", None) or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
            seconds=seconds,
        )

    def complete_many(
        self,
        prompts: list[str],
        max_tokens: int | None = None,
        concurrency: int | None = None,
    ) -> tuple[list[Generation], float]:
        """Run prompts together. At most `concurrency` requests are in flight."""
        workers = self.concurrency if concurrency is None else concurrency
        if workers < 1:
            raise ValueError("concurrency must be at least 1")
        if workers > self.concurrency:
            raise ValueError(
                f"concurrency {workers} exceeds the client pool of {self.concurrency}"
            )
        started = time.perf_counter()
        ordered: list[Generation | None] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self.complete, prompt, max_tokens): index
                for index, prompt in enumerate(prompts)
            }
            for future in as_completed(futures):
                ordered[futures[future]] = future.result()
        generations = [item for item in ordered if item is not None]
        if len(generations) != len(prompts):
            raise RuntimeError("a parallel request finished without a result")
        return generations, time.perf_counter() - started
