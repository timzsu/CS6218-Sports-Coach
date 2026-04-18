import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .tracing import trace_event


class LLMConfigurationError(RuntimeError):
    pass


def _strip_quotes(value: str) -> str:
    out = value.strip()
    if len(out) >= 2 and ((out[0] == '"' and out[-1] == '"') or (out[0] == "'" and out[-1] == "'")):
        return out[1:-1]
    return out


def _parse_simple_yaml(path: Path) -> dict:
    data: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = _strip_quotes(value)
        data[key] = value
    return data


def _load_config_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except Exception:
        return _parse_simple_yaml(path)

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise LLMConfigurationError(f"YAML config must be a mapping object: {path}")
    return loaded


class ExternalLLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: int = 60, chat_path: str = "/chat/completions"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.chat_path = chat_path if chat_path.startswith("/") else f"/{chat_path}"

    @classmethod
    def from_env(cls) -> "ExternalLLMClient":
        from tennis_coach.paths import LLM_CONFIG_YAML
        default_config = LLM_CONFIG_YAML
        config_path = Path(os.getenv("AGENT_LLM_CONFIG", str(default_config))).expanduser()

        config = {}
        if config_path.exists():
            config = _load_config_yaml(config_path)

        base_url = os.getenv("AGENT_LLM_BASE_URL", str(config.get("base_url", ""))).strip()
        api_key = os.getenv("AGENT_LLM_API_KEY", str(config.get("api_key", ""))).strip()
        model = os.getenv("AGENT_LLM_MODEL", str(config.get("model", ""))).strip()
        chat_path = os.getenv("AGENT_LLM_CHAT_PATH", str(config.get("chat_path", "/chat/completions"))).strip()

        if not base_url or not api_key or not model:
            raise LLMConfigurationError(
                "Missing LLM config. Provide YAML at AGENT_LLM_CONFIG (or src/.llm_config.yaml) "
                "or set AGENT_LLM_BASE_URL, AGENT_LLM_API_KEY, AGENT_LLM_MODEL."
            )

        timeout_default = str(config.get("timeout_s", "60"))
        timeout_s = int(os.getenv("AGENT_LLM_TIMEOUT_S", timeout_default))
        return cls(base_url=base_url, api_key=api_key, model=model, timeout_s=timeout_s, chat_path=chat_path)

    def _chat_completion(self, messages: list[dict], temperature: float = 0.0) -> str:
        url = f"{self.base_url}{self.chat_path}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        started = time.perf_counter()
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            trace_event(
                "llm_call",
                "chat_completion",
                input_data={"url": url, "model": self.model, "messages": messages, "temperature": temperature},
                ok=False,
                error=f"HTTPError {exc.code}: {detail}",
                duration_ms=int((time.perf_counter() - started) * 1000),
                metadata={"status_code": exc.code},
            )
            raise RuntimeError(f"LLM HTTPError: {exc.code} {detail}") from exc
        except urllib.error.URLError as exc:
            trace_event(
                "llm_call",
                "chat_completion",
                input_data={"url": url, "model": self.model, "messages": messages, "temperature": temperature},
                ok=False,
                error=f"URLError: {exc}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            raise RuntimeError(f"LLM URLError: {exc}") from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        trace_event(
            "llm_call",
            "chat_completion",
            input_data={"url": url, "model": self.model, "messages": messages, "temperature": temperature},
            output_data={"raw_response": raw},
            ok=True,
            duration_ms=elapsed_ms,
        )
        data = json.loads(raw)
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _extract_json(text: str) -> dict:
        stripped = text.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            raise ValueError(f"Could not parse JSON from LLM output: {text}")
        return json.loads(match.group(0))

    def ask_for_json(self, system_prompt: str, user_prompt: str) -> dict:
        content = self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        return self._extract_json(content)

    def ask_for_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        ).strip()

    def call_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_choice: str = "auto",
        temperature: float = 0.0,
    ) -> dict:
        """Send *messages* plus *tools* schemas to the LLM using function calling.

        Returns the full message dict from ``choices[0].message``, which may contain:
          - ``"content"``: str or None
          - ``"tool_calls"``: list of ``{id, type, function: {name, arguments}}`` dicts,
            where ``arguments`` is a JSON-encoded string.
        """
        url = f"{self.base_url}{self.chat_path}"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        started = time.perf_counter()
        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            trace_event(
                "llm_call",
                "call_with_tools",
                input_data={"url": url, "model": self.model, "messages": messages, "tools": tools},
                ok=False,
                error=f"HTTPError {exc.code}: {detail}",
                duration_ms=int((time.perf_counter() - started) * 1000),
                metadata={"status_code": exc.code},
            )
            raise RuntimeError(f"LLM HTTPError: {exc.code} {detail}") from exc
        except urllib.error.URLError as exc:
            trace_event(
                "llm_call",
                "call_with_tools",
                input_data={"url": url, "model": self.model, "messages": messages, "tools": tools},
                ok=False,
                error=f"URLError: {exc}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            raise RuntimeError(f"LLM URLError: {exc}") from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        data = json.loads(raw)
        message = data["choices"][0]["message"]
        trace_event(
            "llm_call",
            "call_with_tools",
            input_data={"url": url, "model": self.model, "messages": messages, "tools": tools},
            output_data={"message": message},
            ok=True,
            duration_ms=elapsed_ms,
        )
        return message
