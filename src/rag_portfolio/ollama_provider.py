from __future__ import annotations

import json
from contextlib import closing
from http.client import HTTPConnection, HTTPException

from .generation import GenerationError


class OllamaProvider:
    """Send a single request to a local Ollama server."""

    model = "qwen3:4b"

    def generate(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"num_predict": 600},
        }).encode("utf-8")

        try:
            # A direct connection ignores proxy settings and does not follow redirects.
            with closing(HTTPConnection("127.0.0.1", 11434, timeout=120)) as connection:
                connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
                with connection.getresponse() as response:
                    if response.status != 200:
                        raise GenerationError(
                            "The local Ollama request failed. Check that Ollama is running and qwen3:4b is available."
                        )
                    payload = json.loads(response.read())
        except (OSError, HTTPException) as error:
            raise GenerationError("The local Ollama request failed. Check the Ollama server.") from error
        except ValueError as error:
            raise GenerationError("The local Ollama server returned an invalid response.") from error

        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise GenerationError("The local Ollama response contained no text output.")
        return content.strip()
