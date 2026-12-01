"""Couche unique devant les modèles de langage : `generate_text` et `call_with_tools`.

Le reste du code ignore le fournisseur. Chaque conversation conserve ses messages
au format du fournisseur et ne fait qu'ajouter à la fin.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Turn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class Conversation(Protocol):
    def send_user(self, text: str) -> Turn: ...

    def send_results(self, results: list[ToolResult]) -> Turn: ...


class Provider(Protocol):
    name: str
    external: bool  # vrai si les données quittent le poste

    def call_with_tools(self, system: str, tools: list[ToolSpec]) -> Conversation: ...

    def generate_text(self, system: str, prompt: str) -> str: ...


class _Base:
    def generate_text(self, system: str, prompt: str) -> str:
        return self.call_with_tools(system, []).send_user(prompt).text


# --- Modèle local (Ollama) ------------------------------------------------------


class OllamaProvider(_Base):
    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://127.0.0.1:11434",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"ollama:{model}"
        self.model = model
        self.external = urlparse(base_url).hostname not in LOCAL_HOSTS
        # trust_env=False : un proxy du système ne doit pas voir un échange local.
        self.client = httpx.Client(
            base_url=base_url, timeout=600, transport=transport, trust_env=self.external
        )

    def call_with_tools(self, system: str, tools: list[ToolSpec]) -> "Conversation":
        return _OllamaConversation(self, system, tools)


class _OllamaConversation:
    def __init__(self, provider: OllamaProvider, system: str, tools: list[ToolSpec]) -> None:
        self.provider = provider
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema,
                },
            }
            for t in tools
        ]

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._complete()

    def send_results(self, results: list[ToolResult]) -> Turn:
        for result in results:
            self.messages.append(
                {"role": "tool", "tool_name": result.call.name, "content": result.content}
            )
        return self._complete()

    def _complete(self) -> Turn:
        payload = {
            "model": self.provider.model,
            "messages": self.messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
        if self.tools:
            payload["tools"] = self.tools
        try:
            response = self.provider.client.post("/api/chat", json=payload)
            response.raise_for_status()
            message = response.json()["message"]
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise LLMError(
                f"Ollama injoignable ou réponse invalide ({error}). Ollama est-il démarré ?"
            ) from error
        self.messages.append(message)
        calls = []
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {})
            arguments = function.get("arguments")
            calls.append(
                ToolCall(
                    id=f"call-{len(self.messages)}-{index}",
                    name=str(function.get("name", "")),
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
        return Turn(message.get("content") or "", calls)


# --- Claude (API Anthropic) -----------------------------------------------------


class AnthropicProvider(_Base):
    external = True

    def __init__(self, model: str = "claude-opus-5-5", client: Any = None) -> None:
        if client is None:
            import anthropic

            # Identifiants lus dans l'environnement ; aucune clé dans le code.
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.name = f"anthropic:{model}"

    def call_with_tools(self, system: str, tools: list[ToolSpec]) -> "Conversation":
        return _AnthropicConversation(self, system, tools)


class _AnthropicConversation:
    def __init__(self, provider: AnthropicProvider, system: str, tools: list[ToolSpec]) -> None:
        self.provider = provider
        self.system = system
        self.tools = [
            {"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools
        ]
        self.messages: list[dict] = []

    def send_user(self, text: str) -> Turn:
        self.messages.append({"role": "user", "content": text})
        return self._complete()

    def send_results(self, results: list[ToolResult]) -> Turn:
        # Tous les résultats d'un tour dans un seul message.
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call.id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            }
        )
        return self._complete()

    def _complete(self) -> Turn:
        import anthropic

        request: dict = {
            "model": self.provider.model,
            "max_tokens": 16000,
            "system": self.system,
            "messages": self.messages,
            "output_config": {"effort": "medium"},
            # Si un classificateur de sécurité refuse, l'API essaie un autre modèle.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if self.tools:
            request["tools"] = self.tools
        try:
            response = self.provider.client.beta.messages.create(**request)
        except anthropic.AuthenticationError as error:
            raise LLMError("identifiants Anthropic absents ou invalides") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"erreur de l'API Anthropic ({error.status_code})") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("API Anthropic injoignable") from error
        except TypeError as error:
            # Levée par le SDK quand aucun identifiant n'est configuré.
            raise LLMError("identifiants Anthropic non configurés") from error

        if response.stop_reason == "refusal":
            raise LLMError("le modèle a refusé de répondre à cette demande")
        if response.stop_reason == "max_tokens":
            raise LLMError("réponse tronquée : aucun outil n'a été exécuté")
        # Le contenu complet est renvoyé tel quel au tour suivant.
        self.messages.append({"role": "assistant", "content": response.content})
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [
            ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"
        ]
        return Turn(text, calls)


def create_provider(name: str, model: str | None = None) -> Provider:
    factories = {"ollama": OllamaProvider, "anthropic": AnthropicProvider}
    if name not in factories:
        raise ValueError(f"fournisseur inconnu : {name}")
    return factories[name](**({"model": model} if model else {}))
