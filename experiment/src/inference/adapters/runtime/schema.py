from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class PromptMessage:
    role: Role
    content: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PromptMessage":
        role = value.get("role")
        content = value.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Invalid prompt role: {role!r}")
        if not isinstance(content, str):
            raise ValueError("Prompt message content must be a string")
        return cls(role=role, content=content)

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Prompt:
    messages: list[PromptMessage]

    @classmethod
    def from_text(cls, text: str) -> "Prompt":
        return cls(messages=[PromptMessage(role="user", content=text)])

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Prompt":
        messages = value.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Prompt must contain a messages list")
        return cls(messages=[PromptMessage.from_dict(message) for message in messages])

    @classmethod
    def coerce(cls, value: "Prompt | str | dict[str, Any]") -> "Prompt":
        if isinstance(value, Prompt):
            return value
        if isinstance(value, str):
            return cls.from_text(value)
        if isinstance(value, dict):
            return cls.from_dict(value)
        raise TypeError(f"Unsupported prompt value: {type(value).__name__}")

    def to_messages(self) -> list[dict[str, str]]:
        return [message.to_dict() for message in self.messages]

    def to_dict(self) -> dict[str, Any]:
        return {"messages": self.to_messages()}


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 81920
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "GenerationConfig":
        if value is None:
            return cls()
        return cls(**value)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InferenceResult:
    text: str
    model_name: str
    model_path: str
    prompt: Prompt
    generation_config: GenerationConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "InferenceResult":
        return cls(
            text=value["text"],
            model_name=value["model_name"],
            model_path=value["model_path"],
            prompt=Prompt.from_dict(value["prompt"]),
            generation_config=GenerationConfig.from_dict(value["generation_config"]),
            metadata=value.get("metadata", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "prompt": self.prompt.to_dict(),
            "generation_config": self.generation_config.to_dict(),
            "metadata": self.metadata,
        }
