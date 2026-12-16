from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class InvalidStepLimitError(ValueError):
    pass


class RunStatus(str, Enum):
    COMPLETED = "completed"
    LIMIT_REACHED = "limit_reached"


@dataclass(frozen=True)
class UserMessage:
    content: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class AssistantMessage:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class EvidenceChunk:
    chunk_id: str
    content: str


@dataclass(frozen=True)
class SearchEvidence:
    query: str
    chunks: tuple[EvidenceChunk, ...]


@dataclass(frozen=True)
class ToolResultMessage:
    tool_call_id: str
    name: str
    evidence: SearchEvidence | None
    error: str | None


@dataclass(frozen=True)
class EvidenceTrace:
    query: str
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalRunResult:
    status: RunStatus
    answer: str | None
    evidence: tuple[EvidenceTrace, ...]
    messages: tuple[Any, ...]
    model_steps: int
