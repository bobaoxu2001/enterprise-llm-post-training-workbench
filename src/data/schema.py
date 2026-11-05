"""Canonical schemas shared by data preparation, inference, and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Turn(BaseModel):
    speaker: Literal["customer", "agent", "action"]
    text: str = Field(min_length=1)
    intent: str | None = None
    action: str | None = None
    action_args: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("turn text cannot be blank")
        return value


class CleanDialogue(BaseModel):
    dialogue_id: str = Field(min_length=1)
    intent: str = Field(min_length=1)
    flow: str = Field(min_length=1)
    policy_context: str = ""
    slots: dict[str, Any] = Field(default_factory=dict)
    turns: list[Turn] = Field(min_length=2)
    source: str = "ABCD v1.1"
    source_split: str = "sample"

    model_config = ConfigDict(extra="forbid")


class StructuredResponse(BaseModel):
    intent: str = Field(min_length=1)
    slots: dict[str, Any] = Field(default_factory=dict)
    recommended_actions: list[str] = Field(default_factory=list)
    policy_rationale: str = Field(min_length=1)
    agent_response: str = Field(min_length=1)

    model_config = ConfigDict(extra="forbid")


class SFTExample(BaseModel):
    id: str
    prompt: str = Field(min_length=1)
    response: str = Field(min_length=1)
    messages: list[dict[str, str]]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("response")
    @classmethod
    def validate_response_json(cls, value: str) -> str:
        StructuredResponse.model_validate_json(value)
        return value


class PreferencePair(BaseModel):
    prompt: str = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    rejection_reason: str = Field(min_length=1)

    @field_validator("chosen")
    @classmethod
    def validate_chosen(cls, value: str) -> str:
        StructuredResponse.model_validate_json(value)
        return value

    @field_validator("rejected")
    @classmethod
    def validate_rejected(cls, value: str) -> str:
        StructuredResponse.model_validate_json(value)
        return value


class PredictionRequest(BaseModel):
    conversation: str = Field(min_length=1, max_length=50_000)
    policy_context: str = Field(default="", max_length=20_000)
    model_variant: Literal["baseline", "sft", "dpo"] = "baseline"


class PredictionResponse(StructuredResponse):
    latency_ms: float = Field(ge=0)


class FeedbackRequest(BaseModel):
    conversation: str
    model_variant: Literal["baseline", "sft", "dpo"]
    rating: int = Field(ge=1, le=5)
    corrected_response: StructuredResponse | None = None
    notes: str = Field(default="", max_length=5_000)


class EvaluateOneRequest(BaseModel):
    request: PredictionRequest
    reference: StructuredResponse
