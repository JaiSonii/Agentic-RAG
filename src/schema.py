from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=5,
        description="Natural-language question to ask the agent.",
        examples=[
            "What is the total number of jobs reported, and where exactly is this stated?",
            "Compare the concentration of Pure-Play firms in the South-West against the National Average.",
            "What CAGR is required to hit the 2030 job target from the 2022 baseline?",
        ],
    )
    save_trace: bool = Field(
        default=True,
        description="If true, the full execution trace is saved to ./logs/ as JSON.",
    )


class StepSchema(BaseModel):
    step_type: str
    thought: Optional[str] = None
    tool: Optional[str] = None
    tool_input: Optional[Any] = None
    observation: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    output: Optional[str] = None          # populated on final_answer steps
    timestamp: Optional[str] = None


class QueryResponse(BaseModel):
    run_id: str = Field(..., description="Unique UUID for this agent run.")
    query: str
    answer: str = Field(..., description="Final answer produced by the agent.")
    steps: List[StepSchema] = Field(
        default_factory=list,
        description="Full ReAct trace: thought → tool call → observation → answer.",
    )
    duration_seconds: float
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp of the run.")
    model: str = Field(..., description="Ollama model used for this run.")