from pydantic import BaseModel, Field
from typing import Optional

class VectorSearchInput(BaseModel):
    query: str = Field(
        ...,
        description="Natural-language query to search the document knowledge base.",
    )
    k: int = Field(
        default=5,
        description="Number of top-k results to retrieve (1-10).",
        ge=1,
        le=10,
    )
    filter_type: Optional[str] = Field(
        default=None,
        description=(
            "Optional metadata filter on 'type'. "
            "One of: 'text', 'table', 'image_description'."
        ),
    )


class PageContentInput(BaseModel):
    page_number: int = Field(
        ...,
        description="1-indexed page number to retrieve all chunks from.",
    )


class CalculateInput(BaseModel):
    expression: str = Field(
        ...,
        description=(
            "A safe mathematical expression to evaluate. "
            "Supports: +, -, *, /, **, sqrt(), log(), round(), abs(). "
            "Example: '(2030 - 2022)' or '((7600/6500)**(1/8) - 1) * 100'."
        ),
    )


class CAGRInput(BaseModel):
    start_value: float = Field(..., description="Baseline / starting value.")
    end_value: float = Field(..., description="Target / ending value.")
    years: int = Field(..., description="Number of years between start and end.")