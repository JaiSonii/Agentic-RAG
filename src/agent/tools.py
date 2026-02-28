from __future__ import annotations

import math
import re
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import StructuredTool
from .models import *


def _format_doc(doc: Document, rank: int) -> str:
    m = doc.metadata
    header = (
        f"[Result {rank}] "
        f"Page: {m.get('page', '?')} | "
        f"Type: {m.get('type', '?')} | "
        f"Element Index: {m.get('element_index', '?')}"
    )
    return f"{header}\n{doc.page_content}"


def make_vector_search_tool(vectorstore: Chroma) -> StructuredTool:
    """Factory that binds the ChromaDB instance to the search tool."""

    def vector_db_search(
        query: str,
        k: int = 5,
        filter_type: Optional[str] = None,
    ) -> str:
        """
        Search the Cyber Ireland 2022 Report knowledge base.

        Returns the top-k semantically relevant chunks with page numbers
        and content type labels for citation purposes.
        """
        where_filter = {"type": filter_type} if filter_type else None
        results: List[Document] = vectorstore.similarity_search(
            query, k=k, filter=where_filter
        )

        if not results:
            return "No relevant documents found for this query."

        formatted = [_format_doc(doc, i + 1) for i, doc in enumerate(results)]
        return "\n\n---\n\n".join(formatted)

    return StructuredTool.from_function(
        func=vector_db_search,
        name="vector_db_search",
        description=(
            "Search the Cyber Ireland 2022 Report vector knowledge base. "
            "Use this tool to retrieve facts, statistics, table data, and "
            "image descriptions. Always include page numbers from results "
            "when citing sources. Set filter_type='table' when looking for "
            "numeric / tabular data."
        ),
        args_schema=VectorSearchInput,
    )


def make_page_retriever_tool(vectorstore: Chroma) -> StructuredTool:
    """Returns all chunks belonging to a specific page — useful for citations."""

    def get_full_page_content(page_number: int) -> str:
        """Retrieve every document chunk extracted from a given PDF page."""
        results = vectorstore.similarity_search(
            query="content",
            k=50,
            filter={"page": page_number}, #type: ignore
        )
        if not results:
            return f"No content found for page {page_number}."

        results.sort(key=lambda d: d.metadata.get("element_index", 0))
        formatted = [_format_doc(doc, i + 1) for i, doc in enumerate(results)]
        header = f"=== Full content of Page {page_number} ===\n"
        return header + "\n\n".join(formatted)

    return StructuredTool.from_function(
        func=get_full_page_content,
        name="get_full_page_content",
        description=(
            "Retrieve ALL chunks from a specific PDF page number. "
            "Use this tool to verify exact citations or when you need "
            "the complete context of a specific page."
        ),
        args_schema=PageContentInput,
    )


def _safe_eval(expression: str) -> float:
    """Evaluate a math expression using a restricted namespace."""
    safe_names = {
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "abs": abs,
        "round": round,
        "pow": pow,
        "pi": math.pi,
        "e": math.e,
    }
    # Strip anything that looks dangerous
    if re.search(r"(import|exec|eval|open|os|sys|__)", expression):
        raise ValueError(f"Unsafe expression rejected: {expression}")
    return float(eval(expression, {"__builtins__": {}}, safe_names))  # noqa: S307


def calculate_expression(expression: str) -> str:
    """
    Evaluate a safe mathematical expression and return the result.

    This is the primary tool for all numeric computations (percentages,
    growth rates, comparisons).  The LLM must never perform arithmetic
    mentally — always delegate to this tool.
    """
    try:
        result = _safe_eval(expression)
        return f"Result: {result} (expression: {expression})"
    except Exception as exc:
        return f"Calculation error: {exc} — expression was: {expression}"


def calculate_cagr(start_value: float, end_value: float, years: int) -> str:
    """
    Calculate Compound Annual Growth Rate (CAGR).

    Formula: CAGR = (end_value / start_value) ^ (1 / years) - 1
    Returns the result as a percentage.
    """
    if start_value <= 0 or end_value <= 0 or years <= 0:
        return "Error: all inputs must be positive numbers."
    try:
        cagr = (end_value / start_value) ** (1.0 / years) - 1
        return (
            f"CAGR = {cagr * 100:.4f}%\n"
            f"  start_value={start_value}, end_value={end_value}, years={years}\n"
            f"  Formula: ({end_value}/{start_value})^(1/{years}) - 1 = {cagr:.6f}"
        )
    except Exception as exc:
        return f"CAGR calculation error: {exc}"


CALCULATOR_TOOL = StructuredTool.from_function(
    func=calculate_expression,
    name="calculate",
    description=(
        "Evaluate a mathematical expression precisely. "
        "ALWAYS use this tool instead of computing numbers yourself. "
        "Supports: +, -, *, /, ** (power), sqrt(), log(), round(), abs(). "
        "Example inputs: '(7600/6500)**(1/8)-1' or '(45-38)/38*100'."
    ),
    args_schema=CalculateInput,
)

CAGR_TOOL = StructuredTool.from_function(
    func=calculate_cagr,
    name="calculate_cagr",
    description=(
        "Calculate the Compound Annual Growth Rate (CAGR) between two values "
        "over a number of years.  Use this tool for any forecasting or "
        "growth-rate questions."
    ),
    args_schema=CAGRInput,
)


def build_tools(vectorstore: Chroma) -> list:
    """Assemble the full tool list for the ReAct agent."""
    return [
        make_vector_search_tool(vectorstore),
        make_page_retriever_tool(vectorstore),
        CALCULATOR_TOOL,
        CAGR_TOOL,
    ]