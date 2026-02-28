from src.agent import get_agent

from fastapi import APIRouter, HTTPException, status
from src.schema import QueryRequest, QueryResponse, StepSchema

router = APIRouter(prefix="/api", tags=["query"])


_agent = get_agent()

@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """
    Submit a natural-language query to the ReAct agent.
    """
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not yet initialised. Try again in a moment.",
        )

    trace = _agent.query(request.query)

    if request.save_trace:
        _agent.save_trace(trace, output_dir="./logs")

    steps = [
        StepSchema(
            step_type=s.get("step_type", "unknown"),
            thought=s.get("thought"),
            tool=s.get("tool"),
            tool_input=s.get("tool_input"),
            observation=s.get("observation"),
            elapsed_seconds=s.get("elapsed_seconds"),
            output=s.get("output"),
            timestamp=s.get("timestamp"),
        )
        for s in trace["steps"]
    ]

    return QueryResponse(
        run_id=trace["run_id"],
        query=trace["query"],
        answer=trace["answer"],
        steps=steps,
        duration_seconds=trace["duration_seconds"],
        timestamp=trace["timestamp"],
        model=trace["model"],
    )