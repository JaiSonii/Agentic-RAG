from fastapi import APIRouter, HTTPException
import os
from typing import Any, Dict
import json

router = APIRouter(prefix="/api", tags=["traces"])

@router.get("/traces", summary="List saved trace files")
async def list_traces() -> Dict[str, Any]:
    log_dir = "./logs"
    if not os.path.isdir(log_dir):
        return {"traces": []}
    files = sorted(
        f for f in os.listdir(log_dir) if f.endswith(".json")
    )
    return {"traces": files, "count": len(files)}


@router.get("/traces/{filename}", summary="Fetch a specific trace by filename")
async def get_trace(filename: str) -> Any:
    path = os.path.join("./logs", filename)
    if not os.path.isfile(path) or not filename.endswith(".json"):
        raise HTTPException(status_code=404, detail="Trace file not found.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)