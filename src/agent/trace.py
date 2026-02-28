import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from langchain_core.callbacks import BaseCallbackHandler



class StepTracer(BaseCallbackHandler):
    """Captures each ReAct step into a structured list for export."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []
        self._current_thought: Optional[str] = None
        self._step_start: float = time.time()

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self._step_start = time.time()
        step: Dict[str, Any] = {
            "step_type": "tool_call",
            "thought": self._current_thought,
            "tool": action.tool,
            "tool_input": action.tool_input,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.steps.append(step)

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        elapsed = round(time.time() - self._step_start, 3)
        if self.steps:
            self.steps[-1]["observation"] = output[:2000]  # trim for log brevity
            self.steps[-1]["elapsed_seconds"] = elapsed

    def on_agent_finish(self, finish: Any, **kwargs: Any) -> None:  # type: ignore[override]
        self.steps.append(
            {
                "step_type": "final_answer",
                "output": finish.return_values.get("output", ""),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        # Capture the LLM's raw reasoning text (the "Thought:" part)
        try:
            text = response.generations[0][0].text
            if "Thought:" in text:
                self._current_thought = text.split("Action:")[0].replace("Thought:", "").strip()
        except Exception:
            pass