from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, ToolMessage

from .prompts import SYSTEM_PROMPT
from .tools import build_tools
from ..etl.vector_store import VectorStoreManager

import os

class Agent:
    """Clean, high-level wrapper around the LangGraph ReAct agent."""

    def __init__(
        self,
        llm_model: str = "qwen2.5:7b",
        temperature: float = 0.0,
        max_iterations: int = 5,
    ) -> None:
        self.llm_model = llm_model
        
        # Load vectorstore & tools
        manager = VectorStoreManager()
        self.vectorstore = manager.load()
        self.tools = build_tools(self.vectorstore)

        # Build LLM
        # Note: qwen2.5 natively supports tool calling in Ollama
        self.llm = ChatOllama(model=llm_model, temperature=temperature)

        # Create the LangGraph Agent directly using your SYSTEM_PROMPT string.
        # This replaces both the old agent creation and the AgentExecutor wrapper.
        self.executor = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT
        )

    def query(self, user_query: str) -> Dict[str, Any]:
        """
        Run the agent on a user query.
        Returns a dict with trace details and the final answer.
        """
        run_id = str(uuid.uuid4())
        start = time.time()
        steps: List[Dict[str, Any]] = []

        print(f"\n{'='*60}")
        print(f"[Agent] Query: {user_query}")
        print(f"[Agent] Run ID: {run_id}")
        print(f"{'='*60}\n")

        try:
            # LangGraph expects inputs as a list of messages
            result = self.executor.invoke({"messages": [("user", user_query)]}) # type: ignore
            
            # Extract the native message history to build your trace
            for msg in result["messages"]:
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    # The LLM decided to call a tool
                    for tool_call in msg.tool_calls:
                        steps.append({
                            "step_type": "tool_call",
                            "tool": tool_call["name"],
                            "tool_input": tool_call["args"],
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        })
                elif isinstance(msg, ToolMessage):
                    # The output from the tool
                    steps.append({
                        "step_type": "observation",
                        "tool_name": msg.name,
                        "observation": str(msg.content)[:2000], # trim for log brevity
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })

            # The final answer is just the content of the very last AIMessage
            answer = result["messages"][-1].content if result["messages"] else "No answer produced."

        except Exception as exc:
            answer = f"Agent execution error: {exc}"
            steps.append({"step_type": "error", "error": str(exc)})

        duration = round(time.time() - start, 2)

        trace = {
            "run_id": run_id,
            "query": user_query,
            "answer": answer,
            "steps": steps,
            "duration_seconds": duration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": self.llm_model,
        }

        print(f"\n[Agent] Completed in {duration}s")
        print(f"[Agent] Answer: {answer[:300]}…" if len(answer) > 300 else f"[Agent] Answer: {answer}")
        print(f"[Agent] Steps captured: {len(steps)}\n")

        return trace

    def save_trace(self, trace: Dict[str, Any], output_dir: str = "./logs") -> str:
        """Persist a trace as a JSON file and return the file path."""
        os.makedirs(output_dir, exist_ok=True)
        filename = os.path.join(output_dir, f"trace_{trace['run_id'][:8]}.json")
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2, ensure_ascii=False)
        print(f"[Tracer] Saved to {filename}")
        return filename