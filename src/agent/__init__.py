from .main import Agent
from typing import Optional

agent: Optional[Agent] = None

def get_agent() -> Agent:
    global agent
    if agent is None:
        agent = Agent()
    return agent