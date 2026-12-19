from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from model import model

agent = create_deep_agent(
    model=model,
    backend=StateBackend(),
)
