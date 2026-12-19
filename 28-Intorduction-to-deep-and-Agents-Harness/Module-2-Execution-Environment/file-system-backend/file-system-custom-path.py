from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from model import model

agent = create_deep_agent(
    model=model,
    backend=FilesystemBackend(root_dir="/path/to/project", virtual_mode=True),
)
