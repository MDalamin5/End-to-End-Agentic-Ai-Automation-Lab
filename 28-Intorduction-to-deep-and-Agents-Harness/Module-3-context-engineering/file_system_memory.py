from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.backends.filesystem import FilesystemBackend

from model import model

# --- Ensure memories/AGENTS.md exists (seed only on first run) ---
memory_dir = Path(__file__).parent / "memories"
memory_file = memory_dir / "AGENTS.md"

memory_dir.mkdir(exist_ok=True)
if not memory_file.exists():
    memory_file.write_text("""\
# Project Guidelines

## Code Style
- All functions must have type annotations
- Use f-strings for string formatting
- Maximum line length is 88 characters
- Use `pathlib.Path` for file operations, not `os.path`

## Workflow
- Run tests with: `uv run pytest`
- The CI pipeline runs on every push to `main`
- Open a draft PR early so reviewers can follow along
""")

# --- Agent ---
agent = create_deep_agent(
    model=model,
    name="Memory_Agent",
    backend=CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": FilesystemBackend(root_dir=str(memory_dir), virtual_mode=True)
        },
    ),
    memory=["/memories/AGENTS.md"],
    system_prompt="You are a helpful coding assistant for this project.",
)

# --- Question 1: should answer from memory ---
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What tool should I use for file paths in this project?"}]}
)
print("--- Question 1 ---")
print(result["messages"][-1].text)

# --- Question 2: agent writes to memory ---
result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "Remember: the team switched to ruff for linting. Update your memory."}]}
)
print("\n--- Question 2 ---")
print(result2["messages"][-1].text)

# --- Verify the real file on disk ---
print("\n--- AGENTS.md on disk ---")
print(memory_file.read_text())