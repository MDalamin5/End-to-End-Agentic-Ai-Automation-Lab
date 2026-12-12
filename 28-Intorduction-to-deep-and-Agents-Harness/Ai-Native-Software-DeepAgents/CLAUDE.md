# AI-native storefront

Learning project: keep code simple, explain the why in plain words.

Python is the repo-root venv. Use the absolute path; the relative one prints a `sys.prefix` warning:
`PY=/home/md-al-amin/My-Projects/End-to-End-Agentic-Ai-Automation-Lab/.venv/bin/python`

From `apps/`:
- Tests: `$PY -m pytest -q`
- Server (port 8000, reads `.env`): `$PY -c "from dotenv import load_dotenv; load_dotenv(); from src.server import main; main()"`.
  Live chats write to `apps/store.db`: copy it first.
- See a page: `$PY screenshot.py /shop out.png [--mobile]` (server running), then read the PNG.

Pointers:
- Specs: `specs/README.md`. Terms: `GLOSSARY.md`. UI decisions: `storefront/DESIGN.md`.
- Making the shop more realistic: `storefront/REALISM.md`.
