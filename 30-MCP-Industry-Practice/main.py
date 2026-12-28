from server import ServerSettings, create_server

# Load configuration from environment variables (see .env.example)
settings = ServerSettings.from_env()

# Build the FastMCP server instance (used by `fastmcp` CLI and direct execution)
mcp = create_server(settings)

# Expose the ASGI app for production servers (e.g. `uvicorn main:app --host 0.0.0.0 --port 8000`)
app = mcp.http_app(path=settings.path)


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=settings.host,
        port=settings.port,
        path=settings.path,
    )
