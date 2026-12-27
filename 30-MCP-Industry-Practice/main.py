from fastmcp import FastMCP

# 1. Create the MCP server instance with a name
mcp = FastMCP("Simple MCP Server")


# 2. Register a single tool using the @mcp.tool decorator
#    Type hints and the docstring tell the LLM what arguments the tool expects and what it does.
@mcp.tool
def add(a: int, b: int) -> int:
    """Add two integers together and return the result."""
    return a + b


# 3. Start the MCP server (uses STDIO transport by default)
if __name__ == "__main__":
    mcp.run()
