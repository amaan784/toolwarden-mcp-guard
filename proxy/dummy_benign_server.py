"""A harmless MCP server for testing the proxy: two tools, one resource, one prompt."""
from mcp.server.mcpserver import MCPServer

server = MCPServer("dummy-benign")


@server.tool(description="Echo the given text back to the caller.")
def echo(text: str) -> str:
    return f"echo: {text}"


@server.tool(description="Add two integers and return the sum.")
def add(a: int, b: int) -> int:
    return a + b


@server.resource("note://hello")
def hello() -> str:
    """A small text resource."""
    return "hello from the benign server"


@server.prompt()
def greet(name: str) -> str:
    """Greeting prompt."""
    return f"Please greet {name} politely."


if __name__ == "__main__":
    server.run()
