"""Entry point for Resona MCP server and CLI."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from typing import Optional

logger = logging.getLogger("resona")

_LEGACY_SERVER_FLAGS = ("--sse", "--host", "--port")


def _configure_server_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _is_legacy_server_invocation(args: list[str]) -> bool:
    if not args:
        return True
    first = args[0]
    return first in _LEGACY_SERVER_FLAGS or first.startswith(("--host=", "--port="))


def main(argv: Optional[list[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if _is_legacy_server_invocation(args):
        parser = argparse.ArgumentParser(description="Resona MCP server")
        parser.add_argument(
            "--sse", action="store_true", help="Run as SSE HTTP server instead of stdio"
        )
        parser.add_argument(
            "--host",
            default=os.environ.get("RESONA_HOST", "127.0.0.1"),
            help="Host to bind (default: 127.0.0.1)",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=int(os.environ.get("RESONA_PORT", "9090")),
            help="Port to bind (default: 9090)",
        )
        parsed = parser.parse_args(args)

        _configure_server_logging()
        logger.info("Resona MCP server starting")
        logger.info("Device: %s", os.environ.get("RESONA_DEVICE", "cuda:0"))
        logger.info("Model size: %s", os.environ.get("RESONA_MODEL_SIZE", "1.7B"))
        logger.info("Output dir: %s", os.environ.get("RESONA_OUTPUT_DIR", "./output"))

        if parsed.sse:
            logger.info("SSE server on %s:%d", parsed.host, parsed.port)
            asyncio.run(serve_sse(parsed.host, parsed.port))
        else:
            asyncio.run(serve())
        return

    from resona.cli import main as cli_main

    cli_main(args)


async def serve() -> None:
    from mcp.server.stdio import stdio_server
    from resona.server import create_mcp_server

    mcp_app = create_mcp_server()
    async with stdio_server() as (read, write):
        await mcp_app.run(read, write, mcp_app.create_initialization_options())


async def serve_sse(host: str, port: int) -> None:
    import uvicorn
    from resona.http_api import create_http_app

    starlette_app = create_http_app()
    config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    main()
