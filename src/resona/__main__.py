"""Entry point for Resona MCP server."""

import argparse
import asyncio
import os
import sys
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("resona")


def main():
    parser = argparse.ArgumentParser(description="Resona MCP server")
    parser.add_argument("--sse", action="store_true", help="Run as SSE HTTP server instead of stdio")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=9090, help="Port to bind (default: 9090)")
    args = parser.parse_args()

    logger.info("Resona MCP server starting")
    logger.info(f"Device: %s", os.environ.get("RESONA_DEVICE", "cuda:0"))
    logger.info(f"Model size: %s", os.environ.get("RESONA_MODEL_SIZE", "1.7B"))
    logger.info(f"Output dir: %s", os.environ.get("RESONA_OUTPUT_DIR", "./output"))

    if args.sse:
        logger.info(f"SSE server on %s:%d", args.host, args.port)
        asyncio.run(serve_sse(args.host, args.port))
    else:
        asyncio.run(serve())


async def serve():
    from mcp.server.stdio import stdio_server
    from resona.server import app

    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


async def serve_sse(host: str, port: int):
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Route, Mount
    from starlette.responses import Response
    import uvicorn
    from resona.server import app

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
            await app.run(streams[0], streams[1], app.create_initialization_options())
        return Response()

    starlette_app = Starlette(routes=[
        Route("/sse", endpoint=handle_sse, methods=["GET"]),
        Mount("/messages/", app=sse.handle_post_message),
    ])
    config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    main()
