"""Entry point for Resona MCP server."""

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
    logger.info("Resona MCP server starting")
    logger.info(f"Device: %s", os.environ.get("RESONA_DEVICE", "cuda:0"))
    logger.info(f"Model size: %s", os.environ.get("RESONA_MODEL_SIZE", "1.7B"))
    logger.info(f"Output dir: %s", os.environ.get("RESONA_OUTPUT_DIR", "./output"))
    asyncio.run(serve())


async def serve():
    from mcp.server.stdio import stdio_server
    from resona.server import app

    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


if __name__ == "__main__":
    main()
