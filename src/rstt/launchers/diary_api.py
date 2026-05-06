from __future__ import annotations

import argparse
import asyncio
import contextlib
import time

import uvicorn

from rstt.core.config import APP_DEFAULTS
from rstt.web.diary_api import create_app


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001


async def monitor_idle_shutdown(server: uvicorn.Server, app, idle_seconds: int) -> None:
    while not server.should_exit:
        await asyncio.sleep(1)
        if app.state.active_requests > 0:
            continue
        if not app.state.has_processed_request:
            continue
        idle_for = time.monotonic() - app.state.last_activity_at
        if idle_for >= idle_seconds:
            server.should_exit = True


async def serve(args) -> None:
    app = create_app(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        task=args.task,
        beam_size=args.beam_size,
        temperature=args.temperature,
        initial_prompt=args.initial_prompt,
        mic_gain=args.mic_gain,
        idle_shutdown_seconds=args.idle_shutdown_seconds,
    )
    app.state.last_activity_at = time.monotonic()

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        reload=False,
        log_level=args.log_level,
    )
    server = uvicorn.Server(config)
    monitor_task = asyncio.create_task(monitor_idle_shutdown(server, app, args.idle_shutdown_seconds))
    try:
        await server.serve()
    finally:
        monitor_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the RSTT diary transcription API.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=str(APP_DEFAULTS["model"]))
    parser.add_argument("--device", default=str(APP_DEFAULTS["device"]))
    parser.add_argument("--compute-type", default=str(APP_DEFAULTS["compute_type"]))
    parser.add_argument("--language", default=str(APP_DEFAULTS["language"]))
    parser.add_argument("--task", default=str(APP_DEFAULTS["task"]))
    parser.add_argument("--beam-size", type=int, default=int(APP_DEFAULTS["beam_size"]))
    parser.add_argument("--temperature", type=float, default=float(APP_DEFAULTS["temperature"]))
    parser.add_argument("--initial-prompt", default=str(APP_DEFAULTS["initial_prompt"]))
    parser.add_argument("--mic-gain", type=float, default=float(APP_DEFAULTS["mic_gain"]))
    parser.add_argument("--idle-shutdown-seconds", type=int, default=20)
    parser.add_argument("--log-level", default="info")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    print(f"Diary transcription API starting on http://{args.host}:{args.port}")
    print(f"Idle shutdown after {args.idle_shutdown_seconds}s once requests stop")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
