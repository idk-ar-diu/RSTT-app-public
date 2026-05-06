# RSTT App Public

RSTT is a speech-to-text project with desktop, web, upload, and API entry points.

This repository is meant to show the code structure and how the app is organized.
It is not packaged here as a polished, guaranteed one-click runtime.

## Preview

![RSTT App UI](assets/rstt-app-ui.png)

## What It Contains

- `src/rstt/core/`: transcription logic, audio helpers, segmentation, text cleanup, and model handling
- `src/rstt/desktop/`: desktop GUI application
- `src/rstt/web/`: web UI and FastAPI services
- `src/rstt/launchers/`: small entry points for starting each mode
- `tests/`: unit tests for core behavior and API shape

## Main Entry Points

- `RSTT_APP.py`: desktop launcher
- `web_main.py`: web launcher
- `upload_main.py`: upload-based web launcher
- `start_transcription_server.ps1`: diary API launcher
- `run.bat` / `run.vbs`: convenience launch wrappers

## Notes

- The repository is cleaned for public viewing.
- Generated files, cache folders, local shortcuts, and logs are excluded.
- Some launchers are local-use examples and may depend on your environment.

## Requirements

See `requirements.txt` for the Python dependencies used by the project.
