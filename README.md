# Frejun voice intake

[![Python](https://img.shields.io/badge/python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.x-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

A FastAPI service for a phone-based patient intake / copilot flow: telephony media streams, speech-to-text, and an LLM-backed conversation.

## Overview

`app.py` exposes HTTP routes for the call flow, patient lookup, copilot suggestions, and a WebSocket at `/media-stream` for audio. Speech-to-text uses Sarvam. Dialogue uses Anthropic via Microsoft Foundry (`AsyncAnthropicFoundry`). Patient records are loaded from a local JSON file that is **not** committed (`patients.json` is gitignored). `test_screen.html` is a static agent screen for manual checks; `stream_wav.py` and `patient_context.py` support audio and patient lookup.

This is a prototype for engineering and education only.

## Features

- `GET /` — serves `test_screen.html`
- `POST /call-flow`, `POST /call-status` — telephony call hooks (via teler `CallFlow`)
- `GET /events/{call_id}` — SSE stream for the agent screen
- `POST /assist`, `POST /assist/stop` — copilot suggestions
- `POST /patient`, `GET /patient/{call_id}`, `POST /precall` — attach a patient record or precall PDF
- `GET /transcript/{call_id}` — finished transcript lines
- WebSocket `/media-stream` for telephony audio
- Sarvam STT (`SARVAM_API_KEY` is required)
- Anthropic Foundry LLM

## Tech stack

Python, FastAPI, websockets, `python-dotenv`, the Anthropic Foundry client, and [teler](https://pypi.org/project/teler/). There is no `requirements.txt`; install the imports used by `app.py`.

## Project structure

```
.
├── app.py
├── patient_context.py
├── stream_wav.py
├── test_screen.html
└── patients.json            # not committed; supply your own
```

## Setup

**Prerequisites:** Python 3, a Sarvam API key, and Anthropic Foundry credentials.

```bash
git clone https://github.com/puneetgani/frejun.git
cd frejun
python -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn websockets python-dotenv anthropic teler
```

Create a `.env` (do not commit it):

```bash
SARVAM_API_KEY=your_sarvam_api_key_here
SARVAM_LANGUAGE_CODE=auto

ANTHROPIC_FOUNDRY_API_KEY=your_foundry_api_key_here
ANTHROPIC_FOUNDRY_RESOURCE=your_foundry_resource_here
ANTHROPIC_FOUNDRY_AI_MODEL=claude-sonnet-5

# Public hostname without a scheme, for example an ngrok host:
PUBLIC_HOST=localhost:8000
PATIENTS_FILE=patients.json
```

`PUBLIC_HOST` defaults to `localhost:8000`. Patient PDFs and `patients.json` are not in the repo; add a local file if you want lookup to return records.

## Usage

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `test_screen.html` (or `GET /`) for a manual UI check. Point a telephony webhook at the call-flow and `/media-stream` routes when you test a real call.

## Data & models

`patients.json`, patient PDFs, and any recordings are **not** included. No model weights are shipped. You provide API keys and local patient data.

## Disclaimer

This project is for education and engineering experiments only. It is **not** a medical device and is **not for clinical use**. It must not be used as a real clinical intake system without appropriate review, security, and clinical oversight.


Created by [Puneet Gani](https://github.com/puneetgani).
