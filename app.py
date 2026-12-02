import asyncio
import json
import logging
import os
from collections import defaultdict
from typing import Optional
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pathlib import Path
import websockets
from anthropic import AsyncAnthropicFoundry
from dotenv import load_dotenv
from teler import CallFlow

load_dotenv()

from patient_context import get_patient_context, get_patient_name, pdf_to_text  # noqa: E402

logger = logging.getLogger("uvicorn.error")

app = FastAPI()
# Reads ANTHROPIC_FOUNDRY_API_KEY and ANTHROPIC_FOUNDRY_RESOURCE from the environment.
llm = AsyncAnthropicFoundry()
LLM_MODEL = os.environ.get("ANTHROPIC_FOUNDRY_AI_MODEL", "claude-sonnet-5")
SARVAM_API_KEY = os.environ["SARVAM_API_KEY"]
SARVAM_LANGUAGE = os.environ.get("SARVAM_LANGUAGE_CODE", "auto")
# Public tunnel hostname without scheme, e.g. abcd-1234.ngrok-free.app
PUBLIC_HOST = os.environ.get("PUBLIC_HOST", "localhost:8000")
DEFAULT_CHANNEL = "default"

# Maps call_id -> list of SSE queues for connected agent screens
call_subscribers: dict[str, list[asyncio.Queue]] = defaultdict(list)


# Finished transcript lines per call (the default channel mirrors the latest call).
transcripts: dict[str, list[str]] = defaultdict(list)
# Lines already suggested, so the next one continues instead of repeating the opening.
suggested: dict[str, list[str]] = defaultdict(list)
# Only one copilot answer streams at a time; a new request replaces the old one.
assist_task: Optional[asyncio.Task] = None


# call_id -> patient record plus the precall PDF text uploaded for this call.
patients: dict[str, dict] = {}


def _compose(record: dict) -> str:
    parts = []
    if record.get("patient_text"):
        parts.append(record["patient_text"])
    if record.get("precall_text"):
        parts.append(
            "Precall notes from %s. Deliver this call to the patient, in the order "
            "written in these notes. Use this document only.\n%s"
            % (record.get("precall_name") or "the uploaded PDF", record["precall_text"])
        )
    return "\n\n".join(parts)


def _store(call_id: str, record: dict) -> dict:
    record["context"] = _compose(record)
    patients[call_id] = record
    if call_id != DEFAULT_CHANNEL:
        patients[DEFAULT_CHANNEL] = record
    return record


def inject_patient_context(call_id: str, patient_id: str) -> Optional[dict]:
    """Load the patient. Keeps a precall PDF already uploaded for this call."""
    patient_text = get_patient_context(patient_id)
    if patient_text is None:
        return None
    existing = patients.get(call_id) or {}
    return _store(call_id, {
        "patient_id": patient_id,
        "name": get_patient_name(patient_id),
        "patient_text": patient_text,
        "precall_name": existing.get("precall_name", ""),
        "precall_text": existing.get("precall_text", ""),
    })


def attach_precall(call_id: str, filename: str, text: str) -> dict:
    """Add the uploaded call sheet. Keeps a patient already loaded for this call."""
    clear_suggestions(call_id)
    existing = patients.get(call_id) or {}
    return _store(call_id, {
        "patient_id": existing.get("patient_id", ""),
        "name": existing.get("name", ""),
        "patient_text": existing.get("patient_text", ""),
        "precall_name": filename,
        "precall_text": text,
    })


def clear_patient_context(call_id: str) -> None:
    patients.pop(call_id, None)
    patients.pop(DEFAULT_CHANNEL, None)
    clear_suggestions(call_id)


def current_patient(call_id: str) -> Optional[dict]:
    return patients.get(call_id) or patients.get(DEFAULT_CHANNEL)


def remember_suggestion(call_id: str, text: str) -> None:
    suggested[call_id].append(text)
    if call_id != DEFAULT_CHANNEL:
        suggested[DEFAULT_CHANNEL].append(text)


def clear_suggestions(call_id: str) -> None:
    suggested.pop(call_id, None)
    suggested.pop(DEFAULT_CHANNEL, None)


def add_transcript_line(call_id: str, line: str) -> None:
    transcripts[call_id].append(line)
    if call_id != DEFAULT_CHANNEL:
        transcripts[DEFAULT_CHANNEL].append(line)


async def broadcast(call_id: str, event_type: str, data: str, **extra):
    payload = f"event: {event_type}\ndata: {json.dumps({'text': data, **extra})}\n\n"
    # Every call is mirrored to the default channel so a test screen sees all calls.
    channels = {call_id, DEFAULT_CHANNEL}
    for channel in channels:
        for q in call_subscribers.get(channel, []):
            await q.put(payload)


@app.get("/")
async def test_screen():
    return FileResponse(Path(__file__).parent / "test_screen.html")


# 1. FreJun Call Flow Webhook: tells Teler to stream audio to your WebSocket
@app.post("/call-flow")
async def call_flow():
    return CallFlow.stream(
        ws_url=f"wss://{PUBLIC_HOST}/media-stream",
        sample_rate="8k",  # "8k" or "16k"
    )


@app.post("/call-status")
async def call_status(request: Request):
    body = await request.body()
    try:
        logger.info("Call status: %s", json.loads(body))
    except ValueError:
        logger.info("Call status (raw): %s", body.decode(errors="replace"))
    return {"ok": True}


# 2. SSE Endpoint: Agent's browser subscribes here for live AI suggestions
@app.get("/events/{call_id}")
async def agent_events(call_id: str):
    queue: asyncio.Queue = asyncio.Queue()
    call_subscribers[call_id].append(queue)

    async def event_generator():
        try:
            while True:
                msg = await queue.get()
                yield msg
        finally:
            call_subscribers[call_id].remove(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# 3. LLM Streaming Helper
COPILOT_SYSTEM = (
    "You are a real-time copilot for a care manager on a live phone call with a patient, "
    "helping them deliver that call's precall notes and answer the patient's questions. "
    "You see the call transcript so far; lines starting with 'Caller' are what was said on "
    "the call. When precall notes are loaded, deliver that agenda in order and use its "
    "wording. Skip a step once the transcript shows it was covered. If the patient asks "
    "something, answer from these notes, then return to the next step. Never mix in another "
    "call's script. Ground every answer in this context, and never "
    "invent medical facts that are not in it; if the context does not cover something, say "
    "what to check. Do not diagnose or change medications or doses: for clinical decisions, "
    "point to the patient's physician. If the patient describes urgent symptoms (for example "
    "chest pain, trouble breathing, fainting or signs of a stroke), tell the care manager to "
    "advise emergency care right away. Be concise and plain. No preamble, no markdown headings."
)


def build_system_prompt(call_id: str) -> str:
    patient = current_patient(call_id)
    if not patient:
        return COPILOT_SYSTEM + "\n\nNo patient context is loaded for this call."
    return (
        f"{COPILOT_SYSTEM}\n\n"
        "Patient context (confidential; use it only to help the care manager):\n"
        f"{patient['context']}"
    )

# mode -> (label shown in the chat, instruction, max_tokens)
ASSIST_MODES: dict[str, tuple[str, str, int]] = {
    "assist": (
        "Assist",
        "Name the next precall step that is not yet covered and what the care manager should "
        "do with it. If no precall notes are loaded, say what the patient needs and the best "
        "next step. Two or three short sentences.",
        300,
    ),
    "say": (
        "What should I say?",
        "Write only the next thing the care manager should say, in first person. If precall "
        "notes are loaded, continue from the first part that is not already in the transcript "
        "or in the lines already suggested. Never repeat a line already suggested. If the "
        "patient just spoke, answer them briefly, then give the next new part. Stop there. "
        "Output only the words to say, with no quotation marks.",
        320,
    ),
    "followups": (
        "Follow-up questions",
        "Suggest three short follow-up questions the care manager could ask the patient. "
        "One per line, each starting with '- '.",
        250,
    ),
    "recap": (
        "Recap",
        "Recap the call so far in at most four short bullet points, each starting with '- '.",
        300,
    ),
}


async def run_assist(call_id: str, mode: str, question: str = "", auto: bool = False) -> None:
    if mode == "ask":
        label, instruction, max_tokens = (
            question,
            f"The care manager asks: {question}\n"
            "Answer briefly using the patient context and the call transcript.",
            400,
        )
    else:
        label, instruction, max_tokens = ASSIST_MODES[mode]

    # Keep recent turns only, so answers stay fast.
    lines = transcripts[call_id][-30:]
    transcript = "\n".join(lines) if lines else "(No one has spoken yet.)"
    already = suggested.get(call_id) or []
    if mode == "say" and already:
        instruction += (
            "\n\nAlready suggested. Do not say any of this again:\n"
            + "\n".join(already[-6:])
        )
    # Auto-suggestions stream in on their own; the prompt bubble is only for requests the agent made.
    await broadcast(call_id, "assist_start", "" if auto else label, mode=mode)
    cancelled = False
    spoken: list[str] = []
    try:
        async with llm.messages.stream(
            model=LLM_MODEL,
            max_tokens=max_tokens,
            system=build_system_prompt(call_id),
            messages=[
                {
                    "role": "user",
                    "content": f"Live call transcript:\n{transcript}\n\n{instruction}",
                }
            ],
        ) as stream:
            async for delta in stream.text_stream:
                spoken.append(delta)
                await broadcast(call_id, "assist_token", delta)
    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception:
        logger.exception("Copilot request failed")
        await broadcast(call_id, "assist_error", "Couldn't get a suggestion. Try again.")
    else:
        if mode == "say":
            text = "".join(spoken).strip()
            if text:
                remember_suggestion(call_id, text)
    finally:
        await broadcast(call_id, "assist_end", "", cancelled=cancelled)


async def run_after(
    prev: Optional[asyncio.Task], call_id: str, mode: str, question: str, auto: bool
):
    # Let the replaced answer finish closing so its assist_end can't land after our assist_start.
    if prev and not prev.done():
        prev.cancel()
        await asyncio.wait([prev])
    await run_assist(call_id, mode, question, auto)


def start_assist(call_id: str, mode: str, question: str = "", auto: bool = False) -> None:
    global assist_task
    assist_task = asyncio.create_task(run_after(assist_task, call_id, mode, question, auto))


@app.post("/assist")
async def assist(request: Request):
    body = await request.json()
    mode = body.get("mode", "ask")
    question = (body.get("question") or "").strip()
    call_id = body.get("call_id") or DEFAULT_CHANNEL
    if mode != "ask" and mode not in ASSIST_MODES:
        return JSONResponse({"error": "unknown mode"}, status_code=400)
    if mode == "ask" and not question:
        return JSONResponse({"error": "question is required"}, status_code=400)
    start_assist(call_id, mode, question[:500])
    return {"ok": True}


@app.post("/assist/stop")
async def assist_stop():
    if assist_task and not assist_task.done():
        assist_task.cancel()
    return {"ok": True}


@app.post("/patient")
async def set_patient(request: Request):
    """Body: {"patient_id": "P1001", "call_id": optional}. An empty patient_id clears it."""
    body = await request.json()
    call_id = body.get("call_id") or DEFAULT_CHANNEL
    patient_id = (body.get("patient_id") or "").strip()
    if not patient_id:
        clear_patient_context(call_id)
        await broadcast(call_id, "patient", "", patient_id="", precall_name="")
        return {"ok": True, "patient": None}
    record = inject_patient_context(call_id, patient_id)
    if record is None:
        return JSONResponse({"error": "patient not found"}, status_code=404)
    await broadcast(
        call_id,
        "patient",
        record["name"],
        patient_id=patient_id,
        precall_name=record.get("precall_name") or "",
    )
    return {"ok": True, "patient": _patient_view(record)}


@app.post("/precall")
async def upload_precall(
    file: UploadFile = File(...),
    call_id: str = Form(DEFAULT_CHANNEL),
):
    """The frontend sends this call's precall PDF. Its text is added to the context."""
    name = file.filename or "precall.pdf"
    if not name.lower().endswith(".pdf"):
        return JSONResponse({"error": "a PDF file is required"}, status_code=400)
    data = await file.read()
    if not data:
        return JSONResponse({"error": "the PDF is empty"}, status_code=400)
    if len(data) > 8_000_000:
        return JSONResponse({"error": "the PDF is larger than 8 MB"}, status_code=400)
    try:
        text = pdf_to_text(data)
    except Exception:
        logger.exception("Could not read precall PDF")
        return JSONResponse({"error": "could not read that PDF"}, status_code=400)
    if not text:
        return JSONResponse({"error": "that PDF has no text"}, status_code=400)
    record = attach_precall(call_id, name, text)
    await broadcast(call_id, "precall", name, precall_name=name)
    return {"ok": True, "precall_name": name, "patient": _patient_view(record)}


@app.get("/patient/{call_id}")
async def get_patient(call_id: str):
    patient = current_patient(call_id)
    if not patient:
        return {"patient": None}
    return {"patient": _patient_view(patient)}


def _patient_view(record: dict) -> dict:
    return {
        "patient_id": record["patient_id"],
        "name": record["name"],
        "precall_name": record.get("precall_name") or "",
    }


@app.get("/transcript/{call_id}")
async def get_transcript(call_id: str):
    return {"lines": transcripts.get(call_id, [])}


def sarvam_ws_url() -> str:
    # FreJun CallFlow is 8 kHz linear16 mono. language_code is required.
    query = urlencode(
        {
            "language_code": SARVAM_LANGUAGE,
            "model": "saaras:v4",
            "stream_type": "balanced",
            "mode": "transcribe",
            "endpointing": "vad",
            "encoding": "linear16",
            "sample_rate": "8000",
            "silence_duration_ms": "500",
        }
    )
    return f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{query}"


# 4. FreJun Teler WebSocket -> Sarvam STT -> LLM
@app.websocket("/media-stream")
async def media_stream(ws: WebSocket):
    await ws.accept()
    call_id = DEFAULT_CHANNEL
    # A new call starts a fresh transcript on the default channel.
    transcripts[DEFAULT_CHANNEL].clear()
    clear_suggestions(DEFAULT_CHANNEL)

    stt_headers = {"Api-Subscription-Key": SARVAM_API_KEY}

    async with websockets.connect(sarvam_ws_url(), additional_headers=stt_headers) as stt_ws:

        async def receive_from_frejun():
            nonlocal call_id
            seen_types: set[str] = set()
            try:
                while True:
                    msg = json.loads(await ws.receive_text())
                    msg_type = msg.get("type")
                    data = msg.get("data") or {}

                    if msg_type == "audio":
                        payload = data.get("audio_b64")
                        if not payload:
                            continue
                        # Sarvam expects the PCM16 chunk as base64 inside JSON.
                        await stt_ws.send(
                            json.dumps({"event": "audio_input", "audio": payload})
                        )
                    elif msg_type == "stop":
                        break
                    elif msg_type not in seen_types:
                        seen_types.add(msg_type)
                        call_id = data.get("call_id") or msg.get("call_id") or call_id
                        logger.info("Teler stream message type=%s: %s", msg_type, str(msg)[:500])
            except WebSocketDisconnect:
                pass
            finally:
                try:
                    await stt_ws.send(json.dumps({"event": "end"}))
                except Exception:
                    logger.debug("Sarvam socket already closed", exc_info=True)

        async def receive_from_sarvam():
            async for raw_msg in stt_ws:
                res = json.loads(raw_msg)
                event = res.get("event")

                if event == "session.begin":
                    logger.info("Sarvam session %s", res.get("request_id"))
                elif event == "transcript.partial":
                    text = (res.get("text") or "").strip()
                    if text:
                        await broadcast(call_id, "transcript_partial", text)
                elif event == "transcript.final":
                    text = (res.get("text") or "").strip()
                    if not text:
                        continue
                    language = res.get("language")
                    label = f"Caller [{language}]" if language else "Caller"
                    line = f"{label}: {text}"
                    await broadcast(call_id, "transcript", line)
                    add_transcript_line(call_id, line)
                    start_assist(call_id, "say", auto=True)
                elif event == "error":
                    logger.error(
                        "Sarvam STT %s: %s", res.get("code"), res.get("message")
                    )
                    if res.get("is_fatal"):
                        break
                elif event == "session.end":
                    logger.info(
                        "Sarvam session ended request_id=%s utterances=%s",
                        res.get("request_id"),
                        res.get("total_utterances"),
                    )
                    break

        await asyncio.gather(receive_from_frejun(), receive_from_sarvam())