"""Stream a local 8 kHz mono 16-bit WAV to /media-stream, mimicking a Teler call.

Teler sends audio as {"type": "audio", "data": {"audio_b64": "..."}}.

Make a test file on macOS:
    say -o sample.wav --data-format=LEI16@8000 "Hi, your price is too high for us."
Convert an existing recording:
    afconvert -f WAVE -d LEI16@8000 -c 1 input.m4a sample.wav

Usage:
    python3 stream_wav.py sample.wav [ws://localhost:8000/media-stream]
"""
import asyncio
import base64
import json
import sys
import wave

import websockets

CHUNK_MS = 20


async def main(path: str, url: str) -> None:
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (8000, 1, 2):
            sys.exit("WAV must be 8000 Hz, mono, 16-bit PCM (see docstring to convert).")
        frames_per_chunk = 8000 * CHUNK_MS // 1000
        chunks = []
        while data := wav.readframes(frames_per_chunk):
            chunks.append(data)

    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "start", "data": {"call_id": "default"}}))
        for chunk in chunks:
            payload = base64.b64encode(chunk).decode()
            await ws.send(json.dumps({"type": "audio", "data": {"audio_b64": payload}}))
            await asyncio.sleep(CHUNK_MS / 1000)  # real-time pacing
        await ws.send(json.dumps({"type": "stop"}))
        print(f"Sent {len(chunks) * CHUNK_MS / 1000:.1f}s of audio. Watch http://localhost:8000/")
        await asyncio.sleep(3)  # let the server finish the final transcript


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ws://localhost:8000/media-stream"))
