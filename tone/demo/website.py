"""Module contain simple website implementation for demo purposes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tone.pipeline import StreamingCTCPipeline
from tone.project import VERSION

# Import OpenAI compatibility components
from pydantic import BaseModel
from fastapi import File, Form, HTTPException, UploadFile
from typing import Dict, Any
import tempfile
from tone.demo.read_audio import read_audio

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_BYTES_PER_SAMPLE = 2


@dataclass
class Settings:
    """Global website settings.

    Can be modified using environment variables.
    """

    cors_allow_all: bool = False
    load_from_folder: Path | None = field(default_factory=lambda: os.getenv("LOAD_FROM_FOLDER", None))


class SingletonPipeline:
    """Singleton object to store a single ASR pipeline."""

    pipeline: StreamingCTCPipeline | None = None

    def __new__(cls) -> None:
        """Ensure the class is never created."""
        raise RuntimeError("This is class is a singleton!")

    @classmethod
    def init(cls, settings: Settings) -> None:
        """Initialize singleton object using settings."""
        if settings.load_from_folder is None:
            cls.pipeline = StreamingCTCPipeline.from_hugging_face()
        else:
            cls.pipeline = StreamingCTCPipeline.from_local(settings.load_from_folder)

    @classmethod
    def process_chunk(
        cls,
        audio_chunk: StreamingCTCPipeline.InputType,
        state: StreamingCTCPipeline.StateType | None = None,
        *,
        is_last: bool = False,
    ) -> tuple[StreamingCTCPipeline.OutputType, StreamingCTCPipeline.StateType]:
        """Process audio chunk using ASR pipeline.

        See `StreamingCTCPipeline.forward` for more info.
        """
        if cls.pipeline is None:
            raise RuntimeError("Pipeline is not initialized")
        return cls.pipeline.forward(audio_chunk, state, is_last=is_last)


# Original websocket router
router = APIRouter()

# OpenAI API compatible models
class Usage(BaseModel):
    """Token usage information."""
    
    input_token_details: Dict[str, int]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    type: str = "tokens"


class TranscriptionResult(BaseModel):
    """Transcription result with usage info."""
    
    text: str
    usage: Usage


class OpenAICompatibleResponse(BaseModel):
    """OpenAI API compatible response format."""
    
    text: str
    files: list = []
    json_data: list[Dict[str, TranscriptionResult]]
    
    class Config:
        # Allow using 'json' as field name in serialization
        fields = {'json_data': 'json'}


# OpenAI API compatible router
openai_router = APIRouter()


def estimate_audio_tokens(audio_samples: int, sample_rate: int = 8000) -> int:
    """Estimate audio tokens based on duration (rough approximation)."""
    duration_seconds = audio_samples / sample_rate
    # Rough estimate: ~75 tokens per second (similar to OpenAI's approach)
    return int(duration_seconds * 75)


def estimate_output_tokens(text: str) -> int:
    """Estimate output tokens based on text length."""
    # Rough estimate: ~4 characters per token for Russian text
    return max(1, len(text) // 4)


async def process_audio_file_streaming(audio_data: npt.NDArray[np.int32]) -> str:
    """Process audio file using the streaming pipeline."""
    # Add padding as required by StreamingCTCPipeline
    padded_audio = np.pad(audio_data, (StreamingCTCPipeline.PADDING, StreamingCTCPipeline.PADDING))
    
    # Process in chunks
    chunk_size = StreamingCTCPipeline.CHUNK_SIZE
    state = None
    all_phrases = []
    
    for i in range(0, len(padded_audio), chunk_size):
        chunk = padded_audio[i:i + chunk_size]
        
        # Pad chunk if necessary
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        
        # Check if this is the last chunk
        is_last = (i + chunk_size >= len(padded_audio))
        
        output, state = SingletonPipeline.process_chunk(chunk, state, is_last=is_last)
        all_phrases.extend(output)
    
    # Combine all phrases into single text
    return " ".join(phrase.text for phrase in all_phrases)


@openai_router.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form("T-One"),  # Accept model param but ignore (we only have one model)
    language: str = Form(None),      # Accept language param but ignore (Russian only)
    prompt: str = Form(None),        # Accept prompt param but ignore
    response_format: str = Form("json"),  # Accept format param
    temperature: float = Form(0.0),  # Accept temperature param but ignore
) -> OpenAICompatibleResponse:
    """
    OpenAI API compatible transcription endpoint.
    
    Transcribes audio file and returns result in OpenAI format.
    """
    try:
        # Read uploaded file
        file_content = await file.read()
        
        # Save to temporary file and process
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            # Use the existing read_audio function
            audio_data = read_audio(temp_file_path)
            
            # Process audio using streaming pipeline
            transcribed_text = await process_audio_file_streaming(audio_data)
            
            # Calculate token usage estimates
            audio_tokens = estimate_audio_tokens(len(audio_data))
            output_tokens = estimate_output_tokens(transcribed_text)
            total_tokens = audio_tokens + output_tokens
            
            # Create usage object
            usage = Usage(
                input_token_details={
                    "audio_tokens": audio_tokens,
                    "text_tokens": 0
                },
                input_tokens=audio_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens
            )
            
            # Create result object
            result = TranscriptionResult(
                text=transcribed_text,
                usage=usage
            )
            
            # Create OpenAI compatible response
            response = OpenAICompatibleResponse(
                text=transcribed_text,
                files=[],
                json_data=[{"result": result.dict()}]
            )
            
            return response
            
        finally:
            # Clean up temp file
            import os
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@openai_router.get("/v1/models")
async def list_models():
    """List available models (OpenAI API compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": "T-One",
                "object": "model",
                "created": 1677610602,
                "owned_by": "voicekit-team",
                "permission": [],
                "root": "T-One",
                "parent": None,
            }
        ]
    }


# Original websocket endpoint
async def get_chunk_stream(ws: WebSocket) -> AsyncIterator[tuple[npt.NDArray[np.int16], bool]]:
    """Get audio chunks from websocket and return them as async iterator."""
    audio_data = bytearray()
    # See description of PADDING in StreamingCTCPipeline
    audio_data.extend(np.zeros((StreamingCTCPipeline.PADDING,), dtype=np.int16).tobytes())

    is_last = False
    while True:
        await ws.send_json({"event": "ready"})
        recv_bytes = await ws.receive_bytes()
        if len(recv_bytes) == 0:  # Last chunk of audio
            is_last = True
            audio_data.extend(np.zeros((StreamingCTCPipeline.PADDING,), dtype=np.int16).tobytes())
            fill_chunk_size = -(len(audio_data) // _BYTES_PER_SAMPLE) % StreamingCTCPipeline.CHUNK_SIZE
            audio_data.extend(np.zeros((fill_chunk_size,), dtype=np.int16).tobytes())
        else:
            audio_data.extend(recv_bytes)

        while len(audio_data) >= StreamingCTCPipeline.CHUNK_SIZE * _BYTES_PER_SAMPLE:
            chunk = np.frombuffer(audio_data[: StreamingCTCPipeline.CHUNK_SIZE * _BYTES_PER_SAMPLE], dtype=np.int16)
            del audio_data[: StreamingCTCPipeline.CHUNK_SIZE * _BYTES_PER_SAMPLE]
            yield chunk, is_last and (len(audio_data) == 0)

        if len(recv_bytes) == 0:
            return


@router.websocket("/ws")
async def websocket_stt(ws: WebSocket) -> None:
    """Websocket endpoint for streaming audio processing."""
    await ws.accept()
    try:
        state: StreamingCTCPipeline.StateType | None = None
        async for audio_chunk, is_last in get_chunk_stream(ws):
            output, state = SingletonPipeline.process_chunk(audio_chunk.astype(np.int32), state, is_last=is_last)
            for phrase in output:
                await ws.send_json(
                    {
                        "event": "transcript",
                        "phrase": {"text": phrase.text, "start_time": phrase.start_time, "end_time": phrase.end_time},
                    },
                )
    except WebSocketDisconnect:
        pass


def get_application() -> FastAPI:
    """Build and return FastAPI application."""
    app = FastAPI(title="T-one Streaming ASR", version=VERSION, docs_url=None, redoc_url=None)
    settings = Settings()
    if settings.cors_allow_all:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.add_event_handler("startup", lambda: SingletonPipeline.init(settings))

    # Include both original and OpenAI compatible routers
    app.include_router(router, prefix="/api")
    app.include_router(openai_router)  # OpenAI endpoints at root level
    
    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="Main website page")
    return app


app = get_application()