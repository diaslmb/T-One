"""Module contain simple website implementation for demo purposes with GPU support."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Union
import logging

import numpy as np
import numpy.typing as npt
import torch
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tone.pipeline import StreamingCTCPipeline
from tone.project import VERSION

# Import OpenAI compatibility components
from pydantic import BaseModel
from fastapi import File, Form, HTTPException, UploadFile
import tempfile
from tone.demo.read_audio import read_audio

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

_BYTES_PER_SAMPLE = 2


@dataclass
class Settings:
    """Global website settings.

    Can be modified using environment variables.
    """

    cors_allow_all: bool = False
    load_from_folder: Path | None = field(default_factory=lambda: os.getenv("LOAD_FROM_FOLDER", None))
    
    # GPU-related settings
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    use_gpu: bool = field(default_factory=lambda: os.getenv("USE_GPU", "true").lower() == "true")
    decoder_type: str = field(default_factory=lambda: os.getenv("DECODER_TYPE", "beam_search"))


class SingletonPipeline:
    """Singleton object to store a single ASR pipeline with GPU support."""

    pipeline: StreamingCTCPipeline | None = None

    def __new__(cls) -> None:
        """Ensure the class is never created."""
        raise RuntimeError("This is class is a singleton!")

    @classmethod
    def init(cls, settings: Settings) -> None:
        """Initialize singleton object using settings with GPU support."""
        from tone.decoder import DecoderType
        
        # Determine device
        if settings.device == "auto":
            if torch.cuda.is_available() and settings.use_gpu:
                device = "cuda"
                logger.info(f"CUDA available with {torch.cuda.device_count()} GPU(s)")
                logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
            else:
                device = "cpu"
                logger.info("Using CPU (CUDA not available or GPU disabled)")
        else:
            device = settings.device
            
        # Check if specified device is available
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(f"CUDA device {device} requested but CUDA not available, falling back to CPU")
            device = "cpu"
            settings.use_gpu = False
        
        # Determine decoder type
        if settings.decoder_type.lower() == "greedy":
            decoder_type = DecoderType.GREEDY
        else:
            decoder_type = DecoderType.BEAM_SEARCH
        
        # Initialize pipeline
        try:
            if settings.load_from_folder is None:
                cls.pipeline = StreamingCTCPipeline.from_hugging_face(
                    decoder_type=decoder_type,
                    device=device,
                    use_gpu=settings.use_gpu
                )
            else:
                cls.pipeline = StreamingCTCPipeline.from_local(
                    settings.load_from_folder,
                    decoder_type=decoder_type,
                    device=device,
                    use_gpu=settings.use_gpu
                )
            
            # Log device info
            device_info = cls.pipeline.get_device_info()
            logger.info(f"Pipeline initialized with device info: {device_info}")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise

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
        
        try:
            return cls.pipeline.forward(audio_chunk, state, is_last=is_last)
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
            raise

    @classmethod
    def get_pipeline_info(cls) -> Dict[str, Any]:
        """Get information about the current pipeline."""
        if cls.pipeline is None:
            return {"status": "not_initialized"}
            
        info = cls.pipeline.get_device_info()
        info["status"] = "initialized"
        return info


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
    """Process audio file using the streaming pipeline with GPU acceleration."""
    # Add padding as required by StreamingCTCPipeline
    padded_audio = np.pad(audio_data, (StreamingCTCPipeline.PADDING, StreamingCTCPipeline.PADDING))
    
    # Process in chunks
    chunk_size = StreamingCTCPipeline.CHUNK_SIZE
    state = None
    all_phrases = []
    
    logger.debug(f"Processing {len(padded_audio)} audio samples in chunks of {chunk_size}")
    
    # Warm up GPU if using CUDA
    if SingletonPipeline.pipeline and SingletonPipeline.pipeline.device.type == 'cuda':
        torch.cuda.synchronize()
        
    for i in range(0, len(padded_audio), chunk_size):
        chunk = padded_audio[i:i + chunk_size]
        
        # Pad chunk if necessary
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        
        # Check if this is the last chunk
        is_last = (i + chunk_size >= len(padded_audio))
        
        try:
            output, state = SingletonPipeline.process_chunk(chunk, state, is_last=is_last)
            all_phrases.extend(output)
        except Exception as e:
            logger.error(f"Error processing chunk {i//chunk_size}: {e}")
            raise
    
    # Synchronize GPU operations
    if SingletonPipeline.pipeline and SingletonPipeline.pipeline.device.type == 'cuda':
        torch.cuda.synchronize()
    
    # Combine all phrases into single text
    result_text = " ".join(phrase.text for phrase in all_phrases)
    logger.debug(f"Transcription completed: {len(result_text)} characters")
    
    return result_text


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
    OpenAI API compatible transcription endpoint with GPU acceleration.
    
    Transcribes audio file and returns result in OpenAI format.
    """
    try:
        logger.info(f"Processing transcription request for file: {file.filename}")
        
        # Read uploaded file
        file_content = await file.read()
        
        # Save to temporary file and process
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            # Use the existing read_audio function
            audio_data = read_audio(temp_file_path)
            logger.debug(f"Audio loaded: {len(audio_data)} samples")
            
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
            
            logger.info(f"Transcription completed successfully: {len(transcribed_text)} characters")
            return response
            
        finally:
            # Clean up temp file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
                
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@openai_router.get("/v1/models")
async def list_models():
    """List available models (OpenAI API compatible)."""
    pipeline_info = SingletonPipeline.get_pipeline_info()
    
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
                "device_info": pipeline_info
            }
        ]
    }


@router.get("/health")
async def health_check():
    """Health check endpoint with GPU status."""
    pipeline_info = SingletonPipeline.get_pipeline_info()
    
    return {
        "status": "healthy",
        "pipeline": pipeline_info,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
    }


# Original websocket endpoint with improved error handling
async def get_chunk_stream(ws: WebSocket) -> AsyncIterator[tuple[npt.NDArray[np.int16], bool]]:
    """Get audio chunks from websocket and return them as async iterator."""
    audio_data = bytearray()
    # See description of PADDING in StreamingCTCPipeline
    audio_data.extend(np.zeros((StreamingCTCPipeline.PADDING,), dtype=np.int16).tobytes())

    is_last = False
    while True:
        await ws.send_json({"event": "ready"})
        
        try:
            recv_bytes = await ws.receive_bytes()
        except Exception as e:
            logger.error(f"Error receiving websocket bytes: {e}")
            break
            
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
    """Websocket endpoint for streaming audio processing with GPU acceleration."""
    await ws.accept()
    logger.info("WebSocket connection established")
    
    try:
        state: StreamingCTCPipeline.StateType | None = None
        chunk_count = 0
        
        async for audio_chunk, is_last in get_chunk_stream(ws):
            chunk_count += 1
            
            try:
                output, state = SingletonPipeline.process_chunk(
                    audio_chunk.astype(np.int32), 
                    state, 
                    is_last=is_last
                )
                
                for phrase in output:
                    await ws.send_json(
                        {
                            "event": "transcript",
                            "phrase": {
                                "text": phrase.text, 
                                "start_time": phrase.start_time, 
                                "end_time": phrase.end_time
                            },
                        }
                    )
                    
            except Exception as e:
                logger.error(f"Error processing chunk {chunk_count}: {e}")
                await ws.send_json({
                    "event": "error",
                    "message": f"Processing error: {str(e)}"
                })
                break
                
        logger.info(f"WebSocket processing completed after {chunk_count} chunks")
        
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected by client")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        logger.info("WebSocket connection closed")


def get_application() -> FastAPI:
    """Build and return FastAPI application with GPU support."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    app = FastAPI(
        title="T-one Streaming ASR (GPU-enabled)", 
        version=VERSION, 
        docs_url=None, 
        redoc_url=None
    )
    
    settings = Settings()
    
    if settings.cors_allow_all:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Log startup configuration
    logger.info(f"Starting application with settings:")
    logger.info(f"  - Device: {settings.device}")
    logger.info(f"  - Use GPU: {settings.use_gpu}")
    logger.info(f"  - Decoder type: {settings.decoder_type}")
    logger.info(f"  - Load from folder: {settings.load_from_folder}")

    # Initialize pipeline on startup
    app.add_event_handler("startup", lambda: SingletonPipeline.init(settings))

    # Include both original and OpenAI compatible routers
    app.include_router(router, prefix="/api")
    app.include_router(openai_router)  # OpenAI endpoints at root level
    
    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="Main website page")
    
    return app


app = get_application()