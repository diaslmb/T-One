"""Updated website module for T-one ASR with proper GPU ONNX support."""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

import numpy as np
import numpy.typing as npt
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Import the fixed GPU pipeline
try:
    from tone.pipeline_gpu_fixed import create_pipeline, StreamingCTCPipelineGPU
    GPU_PIPELINE_AVAILABLE = True
except ImportError:
    # Fallback to original pipeline
    from tone.pipeline import StreamingCTCPipeline
    GPU_PIPELINE_AVAILABLE = False

from tone.project import VERSION
from tone.decoder import DecoderType

# Import OpenAI compatibility components
from pydantic import BaseModel
from fastapi import File, Form, HTTPException, UploadFile
import tempfile
from tone.demo.read_audio import read_audio

# Try to import PyTorch for GPU detection
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Import ONNX Runtime for GPU provider detection
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
    ONNX_GPU_AVAILABLE = "CUDAExecutionProvider" in ort.get_available_providers()
except ImportError:
    ONNX_AVAILABLE = False
    ONNX_GPU_AVAILABLE = False

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

_BYTES_PER_SAMPLE = 2


@dataclass
class Settings:
    """Global website settings."""

    cors_allow_all: bool = False
    load_from_folder: Path | None = field(default_factory=lambda: Path(os.getenv("LOAD_FROM_FOLDER")) if os.getenv("LOAD_FROM_FOLDER") else None)
    
    # GPU-related settings
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    use_gpu: bool = field(default_factory=lambda: os.getenv("USE_GPU", "true").lower() == "true")
    decoder_type: str = field(default_factory=lambda: os.getenv("DECODER_TYPE", "beam_search"))
    model_name: str = field(default_factory=lambda: os.getenv("HF_MODEL_NAME", "t-tech/T-one"))


class SingletonPipeline:
    """Singleton object to store a single ASR pipeline with GPU support."""

    pipeline: Any = None

    def __new__(cls) -> None:
        """Ensure the class is never created."""
        raise RuntimeError("This is class is a singleton!")

    @classmethod
    def init(cls, settings: Settings) -> None:
        """Initialize singleton object using settings with GPU support."""
        
        # Log environment
        logger.info("Initializing T-one ASR Pipeline")
        logger.info(f"ONNX Runtime available: {ONNX_AVAILABLE}")
        if ONNX_AVAILABLE:
            available_providers = ort.get_available_providers()
            logger.info(f"Available ONNX providers: {available_providers}")
            logger.info(f"ONNX GPU (CUDA) available: {ONNX_GPU_AVAILABLE}")
        
        if TORCH_AVAILABLE:
            logger.info(f"PyTorch available: True")
            if torch.cuda.is_available():
                logger.info(f"CUDA available with {torch.cuda.device_count()} GPU(s)")
                for i in range(torch.cuda.device_count()):
                    try:
                        logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                    except:
                        logger.info(f"GPU {i}: Unable to get name")
            else:
                logger.info("PyTorch available but no CUDA GPU detected")
        else:
            logger.info("PyTorch not available")
        
        # Log settings
        logger.info(f"Settings:")
        logger.info(f"  - Model: {settings.model_name}")
        logger.info(f"  - Device: {settings.device}")
        logger.info(f"  - Use GPU: {settings.use_gpu}")
        logger.info(f"  - Decoder: {settings.decoder_type}")
        logger.info(f"  - Load from folder: {settings.load_from_folder}")
        
        # Determine decoder type
        if settings.decoder_type.lower() == "greedy":
            decoder_type = DecoderType.GREEDY
        else:
            decoder_type = DecoderType.BEAM_SEARCH
        
        # Initialize pipeline
        try:
            if GPU_PIPELINE_AVAILABLE and settings.use_gpu:
                logger.info("Attempting to create GPU-enabled ONNX pipeline")
                cls.pipeline = create_pipeline(
                    device=settings.device,
                    use_gpu=settings.use_gpu,
                    decoder_type=decoder_type,
                    model_name=settings.model_name
                )
            else:
                logger.info("Creating standard CPU pipeline")
                if settings.load_from_folder is None:
                    cls.pipeline = StreamingCTCPipeline.from_hugging_face(
                        decoder_type=decoder_type
                    )
                else:
                    cls.pipeline = StreamingCTCPipeline.from_local(
                        settings.load_from_folder,
                        decoder_type=decoder_type
                    )
            
            # Log device info
            device_info = cls.get_pipeline_info()
            logger.info(f"Pipeline initialized successfully:")
            for key, value in device_info.items():
                logger.info(f"  - {key}: {value}")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            logger.info("Attempting fallback to basic CPU pipeline...")
            try:
                cls.pipeline = StreamingCTCPipeline.from_hugging_face(
                    decoder_type=decoder_type
                )
                logger.info("Fallback pipeline created successfully")
            except Exception as e2:
                logger.error(f"Fallback also failed: {e2}")
                raise RuntimeError(f"Could not initialize any pipeline: {e2}")

    @classmethod
    def process_chunk(
        cls,
        audio_chunk: npt.NDArray[np.int32],
        state: Any = None,
        *,
        is_last: bool = False,
    ) -> tuple[list, Any]:
        """Process audio chunk using ASR pipeline."""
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
        
        # Try to get device info from GPU pipeline
        if hasattr(cls.pipeline, 'get_device_info'):
            info = cls.pipeline.get_device_info()
        else:
            # Default info for CPU pipeline
            info = {
                'model_type': 'ONNX_CPU',
                'device': 'cpu',
                'device_type': 'cpu',
                'use_fp16': False,
            }
        
        info.update({
            'status': 'initialized',
            'chunk_size': getattr(cls.pipeline, 'CHUNK_SIZE', 2400),
            'padding': getattr(cls.pipeline, 'PADDING', 2400),
            'gpu_pipeline_available': GPU_PIPELINE_AVAILABLE,
            'torch_available': TORCH_AVAILABLE,
            'onnx_available': ONNX_AVAILABLE,
            'onnx_gpu_available': ONNX_GPU_AVAILABLE,
        })
        
        if TORCH_AVAILABLE:
            info.update({
                'cuda_available': torch.cuda.is_available(),
                'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            })
            
        return info


# Routers
router = APIRouter()
openai_router = APIRouter()

# OpenAI API models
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
        fields = {'json_data': 'json'}


def estimate_audio_tokens(audio_samples: int, sample_rate: int = 8000) -> int:
    """Estimate audio tokens based on duration."""
    duration_seconds = audio_samples / sample_rate
    return int(duration_seconds * 75)

def estimate_output_tokens(text: str) -> int:
    """Estimate output tokens based on text length."""
    return max(1, len(text) // 4)


async def process_audio_file_streaming(audio_data: npt.NDArray[np.int32]) -> str:
    """Process audio file using the streaming pipeline."""
    try:
        # Warm up GPU if available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Use offline processing for uploaded files
        phrases = SingletonPipeline.pipeline.forward_offline(audio_data)
        result_text = " ".join(phrase.text for phrase in phrases)
        
        # Synchronize GPU operations if available
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.synchronize()
        
        logger.info(f"Processed audio: {len(audio_data)} samples -> '{result_text[:100]}{'...' if len(result_text) > 100 else ''}'")
        return result_text
        
    except Exception as e:
        logger.error(f"Error in audio processing: {e}")
        raise


@openai_router.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: str = Form("T-One"),
    language: str = Form(None),
    prompt: str = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
) -> OpenAICompatibleResponse:
    """OpenAI API compatible transcription endpoint."""
    try:
        logger.info(f"Processing transcription for: {file.filename}")
        
        file_content = await file.read()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            audio_data = read_audio(temp_file_path)
            transcribed_text = await process_audio_file_streaming(audio_data)
            
            # Calculate usage
            audio_tokens = estimate_audio_tokens(len(audio_data))
            output_tokens = estimate_output_tokens(transcribed_text)
            total_tokens = audio_tokens + output_tokens
            
            usage = Usage(
                input_token_details={"audio_tokens": audio_tokens, "text_tokens": 0},
                input_tokens=audio_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens
            )
            
            result = TranscriptionResult(text=transcribed_text, usage=usage)
            
            response = OpenAICompatibleResponse(
                text=transcribed_text,
                files=[],
                json_data=[{"result": result.dict()}]
            )
            
            logger.info(f"Transcription completed: {len(transcribed_text)} characters")
            return response
            
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
                
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@openai_router.get("/v1/models")
async def list_models():
    """List available models."""
    pipeline_info = SingletonPipeline.get_pipeline_info()
    
    return {
        "object": "list",
        "data": [{
            "id": "T-One",
            "object": "model", 
            "created": 1677610602,
            "owned_by": "t-tech",
            "device_info": pipeline_info
        }]
    }


@router.get("/health")
async def health_check():
    """Health check with detailed system info."""
    return {
        "status": "healthy",
        "pipeline": SingletonPipeline.get_pipeline_info(),
        "system": {
            "gpu_pipeline_available": GPU_PIPELINE_AVAILABLE,
            "torch_available": TORCH_AVAILABLE,
            "onnx_available": ONNX_AVAILABLE,
            "onnx_gpu_available": ONNX_GPU_AVAILABLE,
            "cuda_available": torch.cuda.is_available() if TORCH_AVAILABLE else False,
        }
    }


# WebSocket handling
async def get_chunk_stream(ws: WebSocket) -> AsyncIterator[tuple[npt.NDArray[np.int16], bool]]:
    """Get audio chunks from websocket."""
    audio_data = bytearray()
    
    # Get padding from pipeline
    padding = getattr(SingletonPipeline.pipeline, 'PADDING', 2400)
    chunk_size = getattr(SingletonPipeline.pipeline, 'CHUNK_SIZE', 2400)
    
    audio_data.extend(np.zeros((padding,), dtype=np.int16).tobytes())

    is_last = False
    while True:
        await ws.send_json({"event": "ready"})
        
        try:
            recv_bytes = await ws.receive_bytes()
        except Exception as e:
            logger.error(f"WebSocket receive error: {e}")
            break
            
        if len(recv_bytes) == 0:  # Last chunk
            is_last = True
            audio_data.extend(np.zeros((padding,), dtype=np.int16).tobytes())
            fill_chunk_size = -(len(audio_data) // _BYTES_PER_SAMPLE) % chunk_size
            audio_data.extend(np.zeros((fill_chunk_size,), dtype=np.int16).tobytes())
        else:
            audio_data.extend(recv_bytes)

        while len(audio_data) >= chunk_size * _BYTES_PER_SAMPLE:
            chunk = np.frombuffer(
                audio_data[:chunk_size * _BYTES_PER_SAMPLE], 
                dtype=np.int16
            )
            del audio_data[:chunk_size * _BYTES_PER_SAMPLE]
            yield chunk, is_last and (len(audio_data) == 0)

        if len(recv_bytes) == 0:
            return


@router.websocket("/ws")
async def websocket_stt(ws: WebSocket) -> None:
    """WebSocket endpoint for streaming audio processing."""
    await ws.accept()
    logger.info("WebSocket connection established")
    
    try:
        state = None
        chunk_count = 0
        
        async for audio_chunk, is_last in get_chunk_stream(ws):
            chunk_count += 1
            
            try:
                # Warm up GPU on first chunk
                if chunk_count == 1 and TORCH_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                output, state = SingletonPipeline.process_chunk(
                    audio_chunk.astype(np.int32), 
                    state, 
                    is_last=is_last
                )
                
                for phrase in output:
                    await ws.send_json({
                        "event": "transcript",
                        "phrase": {
                            "text": phrase.text, 
                            "start_time": phrase.start_time, 
                            "end_time": phrase.end_time
                        },
                    })
                    
                # Synchronize GPU after processing
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    
            except Exception as e:
                logger.error(f"Error processing chunk {chunk_count}: {e}")
                await ws.send_json({
                    "event": "error",
                    "message": f"Processing error: {str(e)}"
                })
                break
                
        logger.info(f"WebSocket completed after {chunk_count} chunks")
        
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected by client")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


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
        docs_url="/docs", 
        redoc_url="/redoc"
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

    # Log startup info
    logger.info("=" * 60)
    logger.info("T-one Streaming ASR Service Starting")
    logger.info("=" * 60)
    logger.info(f"GPU Pipeline Available: {GPU_PIPELINE_AVAILABLE}")
    logger.info(f"PyTorch Available: {TORCH_AVAILABLE}")
    logger.info(f"ONNX Runtime Available: {ONNX_AVAILABLE}")
    if ONNX_AVAILABLE:
        logger.info(f"ONNX GPU (CUDA) Available: {ONNX_GPU_AVAILABLE}")
    if TORCH_AVAILABLE:
        logger.info(f"CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"CUDA Devices: {torch.cuda.device_count()}")
    logger.info("=" * 60)

    # Initialize pipeline on startup
    app.add_event_handler("startup", lambda: SingletonPipeline.init(settings))

    # Include routers
    app.include_router(router, prefix="/api")
    app.include_router(openai_router)  # OpenAI endpoints at root level
    
    # Serve static files
    static_path = Path(__file__).parent / "static"
    if static_path.exists():
        app.mount("/", StaticFiles(directory=static_path, html=True), name="static")
    else:
        logger.warning(f"Static directory not found: {static_path}")
    
    return app


app = get_application()