"""Website with direct GPU configuration approach."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from fastapi import APIRouter, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Import OpenAI compatibility components
from pydantic import BaseModel
from fastapi import File, Form, HTTPException, UploadFile
from typing import Dict, Any
import tempfile
from tone.demo.read_audio import read_audio

from tone.pipeline import StreamingCTCPipeline
from tone.project import VERSION

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_BYTES_PER_SAMPLE = 2


@dataclass
class Settings:
    """Global website settings."""
    cors_allow_all: bool = False
    load_from_folder: Path | None = field(default_factory=lambda: os.getenv("LOAD_FROM_FOLDER", None))
    use_gpu: bool = field(default_factory=lambda: os.getenv("USE_GPU", "true").lower() == "true")
    gpu_device_id: int = field(default_factory=lambda: int(os.getenv("GPU_DEVICE_ID", "0")))


def configure_onnx_providers(settings: Settings):
    """Configure ONNX Runtime providers globally."""
    try:
        import onnxruntime as ort
        
        available_providers = ort.get_available_providers()
        print(f"Available ONNX Runtime providers: {available_providers}")
        
        if settings.use_gpu and 'CUDAExecutionProvider' in available_providers:
            # Set CUDA provider as default
            providers = [
                ('CUDAExecutionProvider', {
                    'device_id': settings.gpu_device_id,
                    'arena_extend_strategy': 'kNextPowerOfTwo',
                    'gpu_mem_limit': 4 * 1024 * 1024 * 1024,  # 4GB
                    'cudnn_conv_algo_search': 'EXHAUSTIVE',
                    'do_copy_in_default_stream': True,
                }),
                'CPUExecutionProvider'
            ]
            
            # Try to set global default providers (if supported)
            try:
                ort.set_default_logger_severity(3)  # Reduce log spam
                print(f"Using CUDA execution provider on device {settings.gpu_device_id}")
                return providers
            except AttributeError:
                print("ONNX Runtime version doesn't support set_default_providers")
        
        print("Using CPU execution provider")
        return ['CPUExecutionProvider']
        
    except ImportError:
        print("ONNX Runtime not available, using CPU")
        return ['CPUExecutionProvider']


class GPUPipeline:
    """Wrapper to force GPU usage on pipeline creation."""
    
    def __init__(self, pipeline: StreamingCTCPipeline, providers):
        self.pipeline = pipeline
        self.providers = providers
        self._apply_gpu_providers()
    
    def _apply_gpu_providers(self):
        """Try to apply GPU providers to the pipeline's internal sessions."""
        try:
            # Method 1: Check if pipeline has set_providers method
            if hasattr(self.pipeline, 'set_providers'):
                self.pipeline.set_providers(self.providers)
                print("Applied GPU providers via set_providers method")
                return
            
            # Method 2: Look for internal ONNX sessions
            def find_and_update_sessions(obj, path=""):
                for attr_name in dir(obj):
                    if attr_name.startswith('_'):
                        continue
                    try:
                        attr_value = getattr(obj, attr_name)
                        current_path = f"{path}.{attr_name}" if path else attr_name
                        
                        # Check if this is an ONNX InferenceSession
                        if hasattr(attr_value, 'get_providers') and hasattr(attr_value, 'set_providers'):
                            print(f"Found ONNX session at {current_path}")
                            print(f"  Current providers: {attr_value.get_providers()}")
                            try:
                                # Recreate session with GPU providers
                                import onnxruntime as ort
                                session_path = attr_value._model_path if hasattr(attr_value, '_model_path') else None
                                if session_path:
                                    new_session = ort.InferenceSession(session_path, providers=self.providers)
                                    setattr(obj, attr_name, new_session)
                                    print(f"  Updated to providers: {new_session.get_providers()}")
                                else:
                                    print(f"  Could not find model path for session")
                            except Exception as e:
                                print(f"  Failed to update session: {e}")
                        
                        # Recursively check nested objects (max 2 levels deep)
                        elif (hasattr(attr_value, '__dict__') and 
                              not callable(attr_value) and 
                              len(path.split('.')) < 2):
                            find_and_update_sessions(attr_value, current_path)
                    except:
                        pass
            
            find_and_update_sessions(self.pipeline)
            
        except Exception as e:
            print(f"Warning: Could not apply GPU providers to pipeline: {e}")
    
    def forward(self, *args, **kwargs):
        """Forward call to the wrapped pipeline."""
        return self.pipeline.forward(*args, **kwargs)
    
    def __getattr__(self, name):
        """Delegate attribute access to the wrapped pipeline."""
        return getattr(self.pipeline, name)


class SingletonPipeline:
    """Singleton object to store a single ASR pipeline."""

    pipeline: StreamingCTCPipeline | GPUPipeline | None = None
    settings: Settings | None = None

    def __new__(cls) -> None:
        """Ensure the class is never created."""
        raise RuntimeError("This is class is a singleton!")

    @classmethod
    def init(cls, settings: Settings) -> None:
        """Initialize singleton object using settings."""
        cls.settings = settings
        
        # Configure ONNX providers
        providers = configure_onnx_providers(settings)
        
        # Create the base pipeline
        if settings.load_from_folder is None:
            base_pipeline = StreamingCTCPipeline.from_hugging_face()
        else:
            base_pipeline = StreamingCTCPipeline.from_local(settings.load_from_folder)
        
        # Wrap with GPU configuration if GPU is enabled
        if settings.use_gpu and any('CUDA' in str(p) for p in providers):
            cls.pipeline = GPUPipeline(base_pipeline, providers)
            print("Pipeline wrapped with GPU configuration")
        else:
            cls.pipeline = base_pipeline
            print("Pipeline using CPU configuration")

    @classmethod
    def process_chunk(
        cls,
        audio_chunk: StreamingCTCPipeline.InputType,
        state: StreamingCTCPipeline.StateType | None = None,
        *,
        is_last: bool = False,
    ) -> tuple[StreamingCTCPipeline.OutputType, StreamingCTCPipeline.StateType]:
        """Process audio chunk using ASR pipeline."""
        if cls.pipeline is None:
            raise RuntimeError("Pipeline is not initialized")
        return cls.pipeline.forward(audio_chunk, state, is_last=is_last)

    @classmethod
    def get_device_info(cls) -> dict:
        """Get information about the device being used."""
        try:
            import onnxruntime as ort
            
            info = {
                "available_providers": ort.get_available_providers(),
                "gpu_enabled": cls.settings.use_gpu if cls.settings else False,
                "gpu_device_id": cls.settings.gpu_device_id if cls.settings else None,
                "pipeline_type": type(cls.pipeline).__name__ if cls.pipeline else "Not initialized"
            }
            
            # Try to get active providers from pipeline
            if isinstance(cls.pipeline, GPUPipeline):
                info["configured_providers"] = [p[0] if isinstance(p, tuple) else p for p in cls.pipeline.providers]
            
            return info
        except Exception as e:
            return {"error": str(e)}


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
        fields = {'json_data': 'json'}

# OpenAI API compatible router
openai_router = APIRouter()

def estimate_audio_tokens(audio_samples: int, sample_rate: int = 8000) -> int:
    """Estimate audio tokens based on duration."""
    duration_seconds = audio_samples / sample_rate
    return int(duration_seconds * 75)

def estimate_output_tokens(text: str) -> int:
    """Estimate output tokens based on text length."""
    return max(1, len(text) // 4)

async def process_audio_file_streaming(audio_data: npt.NDArray[np.int32]) -> str:
    """Process audio file using the streaming pipeline."""
    padded_audio = np.pad(audio_data, (StreamingCTCPipeline.PADDING, StreamingCTCPipeline.PADDING))
    
    chunk_size = StreamingCTCPipeline.CHUNK_SIZE
    state = None
    all_phrases = []
    
    for i in range(0, len(padded_audio), chunk_size):
        chunk = padded_audio[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
        
        is_last = (i + chunk_size >= len(padded_audio))
        output, state = SingletonPipeline.process_chunk(chunk, state, is_last=is_last)
        all_phrases.extend(output)
    
    return " ".join(phrase.text for phrase in all_phrases)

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
        file_content = await file.read()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            temp_file.write(file_content)
            temp_file_path = temp_file.name
        
        try:
            audio_data = read_audio(temp_file_path)
            transcribed_text = await process_audio_file_streaming(audio_data)
            
            audio_tokens = estimate_audio_tokens(len(audio_data))
            output_tokens = estimate_output_tokens(transcribed_text)
            total_tokens = audio_tokens + output_tokens
            
            usage = Usage(
                input_token_details={
                    "audio_tokens": audio_tokens,
                    "text_tokens": 0
                },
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
            
            return response
            
        finally:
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

@openai_router.get("/v1/device-info")
async def get_device_info():
    """Get information about the device and execution providers being used."""
    return SingletonPipeline.get_device_info()

# Original websocket endpoint
async def get_chunk_stream(ws: WebSocket) -> AsyncIterator[tuple[npt.NDArray[np.int16], bool]]:
    """Get audio chunks from websocket and return them as async iterator."""
    audio_data = bytearray()
    audio_data.extend(np.zeros((StreamingCTCPipeline.PADDING,), dtype=np.int16).tobytes())

    is_last = False
    while True:
        await ws.send_json({"event": "ready"})
        recv_bytes = await ws.receive_bytes()
        if len(recv_bytes) == 0:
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

    app.include_router(router, prefix="/api")
    app.include_router(openai_router)
    
    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="Main website page")
    return app

app = get_application()