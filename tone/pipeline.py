"""Module with GPU-enabled T-one pipeline implementation."""

from __future__ import annotations

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from typing import Union, Optional, Dict, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from typing_extensions import Self, TypeAlias

from tone.decoder import BeamSearchCTCDecoder, DecoderType, GreedyCTCDecoder
from tone.logprob_splitter import StreamingLogprobSplitter
from tone.onnx_wrapper import StreamingCTCModel

logger = logging.getLogger(__name__)


@dataclass
class TextPhrase:
    """Dataclass for the phrase from ASR pipeline.

    Attributes:
        text: decoded text
        start_time: phrase start time (in sec)
        end_time: phrase end time (in sec)
    """

    text: str
    start_time: float  # in seconds
    end_time: float  # in seconds


class StreamingCTCModelGPU:
    """GPU-enabled wrapper for the streaming CTC model."""
    
    # Keep the same constants as original ONNX model
    AUDIO_CHUNK_SAMPLES = 2400
    FRAME_SIZE = 0.03  # 30ms frame size
    MEAN_TIME_BIAS = 0.0
    SAMPLE_RATE = 8000
    
    def __init__(self, model: nn.Module, device: Optional[Union[str, torch.device]] = None):
        """Initialize the GPU model wrapper.
        
        Args:
            model: PyTorch model
            device: Device to run inference on
        """
        # Determine device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        logger.info(f"Initializing StreamingCTCModelGPU on device: {self.device}")
        
        # Move model to device and set to eval mode
        self.model = model.to(self.device)
        self.model.eval()
        
        # Enable optimizations for GPU
        if self.device.type == 'cuda':
            try:
                # Try to enable half precision for faster inference
                self.model = self.model.half()
                self.use_fp16 = True
                logger.info("Enabled FP16 for GPU inference")
            except Exception as e:
                logger.warning(f"Could not enable FP16: {e}")
                self.use_fp16 = False
                
            # Optimize model with torch.compile if available (PyTorch 2.0+)
            try:
                if hasattr(torch, 'compile'):
                    self.model = torch.compile(self.model)
                    logger.info("Enabled torch.compile optimization")
            except Exception as e:
                logger.warning(f"Could not enable torch.compile: {e}")
        else:
            self.use_fp16 = False
    
    @classmethod
    def from_hugging_face(cls, device: Optional[Union[str, torch.device]] = None) -> Self:
        """Load model from Hugging Face Hub.
        
        Args:
            device: Device to run inference on
            
        Returns:
            StreamingCTCModelGPU instance
        """
        try:
            from transformers import AutoModel
            
            # Load the model (adjust model name as needed)
            model_name = os.getenv("HF_MODEL_NAME", "voicekit-team/t-one")
            model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16)
            
            return cls(model, device)
            
        except ImportError:
            raise ImportError("transformers library is required for loading from Hugging Face Hub")
        except Exception as e:
            logger.error(f"Failed to load model from Hugging Face: {e}")
            # Fallback to ONNX model if PyTorch model fails
            logger.warning("Falling back to ONNX CPU model")
            return StreamingCTCModel.from_hugging_face()
    
    @classmethod
    def from_local(cls, model_path: Union[str, Path], device: Optional[Union[str, torch.device]] = None) -> Self:
        """Load model from local path.
        
        Args:
            model_path: Path to the model file
            device: Device to run inference on
            
        Returns:
            StreamingCTCModelGPU instance
        """
        model_path = Path(model_path)
        
        try:
            if model_path.suffix == '.pt' or model_path.suffix == '.pth':
                # Load PyTorch model
                model = torch.load(model_path, map_location='cpu')
                return cls(model, device)
            elif model_path.suffix == '.onnx':
                # Fallback to ONNX for local files
                logger.warning(f"ONNX model detected, falling back to CPU: {model_path}")
                return StreamingCTCModel.from_local(model_path)
            else:
                raise ValueError(f"Unsupported model format: {model_path.suffix}")
                
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            # Fallback to ONNX model
            onnx_path = model_path.parent / "model.onnx"
            if onnx_path.exists():
                logger.warning(f"Falling back to ONNX model: {onnx_path}")
                return StreamingCTCModel.from_local(onnx_path)
            raise
    
    def forward(
        self, 
        audio_chunk: npt.NDArray[np.int32], 
        state: Optional[npt.NDArray[np.float16]] = None
    ) -> tuple[npt.NDArray[np.float32], Optional[npt.NDArray[np.float16]]]:
        """Forward pass through the model.
        
        Args:
            audio_chunk: Audio input chunk
            state: Previous model state
            
        Returns:
            Tuple of (logprobs, next_state)
        """
        # Convert input to tensor
        audio_tensor = torch.from_numpy(audio_chunk.astype(np.float32))
        audio_tensor = audio_tensor.to(self.device)
        
        # Convert to half precision if enabled
        if self.use_fp16:
            audio_tensor = audio_tensor.half()
        
        # Convert state if provided
        state_tensor = None
        if state is not None:
            state_tensor = torch.from_numpy(state).to(self.device)
            if self.use_fp16:
                state_tensor = state_tensor.half()
        
        with torch.no_grad():
            # Run inference
            if state_tensor is not None:
                # Model with state (RNN/LSTM based)
                logprobs, next_state = self.model(audio_tensor, state_tensor)
            else:
                # Stateless model or first call
                output = self.model(audio_tensor)
                if isinstance(output, tuple):
                    logprobs, next_state = output
                else:
                    logprobs = output
                    next_state = None
        
        # Convert back to numpy
        logprobs_np = logprobs.cpu().float().numpy()
        next_state_np = next_state.cpu().half().numpy() if next_state is not None else None
        
        return logprobs_np, next_state_np
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        info = {
            'device': str(self.device),
            'device_type': self.device.type,
            'use_fp16': self.use_fp16,
        }
        
        if self.device.type == 'cuda':
            info.update({
                'cuda_device_name': torch.cuda.get_device_name(),
                'cuda_memory_allocated': torch.cuda.memory_allocated(),
                'cuda_memory_reserved': torch.cuda.memory_reserved(),
            })
            
        return info


class StreamingCTCPipeline:
    """A streaming ASR pipeline for CTC-based models with GPU acceleration.

    This class orchestrates the entire speech recognition process. It takes raw
    audio chunks, passes them to a streaming acoustic model to get
    log-probabilities, splits the log-probabilities into sensible phrases based on
    silence, and decodes them into text.

    The pipeline supports both CPU and GPU inference, with automatic fallback
    to CPU when GPU is not available.
    """

    # Model was trained with left/right padding so it's necessary to add it to increase the recognition quality
    PADDING: int = 2400  # 300ms * 8KHz
    CHUNK_SIZE: int = 2400  # Use the same chunk size

    InputType: TypeAlias = npt.NDArray[np.int32]
    OutputType: TypeAlias = "list[TextPhrase]"
    StateType: TypeAlias = tuple[npt.NDArray[np.float16], StreamingLogprobSplitter.StateType]

    def __init__(
        self,
        model: Union[StreamingCTCModel, StreamingCTCModelGPU],
        logprob_splitter: StreamingLogprobSplitter,
        decoder: Union[GreedyCTCDecoder, BeamSearchCTCDecoder],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Create StreamingCTCPipeline instance from model, logprob splitter and decoder.
        
        Args:
            model: Either ONNX or GPU model
            logprob_splitter: Logprob splitter
            decoder: CTC decoder
            device: Device for GPU acceleration (ignored for ONNX models)
        """
        self.model = model
        self.logprob_splitter = logprob_splitter
        self.decoder = decoder
        self.device = device
        
        # Log model type
        if isinstance(model, StreamingCTCModelGPU):
            logger.info("Using GPU-accelerated model")
        else:
            logger.info("Using ONNX CPU model")

    @classmethod
    def from_hugging_face(
        cls, 
        *, 
        decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
        device: Optional[Union[str, torch.device]] = None,
        use_gpu: bool = True
    ) -> Self:
        """Creates a pipeline instance by downloading artifacts from Hugging Face Hub.

        Args:
            decoder_type: The decoding strategy to use
            device: Device for GPU acceleration
            use_gpu: Whether to attempt GPU acceleration

        Returns:
            An initialized `StreamingCTCPipeline` instance.
        """
        # Determine device
        if device is None and use_gpu:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif not use_gpu:
            device = 'cpu'
        
        # Try to load GPU model first if requested
        if use_gpu and device != 'cpu':
            try:
                model = StreamingCTCModelGPU.from_hugging_face(device=device)
                logger.info(f"Successfully loaded GPU model on {device}")
            except Exception as e:
                logger.warning(f"Failed to load GPU model: {e}, falling back to ONNX CPU")
                model = StreamingCTCModel.from_hugging_face()
        else:
            model = StreamingCTCModel.from_hugging_face()
        
        logprob_splitter = StreamingLogprobSplitter()
        
        if decoder_type == DecoderType.GREEDY:
            decoder = GreedyCTCDecoder()
        elif decoder_type == DecoderType.BEAM_SEARCH:
            decoder = BeamSearchCTCDecoder.from_hugging_face()
        else:
            raise ValueError("Unknown decoder type")
            
        return cls(model, logprob_splitter, decoder, device)

    @staticmethod
    def download_from_hugging_face(dir_path: str | Path, only_acoustic: bool = False) -> None:
        """Download all artifacts from HuggingFace to local folder."""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Download ONNX model (always available as fallback)
        try:
            onnx_path = StreamingCTCModel.download_from_hugging_face()
            copyfile(onnx_path, dir_path / "model.onnx")
        except Exception as e:
            logger.error(f"Failed to download ONNX model: {e}")
        
        # Try to download PyTorch model if available
        try:
            from transformers import AutoModel
            model_name = os.getenv("HF_MODEL_NAME", "voicekit-team/t-one")
            model = AutoModel.from_pretrained(model_name)
            torch.save(model, dir_path / "model.pt")
            logger.info("Downloaded PyTorch model")
        except Exception as e:
            logger.warning(f"Could not download PyTorch model: {e}")

        if not only_acoustic:
            try:
                kenlm_path = BeamSearchCTCDecoder.download_from_hugging_face()
                copyfile(kenlm_path, dir_path / "kenlm.bin")
            except Exception as e:
                logger.error(f"Failed to download KenLM model: {e}")

    @classmethod
    def from_local(
        cls, 
        dir_path: str | Path, 
        *, 
        decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
        device: Optional[Union[str, torch.device]] = None,
        use_gpu: bool = True
    ) -> Self:
        """Create StreamingCTCPipeline instance using artifacts from local folder.
        
        Args:
            dir_path: Directory containing model files
            decoder_type: The decoding strategy to use
            device: Device for GPU acceleration
            use_gpu: Whether to attempt GPU acceleration
            
        Returns:
            An initialized `StreamingCTCPipeline` instance.
        """
        dir_path = Path(dir_path)
        
        # Determine device
        if device is None and use_gpu:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif not use_gpu:
            device = 'cpu'
        
        # Try to load GPU model first if available
        pytorch_model_path = dir_path / "model.pt"
        onnx_model_path = dir_path / "model.onnx"
        
        if use_gpu and device != 'cpu' and pytorch_model_path.exists():
            try:
                model = StreamingCTCModelGPU.from_local(pytorch_model_path, device=device)
                logger.info(f"Successfully loaded local GPU model from {pytorch_model_path}")
            except Exception as e:
                logger.warning(f"Failed to load GPU model: {e}, falling back to ONNX")
                model = StreamingCTCModel.from_local(onnx_model_path)
        else:
            model = StreamingCTCModel.from_local(onnx_model_path)
        
        logprob_splitter = StreamingLogprobSplitter()
        
        if decoder_type == DecoderType.GREEDY:
            decoder = GreedyCTCDecoder()
        elif decoder_type == DecoderType.BEAM_SEARCH:
            decoder = BeamSearchCTCDecoder.from_local(dir_path / "kenlm.bin")
        else:
            raise ValueError("Unknown decoder type")
            
        return cls(model, logprob_splitter, decoder, device)

    def forward(
        self,
        audio_chunk: InputType,
        state: StateType | None = None,
        *,
        is_last: bool = False,
    ) -> tuple[OutputType, StateType]:
        """Perform online (streaming) CTC decoding on a 300 ms audio chunk.

        Processes the given audio segment incrementally, updating and returning
        the state for low-latency streaming.

        Args:
            audio_chunk: A 300 ms slice of audio (2400 samples) to decode.
            state: Previous state, or None to initialize.
            is_last: Whether this is the final chunk of the input stream.

        Returns:
            Tuple of (decoded output, updated state)
        """
        if not isinstance(audio_chunk, np.ndarray):
            raise TypeError(f"Incorrect 'audio_chunk' type: expected np.ndarray, but got {type(audio_chunk)}")
        if audio_chunk.shape != (self.CHUNK_SIZE,):
            raise ValueError(f"Shape of 'audio_chunk' must be ({self.CHUNK_SIZE},), but got {audio_chunk.shape}")
        if not isinstance(state, (tuple, type(None))):
            raise TypeError(f"Incorrect 'state' type: expected tuple on None, but got {type(state)}")

        # Use model-specific constants
        if isinstance(self.model, StreamingCTCModelGPU):
            frame_size = StreamingCTCModelGPU.FRAME_SIZE
            time_bias = StreamingCTCModelGPU.MEAN_TIME_BIAS
            sample_rate = StreamingCTCModelGPU.SAMPLE_RATE
        else:
            frame_size = StreamingCTCModel.FRAME_SIZE
            time_bias = StreamingCTCModel.MEAN_TIME_BIAS
            sample_rate = StreamingCTCModel.SAMPLE_RATE

        model_state = state[0] if state is not None else None
        logprob_state = state[1] if state is not None else None

        # Forward through model
        logprobs, model_state_next = self.model.forward(audio_chunk[None, :, None], model_state)
        logprob_phrases, logprob_state_next = self.logprob_splitter.forward(logprobs[0], logprob_state, is_last=is_last)
        
        phrases: list[TextPhrase] = []
        for logprob_phrase in logprob_phrases:
            text = self.decoder.forward(logprob_phrase.logprobs)
            start_time = max(
                0,
                round(
                    logprob_phrase.start_frame * frame_size - time_bias - self.PADDING / sample_rate,
                    2,
                ),
            )
            end_time = max(
                start_time,
                round(
                    logprob_phrase.end_frame * frame_size - time_bias - self.PADDING / sample_rate,
                    2,
                ),
            )
            phrases.append(
                TextPhrase(
                    text=text,
                    start_time=start_time,
                    end_time=end_time,
                ),
            )
        return phrases, (model_state_next, logprob_state_next)

    def forward_offline(self, audio: InputType) -> OutputType:
        """Performs offline CTC decoding on a complete audio segment.

        Processes the entire input in one shot without maintaining any state.

        Args:
            audio: The full audio waveform to decode.

        Returns:
            The decoded output for the entire segment.
        """
        if not isinstance(audio, np.ndarray):
            raise TypeError(f"Incorrect 'audio' type: expected np.ndarray, but got {type(audio)}")
        if audio.ndim != 1:
            raise ValueError(f"Shape of 'audio' must be (L,), but got {audio.shape}")

        audio = np.pad(audio, (self.PADDING, self.PADDING))

        # Add padding to fill the last chunk and split into chunks of size self.CHUNK_SIZE
        audio = np.pad(audio, (0, -len(audio) % self.CHUNK_SIZE))
        audio_chunks = np.split(audio, len(audio) // self.CHUNK_SIZE)

        outputs: OutputType = []
        state: StateType | None = None
        for i, audio_chunk in enumerate(audio_chunks):
            output, state = self.forward(audio_chunk, state, is_last=i == len(audio_chunks) - 1)
            outputs.extend(output)

        return outputs

    def finalize(self, state: StateType | None) -> tuple[OutputType, StateType]:
        """Finalize the pipeline by sending an empty chunk and processing any remaining logprobs.

        Args:
            state: The current state of the pipeline.

        Returns:
            Tuple of (decoded output, final state)
        """
        audio_chunk = np.zeros((self.CHUNK_SIZE,), dtype=np.int32)
        return self.forward(audio_chunk, state, is_last=True)
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get information about the pipeline and device."""
        info = {
            'model_type': 'GPU' if isinstance(self.model, StreamingCTCModelGPU) else 'ONNX_CPU',
            'chunk_size': self.CHUNK_SIZE,
            'padding': self.PADDING,
        }
        
        if isinstance(self.model, StreamingCTCModelGPU):
            info.update(self.model.get_device_info())
        else:
            info.update({
                'device': 'cpu',
                'device_type': 'cpu',
                'use_fp16': False,
            })
            
        return info