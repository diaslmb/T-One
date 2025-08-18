"""Fixed GPU-enabled pipeline for T-one ASR with proper ONNX GPU support."""

import os
import logging
from typing import Optional, Union, Dict, Any, Tuple, List
import numpy as np
import numpy.typing as npt

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

# Try to import ONNX Runtime with GPU support
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

from tone.pipeline import StreamingCTCPipeline, TextPhrase
from tone.decoder import BeamSearchCTCDecoder, DecoderType, GreedyCTCDecoder
from tone.logprob_splitter import StreamingLogprobSplitter
from tone.onnx_wrapper import StreamingCTCModel

logger = logging.getLogger(__name__)


class StreamingCTCModelGPU:
    """GPU-accelerated ONNX model wrapper using ONNX Runtime GPU provider."""
    
    # Keep the same constants as original ONNX model
    SAMPLE_RATE = 8000
    MEAN_TIME_BIAS = 0.33  # in seconds  
    AUDIO_CHUNK_SAMPLES = 2400  # in audio samples
    FRAME_SIZE = 0.03  # in seconds
    STATE_SIZE = 219729
    
    def __init__(self, model_path: str, device: str = "auto", use_fp16: bool = True):
        """Initialize the GPU-accelerated ONNX model.
        
        Args:
            model_path: Path to the ONNX model
            device: Target device ('cuda', 'cpu', or 'auto')
            use_fp16: Whether to use FP16 (ignored for ONNX, kept for compatibility)
        """
        self.model_path = model_path
        self.device = device
        self.use_fp16 = use_fp16
        
        # Determine available providers
        available_providers = ort.get_available_providers()
        logger.info(f"Available ONNX Runtime providers: {available_providers}")
        
        # Configure providers based on device preference
        if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in available_providers):
            if "CUDAExecutionProvider" in available_providers:
                providers = [
                    ("CUDAExecutionProvider", {
                        "device_id": 0,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "gpu_mem_limit": 2 * 1024 * 1024 * 1024,  # 2GB
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                        "do_copy_in_default_stream": True,
                    }),
                    "CPUExecutionProvider"
                ]
                self.actual_device = "cuda"
                logger.info("Using CUDA execution provider for ONNX model")
            else:
                providers = ["CPUExecutionProvider"]
                self.actual_device = "cpu"
                logger.warning("CUDA requested but not available, falling back to CPU")
        else:
            providers = ["CPUExecutionProvider"]
            self.actual_device = "cpu"
            logger.info("Using CPU execution provider for ONNX model")
        
        # Create ONNX Runtime session
        try:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            # Enable parallel execution for better CPU performance
            if self.actual_device == "cpu":
                sess_options.intra_op_num_threads = os.cpu_count()
                sess_options.inter_op_num_threads = 1
            
            self._ort_sess = ort.InferenceSession(
                model_path, 
                sess_options=sess_options,
                providers=providers
            )
            
            # Log which provider is actually being used
            used_providers = [provider['name'] if isinstance(provider, dict) else provider 
                             for provider in self._ort_sess.get_providers()]
            logger.info(f"ONNX session created with providers: {used_providers}")
            
        except Exception as e:
            logger.error(f"Failed to create ONNX session: {e}")
            raise
    
    @classmethod
    def from_hugging_face(cls, device: str = "auto", use_fp16: bool = True) -> 'StreamingCTCModelGPU':
        """Load model from Hugging Face Hub."""
        # Download the ONNX model
        model_path = StreamingCTCModel.download_from_hugging_face()
        return cls(model_path, device, use_fp16)
    
    @classmethod
    def from_local(cls, model_path: str, device: str = "auto", use_fp16: bool = True) -> 'StreamingCTCModelGPU':
        """Load model from local path."""
        return cls(model_path, device, use_fp16)
    
    def forward(
        self, 
        audio_chunk: npt.NDArray[np.int32], 
        state: Optional[npt.NDArray[np.float16]] = None
    ) -> Tuple[npt.NDArray[np.float32], Optional[npt.NDArray[np.float16]]]:
        """Forward pass through the ONNX model.
        
        Args:
            audio_chunk: Audio input (batch_size, samples, 1)
            state: Previous model state
            
        Returns:
            Tuple of (logprobs, next_state)
        """
        # Input validation
        if not isinstance(audio_chunk, np.ndarray):
            raise TypeError(f"Incorrect 'audio_chunk' type: expected np.ndarray, but got {type(audio_chunk)}")
        if audio_chunk.shape[1:] != (self.AUDIO_CHUNK_SAMPLES, 1):
            raise ValueError(
                f"Shape of 'audio_chunk' must be (B, {self.AUDIO_CHUNK_SAMPLES}, 1), but got {audio_chunk.shape}"
            )
        if audio_chunk.dtype != np.int32:
            raise ValueError(f"Incorrect dtype of 'audio_chunk': expected np.int32, but got {audio_chunk.dtype}")
        
        batch_size = audio_chunk.shape[0]
        
        # Handle state
        if state is None:
            state = np.zeros((batch_size, self.STATE_SIZE), dtype=np.float16)
        
        if not isinstance(state, np.ndarray):
            raise TypeError(f"Incorrect 'state' type: expected np.ndarray or None, but got {type(state)}")
        if state.shape != (batch_size, self.STATE_SIZE):
            raise ValueError(f"Shape of 'state' must be ({batch_size}, {self.STATE_SIZE}), but got {state.shape}")
        if state.dtype != np.float16:
            raise ValueError(f"Incorrect dtype of 'state': expected np.float16, but got {state.dtype}")
        
        # Run inference
        try:
            logprobs, next_state = self._ort_sess.run(
                None, 
                {"signal": audio_chunk, "state": state}
            )
            return logprobs, next_state
            
        except Exception as e:
            logger.error(f"ONNX inference failed: {e}")
            raise
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        info = {
            'device': self.actual_device,
            'device_type': self.actual_device,
            'model_type': f'ONNX_GPU' if self.actual_device == 'cuda' else 'ONNX_CPU',
            'use_fp16': self.use_fp16,
            'onnx_providers': [provider['name'] if isinstance(provider, dict) else provider 
                              for provider in self._ort_sess.get_providers()],
        }
        
        if TORCH_AVAILABLE and self.actual_device == 'cuda':
            try:
                info.update({
                    'cuda_device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else 'N/A',
                    'cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
                })
            except Exception as e:
                logger.warning(f"Could not get CUDA info: {e}")
        
        return info


class StreamingCTCPipelineGPU(StreamingCTCPipeline):
    """GPU-enabled streaming CTC pipeline using ONNX Runtime GPU."""
    
    def __init__(
        self,
        model: Union[StreamingCTCModelGPU, StreamingCTCModel],
        logprob_splitter: StreamingLogprobSplitter,
        decoder: Union[GreedyCTCDecoder, BeamSearchCTCDecoder],
        use_gpu: bool = True
    ):
        """Initialize the GPU-enabled pipeline."""
        self.gpu_model = model if isinstance(model, StreamingCTCModelGPU) else None
        self.use_gpu = use_gpu and self.gpu_model is not None
        
        # Call parent constructor
        super().__init__(model, logprob_splitter, decoder)
        
        if self.use_gpu:
            logger.info("Using GPU-accelerated ONNX pipeline")
        else:
            logger.info("Using standard CPU pipeline")
    
    @classmethod
    def from_hugging_face(
        cls, 
        *, 
        decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
        device: str = "auto",
        use_gpu: bool = True,
        model_name: str = None  # Kept for compatibility but not used
    ) -> 'StreamingCTCPipelineGPU':
        """Create pipeline from Hugging Face with GPU support."""
        
        # Try to create GPU-accelerated ONNX model first
        gpu_model = None
        if use_gpu and ONNX_AVAILABLE:
            try:
                gpu_model = StreamingCTCModelGPU.from_hugging_face(device=device)
                if gpu_model.actual_device == 'cuda':
                    logger.info("Successfully loaded GPU-accelerated ONNX model")
                else:
                    logger.info("Loaded ONNX model on CPU (GPU not available)")
            except Exception as e:
                logger.warning(f"Failed to load GPU ONNX model: {e}")
        
        # Fallback to original CPU model if GPU fails
        if gpu_model is None:
            logger.info("Falling back to standard CPU ONNX model")
            cpu_model = StreamingCTCModel.from_hugging_face()
            return StreamingCTCPipeline.from_hugging_face(decoder_type=decoder_type)
        
        # Create components
        logprob_splitter = StreamingLogprobSplitter()
        
        if decoder_type == DecoderType.GREEDY:
            decoder = GreedyCTCDecoder()
        elif decoder_type == DecoderType.BEAM_SEARCH:
            decoder = BeamSearchCTCDecoder.from_hugging_face()
        else:
            raise ValueError("Unknown decoder type")
        
        return cls(gpu_model, logprob_splitter, decoder, use_gpu=True)
    
    @classmethod
    def from_local(
        cls,
        dir_path: str,
        *,
        decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
        device: str = "auto", 
        use_gpu: bool = True
    ) -> 'StreamingCTCPipelineGPU':
        """Create pipeline from local files with GPU support."""
        import pathlib
        dir_path = pathlib.Path(dir_path)
        onnx_model_path = dir_path / "model.onnx"
        
        # Try to create GPU-accelerated ONNX model
        gpu_model = None
        if use_gpu and ONNX_AVAILABLE and onnx_model_path.exists():
            try:
                gpu_model = StreamingCTCModelGPU.from_local(str(onnx_model_path), device=device)
                logger.info("Successfully loaded local GPU-accelerated ONNX model")
            except Exception as e:
                logger.warning(f"Failed to load GPU ONNX model: {e}")
        
        # Fallback to original CPU model
        if gpu_model is None:
            logger.info("Falling back to standard CPU ONNX model")
            cpu_model = StreamingCTCModel.from_local(onnx_model_path)
            return StreamingCTCPipeline.from_local(dir_path, decoder_type=decoder_type)
        
        # Create components
        logprob_splitter = StreamingLogprobSplitter()
        
        if decoder_type == DecoderType.GREEDY:
            decoder = GreedyCTCDecoder()
        elif decoder_type == DecoderType.BEAM_SEARCH:
            kenlm_path = dir_path / "kenlm.bin"
            decoder = BeamSearchCTCDecoder.from_local(kenlm_path)
        else:
            raise ValueError("Unknown decoder type")
        
        return cls(gpu_model, logprob_splitter, decoder, use_gpu=True)
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get pipeline device information."""
        if self.use_gpu and self.gpu_model:
            return self.gpu_model.get_device_info()
        else:
            return {
                'model_type': 'ONNX_CPU',
                'device': 'cpu',
                'device_type': 'cpu',
                'use_fp16': False,
            }


# Factory function for easy integration
def create_pipeline(
    device: str = "auto",
    use_gpu: bool = True,
    decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
    model_name: str = None
) -> StreamingCTCPipeline:
    """Factory function to create the best available pipeline."""
    
    # Check if GPU acceleration is possible
    can_use_gpu = (
        use_gpu and 
        ONNX_AVAILABLE and
        (device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in ort.get_available_providers()))
    )
    
    if can_use_gpu:
        try:
            return StreamingCTCPipelineGPU.from_hugging_face(
                decoder_type=decoder_type,
                device=device,
                use_gpu=True,
                model_name=model_name
            )
        except Exception as e:
            logger.warning(f"GPU pipeline creation failed: {e}, falling back to CPU")
    
    # Fallback to CPU pipeline
    logger.info("Creating standard CPU pipeline")
    return StreamingCTCPipeline.from_hugging_face(decoder_type=decoder_type)