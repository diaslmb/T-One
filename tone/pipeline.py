"""GPU-enabled T-one pipeline that works with the actual T-one model."""

import os
import logging
from typing import Optional, Union, Dict, Any, Tuple, List
import numpy as np
import numpy.typing as npt

# Try to import PyTorch and transformers
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

try:
    from transformers import AutoModel, AutoTokenizer, AutoFeatureExtractor
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from tone.pipeline import StreamingCTCPipeline, TextPhrase
from tone.decoder import BeamSearchCTCDecoder, DecoderType, GreedyCTCDecoder
from tone.logprob_splitter import StreamingLogprobSplitter

logger = logging.getLogger(__name__)


class ToneGPUModel:
    """GPU wrapper for the T-one model from Hugging Face."""
    
    def __init__(
        self, 
        model_name: str = "t-tech/T-one",
        device: Optional[Union[str, torch.device]] = None,
        use_fp16: bool = True
    ):
        """Initialize the GPU model.
        
        Args:
            model_name: Hugging Face model name
            device: Device to use for inference
            use_fp16: Whether to use half precision
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for GPU acceleration")
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library is required")
            
        # Determine device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        self.use_fp16 = use_fp16 and self.device.type == 'cuda'
        
        logger.info(f"Loading T-one model '{model_name}' on device: {self.device}")
        
        try:
            # Load the model from Hugging Face
            self.model = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.use_fp16 else torch.float32,
                trust_remote_code=True
            )
            
            # Try to load feature extractor and tokenizer if available
            try:
                self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
            except Exception as e:
                logger.warning(f"Could not load feature extractor: {e}")
                self.feature_extractor = None
                
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            except Exception as e:
                logger.warning(f"Could not load tokenizer: {e}")
                self.tokenizer = None
            
            # Move to device and set to eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # Enable optimizations
            if self.device.type == 'cuda':
                # Try torch.compile if available (PyTorch 2.0+)
                if hasattr(torch, 'compile'):
                    try:
                        self.model = torch.compile(self.model, mode='reduce-overhead')
                        logger.info("Enabled torch.compile optimization")
                    except Exception as e:
                        logger.warning(f"Could not enable torch.compile: {e}")
            
            # Model constants (from T-one documentation)
            self.CHUNK_SIZE = 2400  # 300ms at 8kHz
            self.FRAME_SIZE = 0.03  # 30ms frame size  
            self.MEAN_TIME_BIAS = 0.0
            self.SAMPLE_RATE = 8000
            
            logger.info(f"T-one GPU model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load T-one model: {e}")
            raise
    
    def forward(
        self, 
        audio_chunk: npt.NDArray[np.int32], 
        state: Optional[Any] = None
    ) -> Tuple[npt.NDArray[np.float32], Optional[Any]]:
        """Forward pass through the T-one model.
        
        Args:
            audio_chunk: Audio input (batch_size, seq_len, 1)
            state: Previous model state for streaming
            
        Returns:
            Tuple of (logprobs, next_state)
        """
        # Prepare input
        if isinstance(audio_chunk, np.ndarray):
            # Convert to tensor and normalize
            audio_tensor = torch.from_numpy(audio_chunk.astype(np.float32))
            # Normalize from int16 range to float
            audio_tensor = audio_tensor / 32768.0
        else:
            audio_tensor = audio_chunk
            
        # Ensure correct shape: (batch_size, seq_len, features)
        if audio_tensor.dim() == 2:
            audio_tensor = audio_tensor.unsqueeze(-1)  # Add feature dimension
        elif audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(-1)  # Add batch and feature dims
            
        # Move to device
        audio_tensor = audio_tensor.to(self.device)
        
        # Convert to half precision if enabled
        if self.use_fp16:
            audio_tensor = audio_tensor.half()
        
        # Forward pass
        with torch.no_grad():
            try:
                if state is not None:
                    # Streaming inference with state
                    outputs = self.model(audio_tensor, hidden_states=state)
                else:
                    # First chunk or stateless inference
                    outputs = self.model(audio_tensor)
                
                # Extract logits and state
                if hasattr(outputs, 'logits'):
                    logprobs = outputs.logits
                elif hasattr(outputs, 'last_hidden_state'):
                    logprobs = outputs.last_hidden_state
                else:
                    logprobs = outputs[0] if isinstance(outputs, tuple) else outputs
                
                # Extract next state if available
                next_state = None
                if hasattr(outputs, 'hidden_states'):
                    next_state = outputs.hidden_states
                elif isinstance(outputs, tuple) and len(outputs) > 1:
                    next_state = outputs[1]
                
            except Exception as e:
                logger.error(f"Error in model forward pass: {e}")
                raise
        
        # Convert back to CPU numpy arrays
        logprobs_np = logprobs.cpu().float().numpy()
        
        # Handle state conversion
        if next_state is not None and isinstance(next_state, torch.Tensor):
            next_state = next_state.cpu().half().numpy()
        
        return logprobs_np, next_state
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        info = {
            'device': str(self.device),
            'device_type': self.device.type,
            'use_fp16': self.use_fp16,
            'model_type': 'T-one_GPU',
        }
        
        if self.device.type == 'cuda':
            info.update({
                'cuda_device_name': torch.cuda.get_device_name(),
                'cuda_memory_allocated': torch.cuda.memory_allocated(),
                'cuda_memory_reserved': torch.cuda.memory_reserved(),
                'cuda_capability': torch.cuda.get_device_capability(),
            })
            
        return info


class StreamingCTCPipelineGPU(StreamingCTCPipeline):
    """GPU-enabled streaming CTC pipeline for T-one."""
    
    def __init__(
        self,
        model: Union[ToneGPUModel, Any],  # Can be GPU model or fallback to original
        logprob_splitter: StreamingLogprobSplitter,
        decoder: Union[GreedyCTCDecoder, BeamSearchCTCDecoder],
        use_gpu: bool = True
    ):
        """Initialize the GPU-enabled pipeline."""
        self.gpu_model = model if isinstance(model, ToneGPUModel) else None
        self.use_gpu = use_gpu and self.gpu_model is not None
        
        # Call parent constructor
        super().__init__(model, logprob_splitter, decoder)
        
        if self.use_gpu:
            logger.info("Using GPU-accelerated T-one pipeline")
        else:
            logger.info("Using CPU-only pipeline (fallback)")
    
    @classmethod
    def from_hugging_face(
        cls, 
        *, 
        decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
        device: Optional[Union[str, torch.device]] = None,
        use_gpu: bool = True,
        model_name: str = None
    ) -> 'StreamingCTCPipelineGPU':
        """Create pipeline from Hugging Face with GPU support."""
        
        # Get model name from environment or use default
        if model_name is None:
            model_name = os.getenv("HF_MODEL_NAME", "t-tech/T-one")
        
        # Try to create GPU model first
        gpu_model = None
        if use_gpu and TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
            try:
                gpu_model = ToneGPUModel(model_name=model_name, device=device)
                logger.info("Successfully loaded GPU model")
            except Exception as e:
                logger.warning(f"Failed to load GPU model: {e}")
        
        # Fallback to original CPU model if GPU fails
        if gpu_model is None:
            logger.info("Falling back to CPU ONNX model")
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
    
    def forward(
        self,
        audio_chunk: npt.NDArray[np.int32],
        state: Optional[Any] = None,
        *,
        is_last: bool = False,
    ) -> Tuple[List[TextPhrase], Any]:
        """Forward pass with GPU acceleration if available."""
        
        if self.use_gpu and self.gpu_model:
            # Use GPU model
            return self._forward_gpu(audio_chunk, state, is_last=is_last)
        else:
            # Fallback to parent CPU implementation
            return super().forward(audio_chunk, state, is_last=is_last)
    
    def _forward_gpu(
        self,
        audio_chunk: npt.NDArray[np.int32],
        state: Optional[Any] = None,
        is_last: bool = False,
    ) -> Tuple[List[TextPhrase], Any]:
        """GPU-specific forward implementation."""
        
        # Input validation
        if not isinstance(audio_chunk, np.ndarray):
            raise TypeError(f"Expected np.ndarray, got {type(audio_chunk)}")
        if audio_chunk.shape != (self.CHUNK_SIZE,):
            raise ValueError(f"Expected shape ({self.CHUNK_SIZE},), got {audio_chunk.shape}")
        
        # Extract states
        model_state = state[0] if state is not None else None
        logprob_state = state[1] if state is not None else None
        
        # Forward through GPU model
        logprobs, model_state_next = self.gpu_model.forward(
            audio_chunk[None, :, None], 
            model_state
        )
        
        # Process through logprob splitter  
        logprob_phrases, logprob_state_next = self.logprob_splitter.forward(
            logprobs[0], 
            logprob_state, 
            is_last=is_last
        )
        
        # Decode phrases
        phrases: List[TextPhrase] = []
        for logprob_phrase in logprob_phrases:
            text = self.decoder.forward(logprob_phrase.logprobs)
            
            # Calculate timing using GPU model constants
            frame_size = self.gpu_model.FRAME_SIZE
            time_bias = self.gpu_model.MEAN_TIME_BIAS
            sample_rate = self.gpu_model.SAMPLE_RATE
            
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
            
            phrases.append(TextPhrase(
                text=text,
                start_time=start_time,
                end_time=end_time,
            ))
        
        return phrases, (model_state_next, logprob_state_next)
    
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
    device: Optional[Union[str, torch.device]] = None,
    use_gpu: bool = True,
    decoder_type: DecoderType = DecoderType.BEAM_SEARCH,
    model_name: str = None
) -> StreamingCTCPipeline:
    """Factory function to create the best available pipeline."""
    
    # Check if GPU acceleration is possible
    can_use_gpu = (
        use_gpu and 
        TORCH_AVAILABLE and 
        TRANSFORMERS_AVAILABLE and
        (device is None or not device.startswith('cpu'))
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
    logger.info("Creating CPU-only pipeline")
    return StreamingCTCPipeline.from_hugging_face(decoder_type=decoder_type)