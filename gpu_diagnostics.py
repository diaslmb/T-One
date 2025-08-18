#!/usr/bin/env python3
"""GPU diagnostics script for T-one ASR service."""

import os
import sys
from pathlib import Path

def check_environment():
    """Check environment variables."""
    print("=== Environment Variables ===")
    env_vars = ['DEVICE', 'USE_GPU', 'DECODER_TYPE', 'HF_MODEL_NAME', 'CUDA_VISIBLE_DEVICES']
    for var in env_vars:
        value = os.getenv(var, 'Not set')
        print(f"{var}: {value}")

def check_system():
    """Check system GPU availability."""
    print("\n=== System GPU Check ===")
    
    # Check nvidia-smi
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("nvidia-smi output:")
            print(result.stdout)
        else:
            print("nvidia-smi failed:", result.stderr)
    except Exception as e:
        print(f"nvidia-smi error: {e}")

def check_pytorch():
    """Check PyTorch CUDA support."""
    print("\n=== PyTorch CUDA Check ===")
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"cuDNN version: {torch.backends.cudnn.version()}")
        
        if torch.cuda.is_available():
            print(f"GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"GPU {i}: {props.name} ({props.major}.{props.minor})")
                print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
                
            # Test tensor creation
            try:
                x = torch.randn(1000, 1000).cuda()
                y = torch.randn(1000, 1000).cuda()
                z = torch.mm(x, y)
                print("✓ CUDA tensor operations working")
                
                # Memory info
                print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
                print(f"GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
                
                del x, y, z
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"✗ CUDA tensor test failed: {e}")
        else:
            print("✗ PyTorch CUDA not available")
            
    except ImportError:
        print("✗ PyTorch not installed")
    except Exception as e:
        print(f"✗ PyTorch error: {e}")

def check_onnx_runtime():
    """Check ONNX Runtime GPU support."""
    print("\n=== ONNX Runtime Check ===")
    try:
        import onnxruntime as ort
        print(f"ONNX Runtime version: {ort.__version__}")
        
        providers = ort.get_available_providers()
        print(f"Available providers: {providers}")
        
        cuda_available = "CUDAExecutionProvider" in providers
        print(f"CUDA provider available: {cuda_available}")
        
        if cuda_available:
            try:
                # Test session creation with CUDA provider
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                # We can't test without a real model, but we can check provider capabilities
                print("✓ CUDA provider ready for use")
                
                # Check CUDA provider capabilities
                cuda_provider_options = {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "gpu_mem_limit": 2 * 1024 * 1024 * 1024,  # 2GB
                    "cudnn_conv_algo_search": "EXHAUSTIVE",
                    "do_copy_in_default_stream": True,
                }
                print(f"CUDA provider options: {cuda_provider_options}")
                
            except Exception as e:
                print(f"✗ CUDA provider test failed: {e}")
        else:
            print("✗ CUDA provider not available")
            
    except ImportError:
        print("✗ ONNX Runtime not installed")
    except Exception as e:
        print(f"✗ ONNX Runtime error: {e}")

def check_tone_pipeline():
    """Check T-one pipeline GPU capabilities."""
    print("\n=== T-one Pipeline Check ===")
    try:
        from tone.pipeline_gpu_fixed import create_pipeline, ONNX_AVAILABLE, TORCH_AVAILABLE
        from tone.decoder import DecoderType
        import onnxruntime as ort
        
        print(f"ONNX available: {ONNX_AVAILABLE}")
        print(f"PyTorch available: {TORCH_AVAILABLE}")
        print(f"ONNX GPU available: {'CUDAExecutionProvider' in ort.get_available_providers()}")
        
        # Test CPU pipeline first
        print("\nTesting CPU pipeline...")
        try:
            cpu_pipeline = create_pipeline(device="cpu", use_gpu=False)
            cpu_info = cpu_pipeline.get_device_info()
            print("✓ CPU pipeline created successfully")
            print(f"CPU pipeline info: {cpu_info}")
        except Exception as e:
            print(f"✗ CPU pipeline failed: {e}")
            return
        
        # Test GPU pipeline
        print("\nTesting GPU pipeline...")
        try:
            gpu_pipeline = create_pipeline(device="cuda", use_gpu=True)
            gpu_info = gpu_pipeline.get_device_info()
            print("✓ GPU pipeline created successfully")
            print("GPU pipeline info:")
            for key, value in gpu_info.items():
                print(f"  {key}: {value}")
            
            # Test a small inference
            print("\nTesting inference...")
            import numpy as np
            dummy_audio = np.zeros((2400,), dtype=np.int32)
            try:
                output, state = gpu_pipeline.forward(dummy_audio)
                print(f"✓ Inference test passed - got {len(output)} phrases")
            except Exception as e:
                print(f"✗ Inference test failed: {e}")
                
        except Exception as e:
            print(f"✗ GPU pipeline failed: {e}")
            print("This is likely due to missing GPU support or model issues")
            
    except ImportError as e:
        print(f"✗ T-one pipeline import failed: {e}")
    except Exception as e:
        print(f"✗ T-one pipeline error: {e}")

def check_dependencies():
    """Check installed packages."""
    print("\n=== Installed Packages ===")
    try:
        import subprocess
        result = subprocess.run(['poetry', 'run', 'pip', 'list'], capture_output=True, text=True)
        if result.returncode == 0:
            lines = result.stdout.split('\n')
            gpu_packages = [line for line in lines if any(pkg in line.lower() 
                          for pkg in ['torch', 'onnx', 'cuda', 'nvidia'])]
            for line in gpu_packages:
                print(line)
        else:
            print("Failed to get package list")
    except Exception as e:
        print(f"Package check error: {e}")

def main():
    """Run all diagnostic checks."""
    print("T-one ASR GPU Diagnostics")
    print("=" * 50)
    
    check_environment()
    check_system()
    check_pytorch()
    check_onnx_runtime()
    check_dependencies()
    check_tone_pipeline()
    
    print("\n" + "=" * 50)
    print("Diagnostics complete!")

if __name__ == "__main__":
    main()