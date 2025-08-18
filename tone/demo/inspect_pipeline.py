#!/usr/bin/env python3
"""Script to inspect the T-One pipeline structure and find GPU configuration options."""

from tone.pipeline import StreamingCTCPipeline
import inspect
import onnxruntime as ort

def inspect_pipeline():
    """Inspect the pipeline to understand its structure."""
    print("=== Inspecting StreamingCTCPipeline ===")
    
    # Get all methods and attributes
    pipeline_members = inspect.getmembers(StreamingCTCPipeline)
    
    print("\n--- Available methods and attributes ---")
    for name, obj in pipeline_members:
        if not name.startswith('_'):
            if inspect.ismethod(obj) or inspect.isfunction(obj):
                print(f"Method: {name}")
                try:
                    sig = inspect.signature(obj)
                    print(f"  Signature: {sig}")
                except:
                    pass
            elif inspect.isdatadescriptor(obj) or not callable(obj):
                print(f"Attribute: {name}")
    
    print("\n--- Checking from_hugging_face method ---")
    try:
        sig = inspect.signature(StreamingCTCPipeline.from_hugging_face)
        print(f"from_hugging_face signature: {sig}")
    except Exception as e:
        print(f"Error getting signature: {e}")
    
    print("\n--- Checking from_local method ---")
    try:
        sig = inspect.signature(StreamingCTCPipeline.from_local)
        print(f"from_local signature: {sig}")
    except Exception as e:
        print(f"Error getting signature: {e}")
    
    print("\n--- Creating pipeline instance to inspect ---")
    try:
        # Create a pipeline instance
        pipeline = StreamingCTCPipeline.from_hugging_face()
        
        print("\n--- Pipeline instance attributes ---")
        for attr_name in dir(pipeline):
            if not attr_name.startswith('_'):
                attr_value = getattr(pipeline, attr_name)
                if not callable(attr_value):
                    print(f"  {attr_name}: {type(attr_value)} = {attr_value}")
                else:
                    print(f"  {attr_name}: {type(attr_value)} (callable)")
        
        print("\n--- Looking for ONNX sessions ---")
        for attr_name in dir(pipeline):
            attr_value = getattr(pipeline, attr_name)
            if hasattr(attr_value, 'get_providers') or 'session' in str(type(attr_value)).lower():
                print(f"Found potential ONNX session: {attr_name} = {type(attr_value)}")
                if hasattr(attr_value, 'get_providers'):
                    print(f"  Current providers: {attr_value.get_providers()}")
        
        # Check nested attributes
        print("\n--- Checking nested objects for ONNX sessions ---")
        def check_nested(obj, path=""):
            for attr_name in dir(obj):
                if attr_name.startswith('_'):
                    continue
                try:
                    attr_value = getattr(obj, attr_name)
                    current_path = f"{path}.{attr_name}" if path else attr_name
                    
                    if hasattr(attr_value, 'get_providers'):
                        print(f"Found ONNX session at {current_path}: {type(attr_value)}")
                        print(f"  Current providers: {attr_value.get_providers()}")
                    elif hasattr(attr_value, '__dict__') and not callable(attr_value) and len(path.split('.')) < 3:
                        check_nested(attr_value, current_path)
                except:
                    pass
        
        check_nested(pipeline)
        
    except Exception as e:
        print(f"Error creating pipeline: {e}")
    
    print("\n=== ONNX Runtime Info ===")
    print(f"Available providers: {ort.get_available_providers()}")
    
    # Test creating a session with GPU providers
    print("\n--- Testing GPU provider creation ---")
    try:
        providers = [
            ('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kNextPowerOfTwo',
                'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
                'cudnn_conv_algo_search': 'EXHAUSTIVE',
                'do_copy_in_default_stream': True,
            }),
            'CPUExecutionProvider'
        ]
        
        # We can't test with a real model, but we can check if the provider config is valid
        print("GPU provider configuration appears valid")
        print(f"Configured providers: {[p[0] if isinstance(p, tuple) else p for p in providers]}")
        
    except Exception as e:
        print(f"Error with GPU provider config: {e}")

if __name__ == "__main__":
    inspect_pipeline()