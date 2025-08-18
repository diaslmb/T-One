"""GPU enablement patch for StreamingCTCPipeline."""

import os
from pathlib import Path
from typing import Any, List, Union
import numpy as np

def patch_onnx_sessions_for_gpu(pipeline_obj: Any, execution_providers: List[Union[str, tuple]]) -> None:
    """
    Recursively patch ONNX InferenceSession objects in a pipeline to use GPU.
    
    This function searches through the pipeline object and its attributes
    to find ONNX InferenceSession objects and recreates them with GPU providers.
    """
    try:
        import onnxruntime as ort
        
        def recreate_session_with_providers(session_obj, providers):
            """Recreate an ONNX session with new providers."""
            if hasattr(session_obj, '_model_path') and session_obj._model_path:
                # If we have the model path, recreate from file
                model_path = session_obj._model_path
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                return ort.InferenceSession(model_path, providers=providers, sess_options=session_options)
            elif hasattr(session_obj, '_model_bytes'):
                # If we have model bytes, recreate from bytes
                model_bytes = session_obj._model_bytes
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                return ort.InferenceSession(model_bytes, providers=providers, sess_options=session_options)
            else:
                print(f"Warning: Cannot recreate session for {session_obj}, no model path or bytes found")
                return session_obj
        
        def patch_object_recursively(obj, providers, visited=None):
            """Recursively search and patch ONNX sessions."""
            if visited is None:
                visited = set()
            
            if id(obj) in visited:
                return obj
            visited.add(id(obj))
            
            # Check if this is an ONNX InferenceSession
            if hasattr(obj, 'run') and hasattr(obj, 'get_providers') and hasattr(obj, 'get_inputs'):
                try:
                    current_providers = obj.get_providers()
                    print(f"Found ONNX session with providers: {current_providers}")
                    
                    # Check if we need to update providers
                    desired_providers = [p[0] if isinstance(p, tuple) else p for p in providers]
                    if current_providers != desired_providers:
                        print(f"Updating providers from {current_providers} to {desired_providers}")
                        # Try to recreate with new providers
                        new_session = recreate_session_with_providers(obj, providers)
                        return new_session
                    else:
                        print("Session already has correct providers")
                        return obj
                except Exception as e:
                    print(f"Error updating ONNX session: {e}")
                    return obj
            
            # Recursively check attributes
            if hasattr(obj, '__dict__'):
                for attr_name, attr_value in obj.__dict__.items():
                    if not attr_name.startswith('_'):  # Skip private attributes
                        try:
                            new_value = patch_object_recursively(attr_value, providers, visited)
                            if new_value != attr_value:
                                setattr(obj, attr_name, new_value)
                                print(f"Updated {attr_name} in {type(obj).__name__}")
                        except Exception as e:
                            print(f"Error patching attribute {attr_name}: {e}")
                            continue
            
            # Check if it's a list or tuple
            if isinstance(obj, (list, tuple)):
                try:
                    new_items = []
                    changed = False
                    for item in obj:
                        new_item = patch_object_recursively(item, providers, visited)
                        new_items.append(new_item)
                        if new_item != item:
                            changed = True
                    
                    if changed:
                        return type(obj)(new_items)
                except Exception as e:
                    print(f"Error patching list/tuple: {e}")
            
            return obj
        
        print("Patching pipeline for GPU usage...")
        patched_pipeline = patch_object_recursively(pipeline_obj, execution_providers)
        print("Pipeline patching complete")
        return patched_pipeline
        
    except Exception as e:
        print(f"Error in patch_onnx_sessions_for_gpu: {e}")
        return pipeline_obj


def force_gpu_usage_with_model_reload(pipeline_obj: Any, execution_providers: List[Union[str, tuple]]) -> Any:
    """
    Alternative approach: Try to find and reload model files with GPU providers.
    """
    try:
        import onnxruntime as ort
        from pathlib import Path
        
        # Common model file extensions
        model_extensions = ['.onnx', '.pb', '.tflite']
        
        # Search for model files in the pipeline's directory structure
        def find_model_files(obj, visited=None):
            if visited is None:
                visited = set()
            
            if id(obj) in visited:
                return []
            visited.add(id(obj))
            
            model_files = []
            
            if hasattr(obj, '__dict__'):
                for attr_name, attr_value in obj.__dict__.items():
                    # Check if attribute contains file paths
                    if isinstance(attr_value, (str, Path)):
                        path_obj = Path(str(attr_value))
                        if path_obj.exists() and path_obj.suffix.lower() in model_extensions:
                            model_files.append((attr_name, str(path_obj)))
                            print(f"Found model file: {attr_name} -> {path_obj}")
                    
                    # Recursively search in nested objects
                    elif hasattr(attr_value, '__dict__') or isinstance(attr_value, (list, tuple)):
                        model_files.extend(find_model_files(attr_value, visited))
            
            return model_files
        
        model_files = find_model_files(pipeline_obj)
        print(f"Found {len(model_files)} model files")
        
        # Try to create new sessions with GPU providers
        for attr_name, model_path in model_files:
            try:
                print(f"Attempting to load {model_path} with GPU providers...")
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                gpu_session = ort.InferenceSession(
                    model_path, 
                    providers=execution_providers,
                    sess_options=session_options
                )
                
                print(f"Successfully created GPU session for {model_path}")
                print(f"Active providers: {gpu_session.get_providers()}")
                
                # Try to replace the session in the pipeline
                # This is a heuristic approach - might need adjustment based on actual pipeline structure
                current_obj = pipeline_obj
                for part in attr_name.split('.'):
                    if hasattr(current_obj, part):
                        if '.' not in attr_name:  # Last part
                            setattr(current_obj, part, gpu_session)
                            print(f"Replaced {part} with GPU session")
                        else:
                            current_obj = getattr(current_obj, part)
                
            except Exception as e:
                print(f"Failed to create GPU session for {model_path}: {e}")
                continue
        
        return pipeline_obj
        
    except Exception as e:
        print(f"Error in force_gpu_usage_with_model_reload: {e}")
        return pipeline_obj


def verify_gpu_usage(pipeline_obj: Any) -> dict:
    """Verify that GPU is actually being used by the pipeline."""
    try:
        import onnxruntime as ort
        
        gpu_sessions = []
        
        def find_sessions(obj, visited=None):
            if visited is None:
                visited = set()
            
            if id(obj) in visited:
                return
            visited.add(id(obj))
            
            # Check if this is an ONNX InferenceSession
            if hasattr(obj, 'run') and hasattr(obj, 'get_providers'):
                providers = obj.get_providers()
                gpu_sessions.append({
                    'object': str(type(obj).__name__),
                    'providers': providers,
                    'using_gpu': any('CUDA' in p or 'Tensorrt' in p for p in providers)
                })
            
            # Recursively check attributes
            if hasattr(obj, '__dict__'):
                for attr_value in obj.__dict__.values():
                    find_sessions(attr_value, visited)
            
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    find_sessions(item, visited)
        
        find_sessions(pipeline_obj)
        
        return {
            'total_sessions': len(gpu_sessions),
            'sessions': gpu_sessions,
            'gpu_enabled': any(session['using_gpu'] for session in gpu_sessions)
        }
        
    except Exception as e:
        return {'error': str(e)}