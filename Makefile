CODE = tone

.PHONY: install
install:
	poetry install -E demo

.PHONY: install-gpu
install-gpu:
	# Install with GPU support for ONNX Runtime
	poetry install -E demo
	# Install ONNX Runtime with GPU support (CUDA)
	poetry run pip install onnxruntime-gpu
	# Install PyTorch with CUDA (optional, for additional GPU utilities)
	poetry run pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
	# Install transformers for model loading (optional)
	poetry run pip install transformers accelerate

.PHONY: install-cpu
install-cpu:
	# Install CPU-only version
	poetry install -E demo
	poetry run pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

.PHONY: check-gpu
check-gpu:
	@echo "Checking GPU availability..."
	@echo "=== PyTorch GPU Check ==="
	@poetry run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else None"
	@echo "=== ONNX Runtime GPU Check ==="
	@poetry run python -c "import onnxruntime as ort; print(f'Available providers: {ort.get_available_providers()}'); print(f'CUDA provider available: {\"CUDAExecutionProvider\" in ort.get_available_providers()}')"

.PHONY: check-system
check-system:
	@echo "System Information:"
	@echo "=== NVIDIA Driver ==="
	@nvidia-smi || echo "NVIDIA driver not found"
	@echo "=== CUDA Version ==="
	@nvcc --version || echo "CUDA not found in PATH"
	@echo "=== Python Packages ==="
	@poetry run pip list | grep -E "(torch|onnx|cuda)" || echo "No GPU packages found"

.PHONY: lint
lint:
	# check package version
	python -c "import tone as a; exit(a.__version__ != \"`poetry version -s`\")"
	poetry check --lock
	# python linters
	ruff check $(CODE)
	ruff format --check $(CODE)

.PHONY: format
format:
	ruff format $(CODE)
	ruff check --fix $(CODE)

.PHONY: up_dev
up_dev:
	poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: up_dev_gpu
up_dev_gpu:
	# Run with GPU settings
	DEVICE=cuda USE_GPU=true poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: up_prod
up_prod:
	poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app

.PHONY: up_prod_gpu
up_prod_gpu:
	# Run in production with GPU settings
	DEVICE=cuda USE_GPU=true poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app

.PHONY: test-gpu
test-gpu:
	# Test GPU pipeline creation
	DEVICE=cuda USE_GPU=true poetry run python -c "from tone.pipeline_gpu_fixed import create_pipeline; p = create_pipeline(device='cuda', use_gpu=True); print('GPU pipeline created successfully:', p.get_device_info() if hasattr(p, 'get_device_info') else 'No device info')"

.PHONY: test-onnx-gpu
test-onnx-gpu:
	# Test ONNX Runtime GPU functionality
	@echo "Testing ONNX Runtime GPU support..."
	@poetry run python -c "import onnxruntime as ort; import numpy as np; print('ONNX Runtime providers:', ort.get_available_providers()); sess = ort.InferenceSession('dummy', providers=['CUDAExecutionProvider']) if 'CUDAExecutionProvider' in ort.get_available_providers() else None; print('GPU provider test: PASSED' if sess or 'CUDAExecutionProvider' in ort.get_available_providers() else 'GPU provider test: FAILED')"