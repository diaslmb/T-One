CODE = tone

.PHONY: install
install:
	poetry install -E demo

.PHONY: install-gpu
install-gpu:
	# Install with CUDA support
	poetry install -E demo
	# Install PyTorch with CUDA (adjust version as needed)
	poetry run pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
	# Install transformers for GPU model loading
	poetry run pip install transformers accelerate

.PHONY: install-cpu
install-cpu:
	# Install CPU-only version
	poetry install -E demo
	poetry run pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

.PHONY: check-gpu
check-gpu:
	@echo "Checking GPU availability..."
	@python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA devices: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else None"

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
	DEVICE=auto USE_GPU=true poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: up_prod
up_prod:
	poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app

.PHONY: up_prod_gpu
up_prod_gpu:
	# Run in production with GPU settings
	DEVICE=auto USE_GPU=true poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app