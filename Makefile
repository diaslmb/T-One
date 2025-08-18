CODE = tone

.PHONY: install
install:
	poetry install -E demo

.PHONY: lint
lint:
	# check package version
	poetry run python -c "import tone as a; exit(a.__version__ != \"`poetry version -s`\")"
	poetry check --lock
	# python linters
	poetry run ruff check $(CODE)
	poetry run ruff format --check $(CODE)

.PHONY: format
format:
	poetry run ruff format $(CODE)
	poetry run ruff check --fix $(CODE)

.PHONY: up_dev
up_dev:
	poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: shell
shell:
	poetry shell

.PHONY: up_dev_gpu
up_dev_gpu:
	USE_GPU=true poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: up_dev_cpu
up_dev_cpu:
	USE_GPU=false poetry run uvicorn --host 0.0.0.0 --port 8080 tone.demo.website:app --reload

.PHONY: install_gpu
install_gpu:
	poetry remove onnxruntime || true
	poetry add onnxruntime-gpu python-multipart
	poetry install -E demo