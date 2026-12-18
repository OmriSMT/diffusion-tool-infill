# Notes for Claude

Read DESIGN.md first: it holds every decision and the open checks.
Keep it simple. Do not change templates, extraction or decoding defaults after test runs start.
One environment: requirements.txt (requirements-fastdllm.txt only if Fast-dLLM v2 needs transformers 4.53.1).
Run tests: python tests/test_cpu.py
