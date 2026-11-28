# Experiments — Phase 0
## FE-P0-001 — architecture / tests
- Seed 42; command: `python -m pytest -q`; 10 passed. Actual log: reports/unit_tests.log.
- Command: `python -m src.export.to_onnx --stats-only`; actual numbers in reports/architecture.csv. Environment in reports/architecture_environment.json.
- Result S 75920 / 8949328, M 232568 / 23209904, L 610480 / 55996656 (params / MACs, convolution and linear only).
- Host CPU only; not a Pi benchmark.
## FE-P0-002 — ONNX dependency setup
- `python -m pip install onnx==1.17.0 onnxruntime==1.20.1 --disable-pip-version-check --retries 0 --timeout 5` failed (no matching distribution in accessible environment). Log reports/dependency_attempt.log.
- Export and PTQ not run; Colab execution required. TFLite and ncnn converters also not run. No performance or accuracy results.
## FE-P0-003 — Pi benchmark
- Pending actual Pi execution; no gate pass.
