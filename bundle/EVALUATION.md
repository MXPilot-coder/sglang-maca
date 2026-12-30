# SGLang-MetaX 0.5.7 on one C500 · Evaluation

[English](EVALUATION.md) · [简体中文](EVALUATION.zh-CN.md)

## Test inputs

Two fixed chat prompts cover arithmetic and short generation. The pinned Qwen3-0.6B revision and all file hashes are listed in model-manifest.json.

- Machine-readable test manifest: [test-suite.json](test-suite.json)
- Evaluator: [evaluate.py](evaluate.py)
- Raw results: [evaluation.json](evaluation.json)

## How to evaluate

Run on Linux x86-64 with one C500, MACA 3.3.0.15 and Python 3.10 with mcPyTorch 2.8.0+metax3.3.0.2. Set MODEL_DIR to the complete snapshot described in the manifest. If needed, fetch it with `./runtime/venv/bin/python download_model.py "$MODEL_DIR"`. Use fresh runtime and output paths.

```sh
bash install.sh.txt ./runtime
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python run_trial.py --model-dir "$MODEL_DIR" --out ./trial --deterministic
```

## Pass criteria

- `model_snapshot` — All eight model files match the pinned sizes and hashes.
- `models` — The model list advertises the exact Qwen3 ID.
- `completion_first` — The arithmetic response includes the expected answer and valid token totals.
- `completion_second` — The second request returns text with valid token totals.
- `stream_consistency` — SSE text and finish reason match the serial response, with a [DONE] event.
- `parallel_consistency` — Two simultaneous requests match their respective serial outputs verbatim.
- `unknown_model` — Unknown-model lookup returns a structured 404.
- `engine_metrics` — The SGLang generation-token counter is positive.
- `gpu_execution` — mx-smi attributes VRAM to the actual SGLang process tree.

## Coverage limits

The trial covers a single dense model and a 2,048-token configured context. FP8, long-context performance, sustained throughput and multi-GPU run separately.
