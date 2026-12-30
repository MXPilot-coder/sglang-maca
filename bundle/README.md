# SGLang-MetaX 0.5.7 on one C500

[English](README.md) · [简体中文](README.zh-CN.md)

## Migration scope

The deployment runs pinned Qwen3-0.6B in BF16 with Triton attention and deterministic inference. It includes the compatibility patch, modified source, installation and evaluation code, and measured GPU results.

- Pinned upstream: [0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a](https://github.com/MetaX-MACA/sglang/tree/0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a)
- Evaluation, test fixtures and pass criteria: [EVALUATION.md](EVALUATION.md)
- [migration.patch](migration.patch)
- [evaluation.json](evaluation.json)
- [evaluate.py](evaluate.py)
- [LICENSE](LICENSE)
- [install.sh.txt](install.sh.txt)
- [download_model.py](download_model.py)
- [run_trial.py](run_trial.py)
- [python-packages.json](python-packages.json)
- [python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py](python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py)
- [python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py](python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py)
- [python/sglang/srt/layers/torchao_utils.py](python/sglang/srt/layers/torchao_utils.py)

## Coverage limits

The trial covers a single dense model and a 2,048-token configured context. FP8, long-context performance, sustained throughput and multi-GPU run separately.
