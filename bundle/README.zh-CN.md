# 单张沐曦 C500 适配 SGLang-MetaX 0.5.7

[English](README.md) · [简体中文](README.zh-CN.md)

## 迁移范围

使用 BF16、Triton attention 和确定性模式运行固定版本的 Qwen3-0.6B。包含兼容性补丁、改动源码、安装和验收代码及 GPU 实测结果。

- 上游版本: [0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a](https://github.com/MetaX-MACA/sglang/tree/0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a)
- 评测方法、测试集与通过标准: [EVALUATION.zh-CN.md](EVALUATION.zh-CN.md)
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

## 覆盖限制

本轮覆盖单个稠密模型，配置上下文上限为 2,048 token。FP8、长上下文性能、持续吞吐和多卡需分别测试。
