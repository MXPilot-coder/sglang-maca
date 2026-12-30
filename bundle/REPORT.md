# SGLang-MetaX · SSH clean rebuild

The pinned release was patched and rebuilt in a fresh Python environment. The independent evaluator ran Qwen3-0.6B BF16 with Triton attention and deterministic inference on one C500. All nine checks passed. The SGLang scheduler used 12,946 MiB, including runtime reservations.

本轮通过 SSH 在独立环境重新构建 SGLang-MetaX，使用固定 Qwen3-0.6B 在单张 C500 上完成九项实测。详细结果、计算环境和复跑命令见评测文档。
