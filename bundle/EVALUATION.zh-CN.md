# 单张沐曦 C500 适配 SGLang-MetaX 0.5.7 · 评测

[English](EVALUATION.md) · [简体中文](EVALUATION.zh-CN.md)

## 测试输入

两条固定提示词覆盖算术和简短生成。model-manifest.json 记录 Qwen3-0.6B 的固定版本和所有文件摘要。

- 机器可读测试清单: [test-suite.json](test-suite.json)
- 评测入口: [evaluate.py](evaluate.py)
- 原始结果: [evaluation.json](evaluation.json)

## 如何评测

使用 Linux x86-64、单张 C500、MACA 3.3.0.15，以及已安装 mcPyTorch 2.8.0+metax3.3.0.2 的 Python 3.10。MODEL_DIR 指向清单要求的完整模型目录，可用 `./runtime/venv/bin/python download_model.py "$MODEL_DIR"` 下载。运行环境和验收输出使用新目录。

```sh
bash install.sh.txt ./runtime
MACA_HOME=/opt/maca MACA_PATH=/opt/maca ./runtime/venv/bin/python run_trial.py --model-dir "$MODEL_DIR" --out ./trial --deterministic
```

## 通过标准

- `model_snapshot` — 8 个模型文件的大小和摘要一致。
- `models` — 模型列表返回准确的 Qwen3 ID。
- `completion_first` — 算术应答包含预期结果，且 token 统计自洽。
- `completion_second` — 第二条请求返回有效文本，且 token 统计自洽。
- `stream_consistency` — SSE 文本和结束原因与串行应答一致，且包含 [DONE]。
- `parallel_consistency` — 两条并发请求的文本分别与串行输出逐字一致。
- `unknown_model` — 查询未知模型返回结构化 404。
- `engine_metrics` — SGLang 生成 token 计数为正。
- `gpu_execution` — mx-smi 将显存占用归属到本次 SGLang 服务进程树。

## 覆盖限制

本轮覆盖单个稠密模型，配置上下文上限为 2,048 token。FP8、长上下文性能、持续吞吐和多卡需分别测试。
