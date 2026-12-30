# SGLang-MetaX · MetaX C500

[English](README.md) · [简体中文](README.zh-CN.md) · [Evaluation and replay](bundle/EVALUATION.md) · [MXPilot](https://github.com/MXPilot-coder/mxpilot)

**Single-device BF16 Qwen3 inference with Triton attention**

Uses the MetaX upstream fork, one dense model and a 2,048-token context configuration. Long-context performance is untested.

> Historical experiment. This release is outside the audited E2/E3 count.

## Check your copy

Install Git and Python 3.10 or later. Verification after cloning works offline without a model or GPU.

```bash
git clone https://github.com/MXPilot-coder/sglang-maca.git
cd sglang-maca
python3 -IB verify.py
```

An `OK` line confirms the file checksums. This command does not run inference.

## Follow the experiment

|Task|Files|
|---|---|
|Implementation and replay inputs|[migration.patch](bundle/migration.patch) · [model-manifest.json](bundle/model-manifest.json) · [run_trial.py](bundle/run_trial.py)|
|Inputs and criteria|[test-suite.json](bundle/test-suite.json) · [EVALUATION.md](bundle/EVALUATION.md)|
|Evaluator|[evaluate.py](bundle/evaluate.py)|
|Saved result|[evaluation.json](bundle/evaluation.json)|
|Experiment notes|[README.md](bundle/README.md) · [release.json](release.json)|

## Replay on MetaX hardware

From the project directory, copy the bundle before replay so the saved evidence stays intact. Use Bash and an unused destination.

```bash
work=$(mktemp -d)
cp -R bundle "$work/run" && cd "$work/run"
```

In this copy, follow [the evaluation guide](bundle/EVALUATION.md) to prepare the toolchain, dependencies and pinned inputs, then run the documented commands. Treat the copy as the delivery root. Obtain required external weights and vendor SDKs separately.

Upstream · [MetaX-MACA/sglang @ 0900c2e1cb5c](https://github.com/MetaX-MACA/sglang/tree/0900c2e1cb5cea1ef75a3e8ed31c016a51830e5a) · [Apache-2.0](bundle/LICENSE)
