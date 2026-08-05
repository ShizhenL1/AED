# AED

<p align="center">
  <b>Rethinking Reverse KL as Adaptive Entropy Distillation</b><br>
  <sub>Adaptive Entropy Distillation for autoregressive language models.</sub>
</p>

<p align="center">
  <a href="#paper">📄 Paper</a> &nbsp;|&nbsp; <a href="#citation">📖 BibTeX</a>
</p>

AED is the official research implementation of **Adaptive Entropy Distillation**. It distills a frozen teacher into a trainable student with token-wise, uncertainty-aware reverse-KL supervision on student-generated completions.

**Objective variants.** `full` computes both teacher entropy and reverse KL over the complete shared vocabulary. `topk` computes both quantities on the same teacher-selected Top-$k$ support, after renormalizing teacher probabilities on that support. The implementation rejects crossed variants: it never uses full-vocabulary entropy with a Top-$k$ loss, or Top-$k$ entropy with a full-vocabulary loss. AED does not use LoRA or PEFT.

## Repository layout

```
aed-github-version/
├── requirements.txt
├── pyproject.toml
├── scripts/
│   └── train.sh                 # configurable launcher
├── src/AED_kd/
│   ├── __main__.py              # routes full or topk
│   ├── train_full_vocab.py      # full objective entry
│   ├── train_topk.py            # top-k objective entry
│   ├── full_vocab.py            # exact full-vocabulary AED objective
│   ├── topk.py                  # teacher-support top-k AED objective
│   ├── trainer_base.py          # rollout, masks, teacher/student forward
│   ├── data.py                  # DeepMath and Dolly readers
│   └── config.py                # AED arguments
└── results/
    ├── cache/                   # shared Hugging Face, vLLM, Triton caches
    └── <run_name>/              # one experiment output
```

## Installation

Use Linux, Python 3.10+, and a CUDA-capable PyTorch build.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd aed-github-version

conda create -n aed python=3.11 -y
conda activate aed

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

PyTorch and vLLM wheels are CUDA- and platform-specific. Install a mutually compatible wheel set for the target CUDA driver and GPU.

## Data

### Instruction-following benchmarks

Instruction-following SFT and evaluation data: [MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm).

### Mathematical reasoning benchmarks

[MATH](https://huggingface.co/datasets/verl-team/lighteval-MATH-preprocessed) | [AIME 2024](https://github.com/QwenLM/Qwen2.5-Math/blob/main/evaluation/data/aime24/test.jsonl) | [AMC23](https://github.com/QwenLM/Qwen2.5-Math/blob/main/evaluation/data/amc23/test.jsonl) | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

## Models

Instruction-following models: [ToDi](https://github.com/jungseongryong/ToDi).

Mathematical reasoning models: [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [Qwen3-4B-Base-GRPO](https://huggingface.co/lllyx/Qwen3-4B-Base-GRPO).

## Evaluation

SFT and ROUGE-L evaluation use [ToDi](https://github.com/jungseongryong/ToDi).

Mathematical reasoning evaluation uses the reward-scoring code from [verl](https://github.com/verl-project/verl/tree/main/verl/utils/reward_score).

## Quick start

```bash
export STUDENT_MODEL=/path/to/student
export TEACHER_MODEL=/path/to/teacher
export TRAIN_DATA=/path/to/train.jsonl
export DATASET_TYPE=deepmath
export OUTPUT_DIR=results/aed_full_run

export RUN_NAME=aed-full-deepmath
export NUM_EPOCHS=1
export REPORT_TO=swanlab

bash scripts/train.sh
```

The launcher defaults are:

| Setting | Default |
|---|---:|
| `CUDA_VISIBLE_DEVICES` | `0,1` |
| `NUM_PROCESSES` | inferred from visible GPUs |
| `LAMBDA_ENTROPY_MODE` | `full` |
| `MINI_BATCH_SIZE` | `16` |
| `GRAD_ACCUM_STEPS` | `2` |
| `NUM_EPOCHS` | `3` |
| `NUM_GENERATIONS` | `8` |
| `MAX_PROMPT_LENGTH` / `MAX_COMPLETION_LENGTH` | `768` / `256` |
| `REPORT_TO` | `swanlab` |

### Memory-safe full-vocabulary run

Exact full-vocabulary AED is memory intensive. On 24 GB GPUs, `MINI_BATCH_SIZE=16` with eight generations can exceed memory. Start conservatively, then scale after a successful smoke test:

```bash
export MINI_BATCH_SIZE=2
export GRAD_ACCUM_STEPS=16
export NUM_EPOCHS=1
export DUMP_DEBUG_STAGES=True
bash scripts/train.sh
```

Gradient accumulation preserves the effective update batch while reducing activation memory.

### Teacher Top-$k$ mode

```bash
export LAMBDA_ENTROPY_MODE=topk
export TEACHER_TOPK=256
export OUTPUT_DIR=results/aed_topk_run
bash scripts/train.sh
```

`topk` is a distinct AED objective, not a memory-saving switch for the full-vocabulary loss.

## Outputs

Each run is rooted at `OUTPUT_DIR`:

```text
results/<run_name>/
├── command.txt                       # resolved launcher command
├── train.log                         # training stdout/stderr
├── launcher.log                      # present for a nohup-style launch
├── sampled_completions.rank*.jsonl   # sampled rollouts per rank
├── debug_stages.rank*.jsonl          # DUMP_DEBUG_STAGES=True only
├── checkpoint-<global_step>/         # epoch recovery checkpoints
└── <final model files>               # trainer.save_model() output
```

There is no validation split, no `eval_loss`, no best-checkpoint ranking, and no automatic best-model reload. The final model is the model produced after the requested training schedule.

## Experiment tracking

SwanLab is the default reporting backend.

```bash
export REPORT_TO=swanlab   # default
export REPORT_TO=none      # disable external reporting
```

Use `RUN_NAME` to name a run and `PROJECT_NAME` to group runs. Configure SwanLab authentication before launching a tracked experiment.

## Paper

The paper link will be added upon public release.

## Citation

If you use AED, please cite the accompanying paper.

```bibtex
@article{aed_2026,
  title   = {Rethinking Reverse KL as Adaptive Entropy Distillation},
  author  = {Anonymous},
  journal = {arXiv preprint},
  year    = {2026}
}
```

Replace the placeholder author list and add the arXiv identifier when the paper is public.

## License

A license has not yet been selected. Add a `LICENSE` file before public release.

## Acknowledgements

This implementation uses TRL MiniLLM, Accelerate, Transformers, Datasets, vLLM, SwanLab, and the [ToDi](https://github.com/jungseongryong/ToDi) SFT/evaluation codebase.
