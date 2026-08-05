import os
import sys
from dataclasses import dataclass, field


def _setup_runtime_env() -> tuple[str, str]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    repo_root = os.path.dirname(base_dir)
    vendor_vllm_root = os.path.join(base_dir, ".vendor_vllm112")
    cache_root = os.path.join(script_dir, "my_cache")
    mpl_root = os.path.join(cache_root, "matplotlib")
    vllm_root = os.path.join(cache_root, "vllm")
    triton_root = os.path.join(cache_root, "triton")
    hf_root = os.path.join(cache_root, "huggingface")
    hf_datasets_root = os.path.join(hf_root, "datasets")
    hf_hub_root = os.path.join(hf_root, "hub")

    for directory in (cache_root, mpl_root, vllm_root, triton_root, hf_root, hf_datasets_root, hf_hub_root):
        os.makedirs(directory, exist_ok=True)

    os.environ.setdefault("XDG_CACHE_HOME", cache_root)
    os.environ.setdefault("MPLCONFIGDIR", mpl_root)
    os.environ.setdefault("VLLM_CACHE_ROOT", vllm_root)
    os.environ.setdefault("TRITON_CACHE_DIR", triton_root)
    os.environ.setdefault("HF_HOME", hf_root)
    os.environ.setdefault("HF_DATASETS_CACHE", hf_datasets_root)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hf_hub_root)
    os.environ.setdefault("VLLM_DO_NOT_TRACK", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

    if os.path.isdir(vendor_vllm_root) and vendor_vllm_root not in sys.path:
        sys.path.insert(0, vendor_vllm_root)
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    return script_dir, repo_root


def _bind_cuda_device_from_env() -> None:
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_device(int(local_rank))


SCRIPT_DIR, REPO_ROOT = _setup_runtime_env()


@dataclass
class RunConfig:
    model_name_or_path: str = field(metadata={"help": "Student model path."})
    teacher_model_path: str = field(metadata={"help": "Teacher model path."})
    dataset_train_path: str = field(metadata={"help": "Train json/jsonl path."})
    dataset_type: str = field(default="dolly", metadata={"help": "dolly or deepmath"})
    project_name: str = field(default="AED-kd", metadata={"help": "Logging project name."})


def main() -> None:
    _bind_cuda_device_from_env()

    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

    from .config import AdaptiveLambdaMiniLLMConfig
    from .data import load_prompt_dataset
    from .fixed import FixedLambdaMiniLLMTrainer
    from .topk import LinearLambdaTopKMiniLLMTrainer

    parser = HfArgumentParser((RunConfig, AdaptiveLambdaMiniLLMConfig))
    run_cfg, train_cfg = parser.parse_args_into_dataclasses()
    if train_cfg.lambda_entropy_mode != "topk":
        raise ValueError("This experiment requires --lambda_entropy_mode topk.")
    if int(train_cfg.teacher_topk) <= 1:
        raise ValueError("This experiment requires --teacher_topk greater than 1.")

    tokenizer = AutoTokenizer.from_pretrained(run_cfg.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    with train_cfg.main_process_first(desc="load prompt datasets"):
        train_dataset = load_prompt_dataset(run_cfg.dataset_train_path, run_cfg.dataset_type, tokenizer)

    model_dtype = torch.bfloat16 if train_cfg.bf16 else None
    student = AutoModelForCausalLM.from_pretrained(
        run_cfg.model_name_or_path,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        run_cfg.teacher_model_path,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    train_cfg.remove_unused_columns = False
    train_cfg.project = run_cfg.project_name
    train_cfg.rkl_advantage = False
    train_cfg.single_step_decomposition = False
    train_cfg.beta = 0.0
    trainer_cls = FixedLambdaMiniLLMTrainer if train_cfg.use_fixed_lambda else LinearLambdaTopKMiniLLMTrainer
    trainer = trainer_cls(
        model=student,
        teacher_model=teacher,
        args=train_cfg,
        processing_class=tokenizer,
        train_dataset=train_dataset,
    )

    try:
        trainer.train()
        trainer.save_model()
    finally:
        if dist.is_available() and dist.is_initialized():
            trainer.accelerator.wait_for_everyone()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
