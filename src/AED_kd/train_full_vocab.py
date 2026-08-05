import os
import sys
from dataclasses import dataclass, field


def _setup_runtime_env() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    vendor_vllm_root = os.path.join(base_dir, ".vendor_vllm112")
    cache_root = os.path.join(script_dir, "my_cache")
    for directory in (
        cache_root,
        os.path.join(cache_root, "matplotlib"),
        os.path.join(cache_root, "vllm"),
        os.path.join(cache_root, "triton"),
        os.path.join(cache_root, "huggingface", "datasets"),
        os.path.join(cache_root, "huggingface", "hub"),
    ):
        os.makedirs(directory, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", cache_root)
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(cache_root, "matplotlib"))
    os.environ.setdefault("VLLM_CACHE_ROOT", os.path.join(cache_root, "vllm"))
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(cache_root, "triton"))
    os.environ.setdefault("HF_HOME", os.path.join(cache_root, "huggingface"))
    os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(cache_root, "huggingface", "datasets"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(cache_root, "huggingface", "hub"))
    os.environ.setdefault("VLLM_DO_NOT_TRACK", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    if os.path.isdir(vendor_vllm_root) and vendor_vllm_root not in sys.path:
        sys.path.insert(0, vendor_vllm_root)
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)


def _bind_cuda_device_from_env() -> None:
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(int(local_rank))


_setup_runtime_env()


@dataclass
class RunConfig:
    model_name_or_path: str = field(metadata={"help": "Student model path."})
    teacher_model_path: str = field(metadata={"help": "Teacher model path."})
    dataset_train_path: str = field(metadata={"help": "Train json/jsonl path."})
    dataset_type: str = field(default="dolly")
    project_name: str = field(default="AED-kd")


def main() -> None:
    _bind_cuda_device_from_env()
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

    from .config import AdaptiveLambdaMiniLLMConfig
    from .data import load_prompt_dataset
    from .full_vocab import LinearLambdaFullVocabMiniLLMTrainer

    parser = HfArgumentParser((RunConfig, AdaptiveLambdaMiniLLMConfig))
    run_cfg, train_cfg = parser.parse_args_into_dataclasses()
    if train_cfg.lambda_entropy_mode != "full":
        raise ValueError("This experiment requires --lambda_entropy_mode full.")
    tokenizer = AutoTokenizer.from_pretrained(run_cfg.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    with train_cfg.main_process_first(desc="load prompt datasets"):
        train_dataset = load_prompt_dataset(run_cfg.dataset_train_path, run_cfg.dataset_type, tokenizer)

    model_dtype = torch.bfloat16 if train_cfg.bf16 else None
    student = AutoModelForCausalLM.from_pretrained(
        run_cfg.model_name_or_path, torch_dtype=model_dtype, trust_remote_code=True
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        run_cfg.teacher_model_path, torch_dtype=model_dtype, trust_remote_code=True
    )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    train_cfg.remove_unused_columns = False
    train_cfg.project = run_cfg.project_name
    train_cfg.rkl_advantage = False
    train_cfg.single_step_decomposition = False
    train_cfg.beta = 0.0
    trainer = LinearLambdaFullVocabMiniLLMTrainer(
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
