from dataclasses import dataclass, field

from trl.experimental.minillm import MiniLLMConfig


@dataclass
class AdaptiveLambdaMiniLLMConfig(MiniLLMConfig):
    tao: float = field(default=1.0, metadata={"help": "Temperature coefficient in lambda=exp(-entropy/tao)."})
    use_fixed_lambda: bool = field(default=False, metadata={"help": "Use fixed lambda instead of adaptive entropy lambda."})
    fixed_lambda: float = field(default=0.5, metadata={"help": "Fixed lambda value used when use_fixed_lambda=True."})
    lambda_h_mean: float = field(
        default=0.0,
        metadata={"help": "Reference H_mean used by sigmoid lambda: sigmoid((H_mean - H(x)) / tao)."},
    )
    use_lambda_clamp: bool = field(
        default=False,
        metadata={"help": "Whether to clamp adaptive lambda values into [lambda_min, lambda_max]."},
    )
    lambda_min: float = field(
        default=0.0,
        metadata={"help": "Minimum lambda after optional clamping."},
    )
    lambda_max: float = field(
        default=1.0,
        metadata={"help": "Maximum lambda after optional clamping."},
    )
    teacher_topk: int = field(default=64, metadata={"help": "Top-k teacher vocabulary used in adaptive RKL."})
    lambda_entropy_mode: str = field(default="topk", metadata={"help": "Entropy source: topk or full."})
    distill_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature applied to student/teacher logits for adaptive RKL."},
    )
    dump_sample_completions: bool = field(
        default=True,
        metadata={"help": "Whether to dump sampled prompt/completion jsonl files into output_dir."},
    )
    sample_log_every_n_steps: int = field(
        default=5,
        metadata={"help": "Dump sampled prompt/completion logs every N global steps."},
    )
    dump_debug_stages: bool = field(
        default=True,
        metadata={"help": "Whether to dump detailed debug stage jsonl files into output_dir."},
    )
    dump_token_stats: bool = field(
        default=False,
        metadata={"help": "Whether to dump per-token student entropy and lambda statistics."},
    )
    token_stats_every_n_steps: int = field(
        default=1,
        metadata={"help": "Dump token statistics every N global steps."},
    )
    token_stats_max_tokens_per_step: int = field(
        default=0,
        metadata={"help": "Maximum valid completion tokens to dump per compute_loss call; <=0 means all tokens."},
    )
    token_stats_include_token_text: bool = field(
        default=False,
        metadata={"help": "Whether to include tokenizer token strings in token statistics jsonl."},
    )
    token_stats_output_dir: str = field(
        default="",
        metadata={"help": "Directory for token statistics jsonl files; defaults to output_dir/token_stats."},
    )

    rkl_advantage: bool = field(
        default=False,
        metadata={"help": "Disabled: we only reuse MiniLLM generation, not the reward/advantage objective."},
    )
    single_step_decomposition: bool = field(
        default=False,
        metadata={"help": "Disabled: adaptive lambda-RKL is the only optimization target."},
    )
    beta: float = field(
        default=0.0,
        metadata={"help": "Disabled reference-model regularization for the direct adaptive RKL objective."},
    )

    def __post_init__(self):
        super().__post_init__()
        if self.teacher_topk < 1:
            raise ValueError("teacher_topk must be >= 1.")
        if self.sample_log_every_n_steps < 1:
            raise ValueError("sample_log_every_n_steps must be >= 1.")
        if self.token_stats_every_n_steps < 1:
            raise ValueError("token_stats_every_n_steps must be >= 1.")
        if not 0.0 <= self.fixed_lambda <= 1.0:
            raise ValueError("fixed_lambda must be in [0, 1].")
        if not 0.0 <= self.lambda_min <= 1.0:
            raise ValueError("lambda_min must be in [0, 1].")
        if not 0.0 <= self.lambda_max <= 1.0:
            raise ValueError("lambda_max must be in [0, 1].")
        if self.lambda_min > self.lambda_max:
            raise ValueError("lambda_min must be <= lambda_max.")
        if self.lambda_entropy_mode not in {"topk", "full"}:
            raise ValueError("lambda_entropy_mode must be one of {'topk', 'full'}.")
