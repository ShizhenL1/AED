from __future__ import annotations

import torch

from .trainer_base import AdaptiveLambdaMiniLLMTrainer


class FixedLambdaMiniLLMTrainer(AdaptiveLambdaMiniLLMTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_lambda = float(self.args.fixed_lambda)
        if not 0.0 <= self.fixed_lambda <= 1.0:
            raise ValueError("fixed_lambda must be in [0, 1].")

    def _compute_lambdas(self, entropy: torch.Tensor) -> torch.Tensor:
        return torch.full_like(entropy, self.fixed_lambda)

    def _compute_entropy(
        self,
        teacher_logits: torch.Tensor,
        teacher_topk_probs: torch.Tensor,
        teacher_topk_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        return teacher_topk_log_probs.new_zeros(teacher_topk_log_probs.shape[:-1])
