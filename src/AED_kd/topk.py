from __future__ import annotations

import math

import torch

from .trainer_base import AdaptiveLambdaMiniLLMTrainer


class LinearLambdaTopKMiniLLMTrainer(AdaptiveLambdaMiniLLMTrainer):
    """Linear lambda from normalized teacher top-k entropy without clamping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.lambda_entropy_mode != "topk":
            raise ValueError("Top-k trainer requires lambda_entropy_mode='topk'; entropy and RKL loss must both use top-k.")
        self.lambda_topk_size = 0
        self.lambda_log_topk = 0.0
        self._linear_lambda_config_logged = False

    def _compute_entropy(
        self,
        teacher_logits: torch.Tensor,
        teacher_topk_probs: torch.Tensor,
        teacher_topk_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        if self.lambda_entropy_mode != "topk":
            raise ValueError("Linear top-k lambda requires lambda_entropy_mode='topk'.")

        self.lambda_topk_size = int(teacher_topk_probs.size(-1))
        if self.lambda_topk_size <= 1:
            raise ValueError("teacher top-k must be greater than 1 for linear lambda normalization.")

        self.lambda_log_topk = math.log(self.lambda_topk_size)
        # Work in fp32: the entropy determines lambda directly, so bf16 rounding
        # should not perturb the linear mapping.
        normalized_probs = teacher_topk_probs.float()
        tiny = torch.finfo(normalized_probs.dtype).tiny
        normalized_probs = normalized_probs / normalized_probs.sum(dim=-1, keepdim=True).clamp_min(tiny)
        normalized_log_probs = normalized_probs.clamp_min(tiny).log()
        return -(normalized_probs * normalized_log_probs).sum(dim=-1)

    def _compute_lambdas(self, entropy: torch.Tensor) -> torch.Tensor:
        if self.lambda_log_topk <= 0.0:
            raise ValueError("lambda log(top-k) normalizer is not initialized.")
        if not self._linear_lambda_config_logged and getattr(self.accelerator, "is_main_process", True):
            print(
                "LINEAR_TOPK_LAMBDA "
                f"formula=lambda_t=1-H_t/log({self.lambda_topk_size}) "
                f"topk={self.lambda_topk_size} "
                f"normalizer={self.lambda_log_topk:.12f} "
                "entropy=normalized_teacher_topk_shannon "
                "lambda_clamp=False",
                flush=True,
            )
            self._linear_lambda_config_logged = True
        return 1.0 - entropy / self.lambda_log_topk
