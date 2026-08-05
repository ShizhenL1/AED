from __future__ import annotations

import math

import torch

from .trainer_base import AdaptiveLambdaMiniLLMTrainer


class LinearLambdaFullVocabMiniLLMTrainer(AdaptiveLambdaMiniLLMTrainer):
    """Exact full-vocabulary adaptive RKL with a linear entropy-derived lambda.

    Entropy and loss are both computed over the complete vocabulary in one pass.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.lambda_entropy_mode != "full":
            raise ValueError(
                "Full-vocabulary trainer requires lambda_entropy_mode='full'; "
                "entropy and RKL loss must both use the full vocabulary."
            )
        self.full_vocab_size = 0
        self.full_vocab_log_size = 0.0
        self._full_vocab_config_logged = False

    def _compute_lambdas(self, entropy: torch.Tensor) -> torch.Tensor:
        if bool(self.args.use_fixed_lambda):
            return torch.full_like(entropy, float(self.args.fixed_lambda))
        if self.full_vocab_log_size <= 0.0:
            raise ValueError("full-vocabulary entropy normalizer is not initialized.")
        if not self._full_vocab_config_logged and getattr(self.accelerator, "is_main_process", True):
            print(
                "LINEAR_FULL_VOCAB_LAMBDA "
                f"formula=lambda_t=1-H_t/log({self.full_vocab_size}) "
                f"vocab={self.full_vocab_size} "
                f"normalizer={self.full_vocab_log_size:.12f} "
                "entropy=teacher_full_shannon "
                "loss=student_full_vocab_rkl "
                "lambda_clamp=False",
                flush=True,
            )
            self._full_vocab_config_logged = True
        return 1.0 - entropy / self.full_vocab_log_size

    def _full_vocab_entropy(self, teacher_logits: torch.Tensor, teacher_log_z: torch.Tensor) -> torch.Tensor:
        """Compute exact Shannon entropy over the complete vocabulary."""
        teacher_log_probs = teacher_logits.float() - teacher_log_z.unsqueeze(-1)
        teacher_probs = teacher_log_probs.exp()
        return -(teacher_probs * teacher_log_probs).sum(dim=-1)

    def _full_vocab_rkl(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_log_z: torch.Tensor,
        teacher_log_z: torch.Tensor,
        lambdas: torch.Tensor,
    ) -> torch.Tensor:
        """Exact full-vocabulary sum_v p_s(v)[(1-lambda)log p_s(v)-lambda log p_t(v)]."""
        lambda_expanded = lambdas.unsqueeze(-1)
        student_log_probs = student_logits.float() - student_log_z.unsqueeze(-1)
        teacher_log_probs = teacher_logits.float() - teacher_log_z.unsqueeze(-1)
        student_probs = student_log_probs.exp()
        return (
            student_probs
            * ((1.0 - lambda_expanded) * student_log_probs - lambda_expanded * teacher_log_probs)
        ).sum(dim=-1)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._log_stage(
            "compute_loss_start",
            prompt_shape=list(inputs["prompt_ids"].shape),
            completion_shape=list(inputs["completion_ids"].shape),
        )
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        student_outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        self._log_stage("student_forward_done", input_shape=list(input_ids.shape))
        self.teacher_model.eval()
        with torch.no_grad():
            teacher_outputs = self.teacher_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        self._log_stage("teacher_forward_done")

        prompt_length = prompt_ids.shape[1]
        scale = float(max(self.distill_temperature, 1e-6))
        student_logits = student_outputs.logits[:, prompt_length - 1 : -1, :] / scale
        teacher_logits = teacher_outputs.logits[:, prompt_length - 1 : -1, :] / scale
        if student_logits.shape[:2] != teacher_logits.shape[:2]:
            raise ValueError(
                "Student and teacher logits must have identical batch and sequence shapes; "
                f"got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}."
            )
        if student_logits.size(1) != completion_mask.size(1):
            raise RuntimeError(
                "Completion-mask length does not match the next-token logits length: "
                f"{completion_mask.size(1)} versus {student_logits.size(1)}."
            )
        if student_logits.size(-1) != teacher_logits.size(-1):
            raise ValueError("Student and teacher vocabulary sizes must match for full-vocabulary RKL.")
        self.full_vocab_size = int(teacher_logits.size(-1))
        if self.full_vocab_size <= 1:
            raise ValueError("Vocabulary size must exceed one for normalized full-vocabulary entropy.")
        self.full_vocab_log_size = math.log(self.full_vocab_size)

        mask = completion_mask.bool()
        student_log_z = torch.logsumexp(student_logits.float(), dim=-1)
        teacher_log_z = torch.logsumexp(teacher_logits.float(), dim=-1)
        entropy = self._full_vocab_entropy(teacher_logits, teacher_log_z)
        lambdas = self._compute_lambdas(entropy)
        per_token_loss = self._full_vocab_rkl(
            student_logits, teacher_logits, student_log_z, teacher_log_z, lambdas
        )
        self._log_stage(
            "full_vocab_done",
            teacher_vocab=self.full_vocab_size,
            token_count=int(mask.sum().item()),
        )

        mask_float = mask.float()
        valid_token_count = mask_float.sum().clamp(min=1.0)
        masked_lambda_mean = (lambdas * mask_float).sum() / valid_token_count
        masked_entropy_mean = (entropy * mask_float).sum() / valid_token_count
        per_seq_len = mask_float.sum(dim=1).clamp(min=1.0)
        per_seq_loss = (per_token_loss * mask_float).sum(dim=1) / per_seq_len
        loss = per_seq_loss.mean()
        self._log_stage(
            "loss_computed",
            loss=float(loss.detach().item()),
            lambda_mean=float(masked_lambda_mean.detach().item()),
            entropy_mean=float(masked_entropy_mean.detach().item()),
        )
        if self.state.global_step % max(self.args.logging_steps, 1) == 0:
            self.log(
                {
                    "train/loss_adaptive_rkl": loss.detach().item(),
                    "train/lambda_mean": masked_lambda_mean.detach().item(),
                    "train/entropy_mean": masked_entropy_mean.detach().item(),
                    "train/seq_len_mean": per_seq_len.detach().mean().item(),
                    "train/num_generations": int(self.args.num_generations),
                }
            )
            self._log_stage("trainer_log_done")
        from trl.trainer.utils import empty_cache

        empty_cache()
        self._log_stage("empty_cache_done")
        return (loss, student_outputs) if return_outputs else loss
