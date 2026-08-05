from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import torch
import torch.nn.functional as F
from transformers import TrainerCallback
from transformers.utils import is_sagemaker_mp_enabled
from transformers.trainer_utils import seed_worker
from trl.experimental.minillm import MiniLLMTrainer
from trl.trainer.utils import empty_cache, pad


class _OptimizerDebugCallback(TrainerCallback):
    def __init__(self, trainer: "AdaptiveLambdaMiniLLMTrainer"):
        self.trainer = trainer

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.trainer._log_stage("pre_optimizer_step")
        return control

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.trainer._log_stage("post_optimizer_step")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.trainer._log_stage("step_end")
        return control


class AdaptiveLambdaMiniLLMTrainer(MiniLLMTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_topk = int(self.args.teacher_topk)
        self.lambda_entropy_mode = self.args.lambda_entropy_mode
        self.distill_temperature = float(self.args.distill_temperature)
        self.dump_sample_completions = bool(getattr(self.args, "dump_sample_completions", False))
        self.sample_log_every_n_steps = int(getattr(self.args, "sample_log_every_n_steps", 5))
        self.dump_debug_stages = bool(getattr(self.args, "dump_debug_stages", False))
        self._sample_log_dir = self.args.output_dir
        self._debug_log_dir = self.args.output_dir
        if self.dump_debug_stages:
            self.add_callback(_OptimizerDebugCallback(self))

    def _get_sample_log_path(self) -> str:
        rank = int(getattr(self.accelerator, "process_index", 0))
        os.makedirs(self._sample_log_dir, exist_ok=True)
        return os.path.join(self._sample_log_dir, f"sampled_completions.rank{rank}.jsonl")

    def _get_debug_log_path(self) -> str:
        rank = int(getattr(self.accelerator, "process_index", 0))
        os.makedirs(self._debug_log_dir, exist_ok=True)
        return os.path.join(self._debug_log_dir, f"debug_stages.rank{rank}.jsonl")

    def _log_stage(self, stage: str, **extra: Any) -> None:
        if not self.dump_debug_stages:
            return
        rank = int(getattr(self.accelerator, "process_index", 0))
        record = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "global_step": int(self.state.global_step),
            "rank": rank,
            "stage": stage,
        }
        record.update(extra)
        with open(self._get_debug_log_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _decode_sequences(self, sequences: list[list[int]]) -> list[str]:
        tokenizer = self.processing_class
        return tokenizer.batch_decode(sequences, skip_special_tokens=True)

    def _write_sample_logs(
        self,
        prompts: list[str],
        prompt_ids_list: list[list[int]],
        completion_ids_list: list[list[int]],
        truncated_flags: list[bool],
    ) -> None:
        if not self.dump_sample_completions:
            return
        if int(self.state.global_step) % self.sample_log_every_n_steps != 0:
            return
        rank = int(getattr(self.accelerator, "process_index", 0))
        prompt_texts = self._decode_sequences(prompt_ids_list)
        completion_texts = self._decode_sequences(completion_ids_list)
        log_path = self._get_sample_log_path()

        with open(log_path, "a", encoding="utf-8") as f:
            for sample_index, (raw_prompt, decoded_prompt, decoded_completion, prompt_ids, completion_ids, is_truncated) in enumerate(
                zip(
                    prompts,
                    prompt_texts,
                    completion_texts,
                    prompt_ids_list,
                    completion_ids_list,
                    truncated_flags,
                )
            ):
                record = {
                    "global_step": int(self.state.global_step),
                    "rank": rank,
                    "sample_index": sample_index,
                    "prompt": decoded_prompt if decoded_prompt else raw_prompt,
                    "completion": decoded_completion,
                    "prompt_token_count": len(prompt_ids),
                    "completion_token_count": len(completion_ids),
                    "is_truncated": bool(is_truncated),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        device = self.accelerator.device

        prompts = [x["prompt"] for x in inputs]
        self._log_stage("generate_start", num_prompts=len(prompts))
        prompt_ids_list, completion_ids_list, _, _, num_items_in_batch, _, _ = self._generate(prompts)
        if not prompt_ids_list:
            raise ValueError("Generation returned an empty prompt batch.")
        if len(prompt_ids_list) != len(completion_ids_list):
            raise ValueError(
                "Generation returned different numbers of prompts and completions: "
                f"{len(prompt_ids_list)} versus {len(completion_ids_list)}."
            )
        if any(len(ids) == 0 for ids in prompt_ids_list):
            raise ValueError("Generation returned an empty tokenized prompt.")
        if any(len(ids) == 0 for ids in completion_ids_list):
            raise ValueError("Generation returned an empty completion.")
        if self.pad_token_id is None:
            raise ValueError("A pad token is required before generating and scoring completions.")
        # Keep the padded batch inside the causal LM position-embedding limit.
        # vLLM returns each prompt separately, whereas the student and teacher
        # forward pass pads prompts and completions to their respective batch
        # maxima. Without this guard, a long prompt combined with another
        # sample's long completion can exceed GPT-2's 1024 positions and cause
        # an asynchronous CUDA device-side assert.
        model_config = getattr(self.model, "config", None)
        max_positions = getattr(model_config, "max_position_embeddings", None)
        if max_positions is None:
            max_positions = getattr(model_config, "n_positions", None)
        if max_positions is not None:
            max_positions = int(max_positions)
            max_completion = max(len(ids) for ids in completion_ids_list)
            allowed_prompt = max_positions - max_completion
            if allowed_prompt < 1:
                raise ValueError(
                    f"Completion length {max_completion} leaves no room in the model context window "
                    f"of {max_positions} tokens."
                )
            prompt_ids_list = [ids[-allowed_prompt:] for ids in prompt_ids_list]
        self._log_stage(
            "generate_done",
            num_prompts=len(prompt_ids_list),
            num_completions=len(completion_ids_list),
            num_items_in_batch=int(num_items_in_batch),
        )

        prompt_ids = [torch.tensor(ids, device=device) for ids in prompt_ids_list]
        prompt_mask = [torch.ones_like(ids, dtype=torch.long) for ids in prompt_ids]
        prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
        prompt_mask = pad(prompt_mask, padding_value=0, padding_side="left")

        completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids_list]
        completion_mask = [torch.ones_like(ids, dtype=torch.long) for ids in completion_ids]
        completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
        completion_mask = pad(completion_mask, padding_value=0, padding_side="right")

        if self.mask_truncated_completions:
            eos_and_pad = [self.eos_token_id, self.pad_token_id]
            is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids_list], device=device)
            completion_mask = completion_mask * (~is_truncated).unsqueeze(1).int()
            truncated_flags = is_truncated.tolist()
        else:
            truncated_flags = [False] * len(completion_ids_list)

        self._write_sample_logs(
            prompts=prompts,
            prompt_ids_list=prompt_ids_list,
            completion_ids_list=completion_ids_list,
            truncated_flags=truncated_flags,
        )
        self._log_stage(
            "sample_logs_written",
            truncated_count=int(sum(truncated_flags)),
            prompt_shape=list(prompt_ids.shape),
            completion_shape=list(completion_ids.shape),
        )

        batch_size = prompt_ids.size(0)
        advantages = torch.zeros(batch_size, device=device, dtype=torch.float32)

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "num_items_in_batch": torch.as_tensor(num_items_in_batch, device=device),
        }

    def _compute_lambdas(self, entropy: torch.Tensor) -> torch.Tensor:
        return torch.exp(-entropy / float(max(self.args.tao, 1e-6)))

    def _compute_entropy(
        self,
        teacher_logits: torch.Tensor,
        teacher_topk_probs: torch.Tensor,
        teacher_topk_log_probs: torch.Tensor,
    ) -> torch.Tensor:
        if self.lambda_entropy_mode == "full":
            teacher_full_log_probs = F.log_softmax(teacher_logits, dim=-1)
            teacher_full_probs = teacher_full_log_probs.exp()
            return -(teacher_full_probs * teacher_full_log_probs).sum(dim=-1)
        if self.lambda_entropy_mode == "topk":
            return -(teacher_topk_probs * teacher_topk_log_probs).sum(dim=-1)
        raise ValueError(f"Unsupported lambda_entropy_mode: {self.lambda_entropy_mode}")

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

        student_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        self._log_stage("student_forward_done", input_shape=list(input_ids.shape))

        self.teacher_model.eval()
        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        self._log_stage("teacher_forward_done")

        prompt_length = prompt_ids.shape[1]
        scale = float(max(self.distill_temperature, 1e-6))
        student_logits = student_outputs.logits[:, prompt_length - 1 : -1, :] / scale
        teacher_logits = teacher_outputs.logits[:, prompt_length - 1 : -1, :] / scale
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                "Student and teacher logits must have identical batch, sequence, and vocabulary shapes; "
                f"got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}."
            )
        if student_logits.size(1) != completion_mask.size(1):
            raise RuntimeError(
                "Completion-mask length does not match the next-token logits length: "
                f"{completion_mask.size(1)} versus {student_logits.size(1)}."
            )

        mask = completion_mask.bool()
        k = max(1, min(self.teacher_topk, teacher_logits.size(-1)))
        teacher_topk_vals, teacher_topk_idx = torch.topk(teacher_logits, k=k, dim=-1)
        student_topk_vals = torch.gather(student_logits, dim=-1, index=teacher_topk_idx)
        self._log_stage(
            "topk_done",
            teacher_vocab=int(teacher_logits.size(-1)),
            topk=int(k),
            token_count=int(mask.sum().item()),
        )

        teacher_topk_log_probs = F.log_softmax(teacher_topk_vals, dim=-1)
        student_topk_log_probs = F.log_softmax(student_topk_vals, dim=-1)
        teacher_topk_probs = teacher_topk_log_probs.exp()
        student_topk_probs = student_topk_log_probs.exp()

        entropy = self._compute_entropy(teacher_logits, teacher_topk_probs, teacher_topk_log_probs)
        lambdas = self._compute_lambdas(entropy)
        per_token_loss = (
            student_topk_probs
            * (
                (1.0 - lambdas.unsqueeze(-1)) * student_topk_log_probs
                - lambdas.unsqueeze(-1) * teacher_topk_log_probs
            )
        ).sum(dim=-1)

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
                    "train/teacher_topk": self.teacher_topk,
                    "train/num_generations": int(self.args.num_generations),
                }
            )
            self._log_stage("trainer_log_done")

        empty_cache()
        self._log_stage("empty_cache_done")
        return (loss, student_outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch):
        self._log_stage("training_step_enter")
        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)

        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            inputs = self._prepare_inputs(inputs)
            if is_sagemaker_mp_enabled():
                raise RuntimeError("SageMaker MP path is not supported in this debug setup.")

            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

            self._log_stage("training_step_after_compute_loss", loss=float(loss.detach().item()))

            del inputs

            if (
                self.args.torch_empty_cache_steps is not None
                and self.state.global_step % self.args.torch_empty_cache_steps == 0
            ):
                torch.cuda.empty_cache()
                self._log_stage("training_step_torch_empty_cache_done")

            kwargs = {}
            if self.args.optim in ["lomo", "adalomo"]:
                kwargs["learning_rate"] = self._get_learning_rate()

            if self.args.n_gpu > 1:
                loss = loss.mean()
                self._log_stage("training_step_loss_mean_done", loss=float(loss.detach().item()))

            if self.use_apex:
                raise RuntimeError("APEX path is not supported in this debug setup.")

            if (
                not self.model_accepts_loss_kwargs or num_items_in_batch is None
            ) and self.compute_loss_func is None:
                loss = loss / self.current_gradient_accumulation_steps
                self._log_stage("training_step_loss_scaled_for_gas", loss=float(loss.detach().item()))

            if self.accelerator.distributed_type.name == "DEEPSPEED":
                kwargs["scale_wrt_gas"] = False

            self._log_stage("backward_start")
            self.accelerator.backward(loss, **kwargs)
            self._log_stage("backward_done")

            detached = loss.detach()
            self._log_stage("training_step_exit", loss=float(detached.item()))
            return detached
