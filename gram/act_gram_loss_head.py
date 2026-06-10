# Append this class to models/losses.py in the upstream TRM repo.
import torch
import torch.nn.functional as F
from torch import nn
# (ACTLossHead and IGNORE_LABEL_ID are defined above it in losses.py)

class ACTGRAMLossHead(ACTLossHead):
    """ACT loss head + GRAM KL regularizer. Reads outputs["gram_kl"] (per-example mean KL) from the model
    and adds kl_weight * KL, scaled by batch size B to match the summed-loss convention the trainer expects."""
    def __init__(self, model: nn.Module, loss_type: str, kl_weight: float = 1e-4):
        super().__init__(model, loss_type)
        self.kl_weight = float(kl_weight)

    def forward(self, return_keys, **model_kwargs):
        new_carry, outputs = self.model(**model_kwargs)
        labels = new_carry.current_data["labels"]
        with torch.no_grad():
            outputs["preds"] = torch.argmax(outputs["logits"], dim=-1)
            mask = (labels != IGNORE_LABEL_ID)
            loss_counts = mask.sum(-1)
            loss_divisor = loss_counts.clamp_min(1).unsqueeze(-1)
            is_correct = mask & (torch.argmax(outputs["logits"], dim=-1) == labels)
            seq_is_correct = is_correct.sum(-1) == loss_counts
            valid_metrics = new_carry.halted & (loss_counts > 0)
            metrics = {
                "count": valid_metrics.sum(),
                "accuracy": torch.where(valid_metrics, (is_correct.to(torch.float32) / loss_divisor).sum(-1), 0).sum(),
                "exact_accuracy": (valid_metrics & seq_is_correct).sum(),
                "q_halt_accuracy": (valid_metrics & ((outputs["q_halt_logits"] >= 0) == seq_is_correct)).sum(),
                "steps": torch.where(valid_metrics, new_carry.steps, 0).sum(),
            }
        lm_loss = (self.loss_fn(outputs["logits"], labels, ignore_index=IGNORE_LABEL_ID, valid_mask=mask) / loss_divisor).sum()
        q_halt_loss = F.binary_cross_entropy_with_logits(outputs["q_halt_logits"], seq_is_correct.to(outputs["q_halt_logits"].dtype), reduction="sum")
        metrics.update({"lm_loss": lm_loss.detach(), "q_halt_loss": q_halt_loss.detach()})
        q_continue_loss = 0
        if "target_q_continue" in outputs:
            q_continue_loss = F.binary_cross_entropy_with_logits(outputs["q_continue_logits"], outputs["target_q_continue"], reduction="sum")
            metrics["q_continue_loss"] = q_continue_loss.detach()
        gram_kl = outputs.get("gram_kl", None)
        kl_term = 0.0
        if gram_kl is not None:
            B = outputs["logits"].shape[0]
            kl_term = self.kl_weight * gram_kl * B
            metrics["gram_kl"] = gram_kl.detach()
        detached_outputs = {k: outputs[k].detach() for k in return_keys if k in outputs}
        total = lm_loss + 0.5 * (q_halt_loss + q_continue_loss) + kl_term
        return new_carry, total, metrics, detached_outputs, new_carry.halted.all()
