"""Loss for learning a probability distribution over option letters."""

import mlx.core as mx

MASKED_LOGIT = -1e9


def soft_cross_entropy(logits: mx.array, target: mx.array, mask: mx.array) -> mx.array:
    """Mean cross-entropy between soft targets and option logits.

    `logits`, `target` and `mask` are [batch, max_options]; padded option slots are False in `mask`.
    Soft targets let the model learn uncertainty, not just the top answer.
    """
    masked = mx.where(mask, logits, MASKED_LOGIT)
    log_probs = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
    per_row = -mx.sum(mx.where(mask, target * log_probs, 0.0), axis=-1)
    return mx.mean(per_row)
