"""Per-response PPO losses and token-level reward shaping."""

import torch
from torch import nn
from torch.nn import functional as F


def generalized_advantage(rewards, values, *, gamma, lam):
    """GAE for one finished rollout, with a zero terminal value."""
    next_values = torch.cat((values[1:], values.new_zeros(1)))
    residuals = rewards + gamma * next_values - values
    advantages = torch.empty_like(residuals)
    running = residuals.new_zeros(())
    for index in range(len(residuals) - 1, -1, -1):
        running = residuals[index] + gamma * lam * running
        advantages[index] = running
    return advantages, advantages + values


def ppo_loss(logprobs, values, old_logprobs, advantages, returns, *, clip_range, value_coefficient):
    """Clipped actor loss plus value regression, reduced only within this response."""
    ratio = (logprobs - old_logprobs).clamp(-20.0, 20.0).exp()
    clipped_ratio = ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
    actor_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
    return actor_loss + value_coefficient * F.mse_loss(values, returns)


class ActorCritic(nn.Module):
    def __init__(self, language_model, hidden_size):
        super().__init__()
        self.language_model = language_model
        self.value_head = nn.Linear(hidden_size, 1)

    def _gpt2_transformer_and_head(self):
        """Return (transformer, lm_head) for PEFT-wrapped GPT-2 models, else (None, None)."""
        model = self.language_model
        base = getattr(model, "base_model", None)
        if base is not None:
            inner = getattr(base, "model", None)
            if inner is not None:
                model = inner
        transformer = getattr(model, "transformer", None)
        lm_head = getattr(model, "lm_head", None)
        if transformer is not None and lm_head is not None:
            return transformer, lm_head
        return None, None

    def response_stats_masked(self, tokens, prompt_length, attention_mask=None, *, values=True):
        """Batched response log-probs/values with left-padded prompts and right-padded responses."""
        transformer, lm_head = self._gpt2_transformer_and_head()
        position_ids = None
        if attention_mask is not None:
            position_ids = (attention_mask.long().cumsum(dim=1) - 1).clamp(min=0)
        states = slice(prompt_length - 1, -1)
        targets = tokens[:, prompt_length:]
        if transformer is not None:
            outputs = transformer(input_ids=tokens, attention_mask=attention_mask,
                                  position_ids=position_ids, use_cache=False, return_dict=True)
            hidden = outputs.last_hidden_state[:, states]
            logits = lm_head(hidden).float()
            logprobs = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            predictions = self.value_head(hidden.float()).squeeze(-1) if values else None
            return logprobs, predictions
        kwargs = dict(input_ids=tokens, attention_mask=attention_mask,
                      output_hidden_states=values, use_cache=False, return_dict=True)
        if position_ids is not None:
            try:
                outputs = self.language_model(position_ids=position_ids, **kwargs)
            except TypeError as exc:
                if 'position_ids' not in str(exc):
                    raise
                outputs = self.language_model(**kwargs)
        else:
            outputs = self.language_model(**kwargs)
        logits = outputs.logits[:, states].float()
        logprobs = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        predictions = self.value_head(outputs.hidden_states[-1][:, states].float()).squeeze(-1) if values else None
        return logprobs, predictions

    def response_stats(self, tokens, prompt_length, *, values=True):
        """Read token probabilities and values at the states predicting the response."""
        transformer, lm_head = self._gpt2_transformer_and_head()
        if transformer is not None:
            # Run the transformer once and project only response positions through
            # the LM/value heads, avoiding full-vocabulary logits over the prompt.
            outputs = transformer(input_ids=tokens, use_cache=False, return_dict=True)
            states = slice(prompt_length - 1, -1)
            hidden = outputs.last_hidden_state[0, states]
            targets = tokens[0, prompt_length:]
            logits = lm_head(hidden).float()
            logprobs = logits.log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
            predictions = self.value_head(hidden.float()).squeeze(-1) if values else None
            return logprobs, predictions
        outputs = self.language_model(input_ids=tokens, use_cache=False,
                                      output_hidden_states=values, return_dict=True)
        states = slice(prompt_length - 1, -1)
        logits = outputs.logits[0, states].float()
        targets = tokens[0, prompt_length:]
        logprobs = logits.log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        predictions = self.value_head(outputs.hidden_states[-1][0, states].float()).squeeze(-1) if values else None
        return logprobs, predictions
