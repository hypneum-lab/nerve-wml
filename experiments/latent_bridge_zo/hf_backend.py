"""Local Hugging Face causal decoder adapter; transformers is optional."""

from __future__ import annotations

from collections.abc import Sequence
from inspect import signature
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from .episodes import LABELS, NAMES, Episode
from .graft import ForwardResult, PreparedBatch, check_forward


class HFBackend:
    """Expose decoder blocks and a prepared, repeatable label-logit forward."""

    def __init__(self, path: str, revision: str, device: str) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not Path(path).is_dir():
            raise ValueError(f"Expected a local model directory: {path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, revision=revision, local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define a padding token")
        if not self.tokenizer.chat_template:
            raise ValueError("Tokenizer must define a chat template")
        ids = [self.tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if any(len(row) != 1 for row in ids) or len({row[0] for row in ids}) != len(LABELS):
            raise ValueError("Labels A-D must each encode to a distinct single token")
        self.label_ids = tuple(row[0] for row in ids)
        self.check_label_context()
        model, loading = AutoModelForCausalLM.from_pretrained(
            path, revision=revision, local_files_only=True, torch_dtype=torch.float32,
            output_loading_info=True,
        )
        required = ("missing_keys", "mismatched_keys", "error_msgs")
        if not isinstance(loading, dict) or any(key not in loading for key in required):
            raise RuntimeError("Checkpoint loading info is missing required diagnostic keys")
        if any(loading[key] for key in required):
            raise RuntimeError(f"Incomplete checkpoint load: {loading}")
        self.model = model.to(device).eval().requires_grad_(False)
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("Expected float32 model parameters")
        self.device = torch.device(device)
        # Standard Llama/Qwen-style causal decoders expose their ordered
        # residual blocks here. Fail explicitly for unsupported layouts.
        layers = getattr(getattr(self.model, "model", None), "layers", None)
        if (
            not isinstance(layers, nn.ModuleList)
            or len(layers) != self.model.config.num_hidden_layers
        ):
            raise ValueError("Unsupported decoder block layout (expected model.model.layers)")
        self.blocks = list(layers)
        if not self.blocks or len(set(self.blocks)) != len(self.blocks):
            raise ValueError("Decoder blocks must be nonempty and distinct")

        parameters = signature(self.model.forward).parameters
        self.last_logits_kwargs = {}
        for name in ("logits_to_keep", "num_logits_to_keep"):
            if name in parameters:
                self.last_logits_kwargs[name] = 1
                break

    def render(self, content: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def check_label_context(self) -> None:
        prompt = self.render(Episode(NAMES[0], NAMES[:4], 0).question)
        prefix_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        for label, token_id in zip(LABELS, self.label_ids, strict=True):
            continued_ids = self.tokenizer.encode(prompt + label, add_special_tokens=False)
            if continued_ids != [*prefix_ids, token_id]:
                raise ValueError(f"Label {label} does not append its scored token in context")

    def prepare(self, contents: Sequence[str]) -> PreparedBatch:
        prompts = [self.render(content) for content in contents]
        batch = self.tokenizer(
            prompts, add_special_tokens=False, padding=True, return_attention_mask=True,
            return_tensors="pt",
        )
        inputs = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)
        if inputs.ndim != 2 or inputs.shape != mask.shape or inputs.shape[1] == 0:
            raise ValueError("Expected matching nonempty input and attention-mask shapes")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Expected a binary attention mask")
        if not torch.all(mask[:, -1] == 1):
            raise ValueError("Final positions must be real tokens")
        if not torch.all(mask[:, 1:] >= mask[:, :-1]):
            raise ValueError("Expected left padding")
        # Position indices of real tokens must be independent of padding.
        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)

        def forward(output_hidden_states: bool) -> Any:
            return self.model(
                input_ids=inputs, attention_mask=mask, position_ids=positions,
                use_cache=False, return_dict=True, output_hidden_states=output_hidden_states,
                **self.last_logits_kwargs,
            )

        @torch.no_grad()
        def run() -> ForwardResult:
            final_logits = forward(False).logits[:, -1, :]
            label_logits = final_logits[:, list(self.label_ids)]
            # The ratio of the label and vocabulary partition functions is the
            # sum of their full-vocabulary softmax probabilities.
            mass = (label_logits.logsumexp(dim=-1) - final_logits.logsumexp(dim=-1)).exp()
            result = ForwardResult(label_logits, mass)
            check_forward(result)
            return result

        @torch.no_grad()
        def hidden_states() -> Sequence[Tensor]:
            states = forward(True).hidden_states
            if states is None:
                raise RuntimeError("Model did not return requested hidden states")
            return states

        return PreparedBatch(run, hidden_states)

    def metadata(self) -> dict[str, Any]:
        return {
            "label_token_ids": dict(zip(LABELS, self.label_ids, strict=True)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "model_type": self.model.config.model_type,
            "dtype": "float32",
            "last_logits_kwargs": self.last_logits_kwargs,
        }
