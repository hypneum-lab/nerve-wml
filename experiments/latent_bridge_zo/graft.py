"""Block-output capture, final-token interventions and binomial metrics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ForwardResult:
    label_logits: Tensor
    label_mass: Tensor


Forward = Callable[[], ForwardResult]
HiddenForward = Callable[[], Sequence[Tensor]]


@dataclass(frozen=True)
class PreparedBatch:
    run: Forward
    hidden_states: HiddenForward


MODES = ("replace", "add_norm")
IDENTITY_ATOL = 1e-4
# exp(logsumexp(labels) - logsumexp(vocabulary)) in float32 can land a few
# ulp above 1 when the four labels hold nearly all the mass.
MASS_ATOL = 1e-4


def _hidden(output: object) -> Tensor:
    # Decoder blocks may return a tensor or a tuple whose first item is
    # the residual stream. Preserve any auxiliary tuple items on injection.
    hidden = output[0] if isinstance(output, tuple) and output else output
    if not isinstance(hidden, Tensor) or hidden.ndim != 3 or hidden.shape[1] == 0:
        raise TypeError("Expected block output [batch, sequence, width]")
    return hidden


def check_forward(result: ForwardResult) -> None:
    logits = result.label_logits
    if logits.ndim != 2 or logits.shape[1] != 4 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite label logits [batch, 4]")
    mass = result.label_mass
    if (
        mass.shape != (logits.shape[0],) or not torch.isfinite(mass).all()
        or torch.any((mass < 0) | (mass > 1 + MASS_ATOL))
    ):
        raise ValueError("Expected finite label probability mass in [0, 1] for every row")


@torch.no_grad()
def capture_states(
    blocks: Sequence[nn.Module], run: Forward, layers: Sequence[int]
) -> tuple[ForwardResult, dict[int, Tensor]]:
    """Read the exact block outputs at the intervention site, indexed from zero.

    Some models normalize the last hidden state after the final block.
    Capturing block outputs directly keeps even the last layer pre-normalization.
    """
    states: dict[int, Tensor] = {}
    handles = []

    def capture(layer: int) -> Callable:
        def hook(_module: nn.Module, _args: tuple, output: object) -> None:
            if layer in states:
                raise RuntimeError(f"Block {layer} executed more than once")
            states[layer] = _hidden(output)[:, -1, :].detach().clone()

        return hook

    if len(set(layers)) != len(layers):
        raise ValueError("Duplicate capture layers")
    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(capture(layer)))
        result = run()
    finally:
        for handle in handles:
            handle.remove()
    check_forward(result)
    if set(states) != set(layers):
        raise RuntimeError("Not all requested blocks executed")
    for state in states.values():
        if state.shape[0] != result.label_logits.shape[0] or not torch.isfinite(state).all():
            raise ValueError("Invalid captured final-token state")
    return result, states


@torch.no_grad()
def graft_forward(
    blocks: Sequence[nn.Module], run: Forward, layer: int, vector: Tensor, mode: str
) -> ForwardResult:
    """Modify only the last token at the output of the selected block."""
    if mode not in MODES:
        raise ValueError(f"Unknown graft mode: {mode}")
    calls = 0

    def hook(_module: nn.Module, _args: tuple, output: object) -> Tensor | tuple:
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError(f"Block {layer} executed more than once")
        hidden = _hidden(output)
        last = hidden[:, -1, :]
        if vector.shape != last.shape or vector.device != last.device or vector.dtype != last.dtype:
            raise ValueError("Graft vector must match final-token shape, device and dtype")
        if not torch.isfinite(vector).all():
            raise ValueError("Non-finite graft vector")
        replacement = vector
        if mode == "add_norm":
            norm = vector.norm(dim=-1, keepdim=True)
            if not torch.isfinite(norm).all() or torch.any(norm == 0):
                raise ValueError("Norm-matched addition requires a finite nonzero source norm")
            replacement = last + last.norm(dim=-1, keepdim=True) * (vector / norm)
        if not torch.isfinite(replacement).all():
            raise ValueError("Non-finite graft result")
        modified = hidden.clone()
        modified[:, -1, :] = replacement
        return (modified, *output[1:]) if isinstance(output, tuple) else modified

    handle = blocks[layer].register_forward_hook(hook)
    try:
        result = run()
    finally:
        handle.remove()
    if calls != 1:
        raise RuntimeError(f"Block {layer} did not execute")
    check_forward(result)
    return result


def check_layers(n_layers: int) -> list[int]:
    if n_layers < 1:
        raise ValueError("No transformer blocks found")
    return sorted({0, n_layers // 2, n_layers - 1})


def check_transplant(
    blocks: Sequence[nn.Module], run: Forward, baseline: Tensor, last_state: Tensor
) -> tuple[float, float]:
    """Transplant another prompt's last block output and verify its logits."""
    n = baseline.shape[0]
    if n < 2:
        raise ValueError("Cross-prompt transplant requires at least two rows")
    permutation = torch.arange(n, device=baseline.device).roll(1)
    if torch.any(permutation == torch.arange(n, device=baseline.device)):
        raise RuntimeError("Transplant permutation contains a fixed point")
    other_logits = baseline[permutation]
    difference = float((other_logits - baseline).abs().max())
    if difference <= IDENTITY_ATOL:
        raise RuntimeError("Cross-prompt transplant is vacuous: baseline logits do not differ")
    transplanted = graft_forward(
        blocks, run, len(blocks) - 1, last_state[permutation], "replace"
    ).label_logits
    if transplanted.shape != other_logits.shape:
        raise RuntimeError("Cross-prompt transplant changed label-logit shape")
    error = float((transplanted - other_logits).abs().max())
    if error > IDENTITY_ATOL:
        raise RuntimeError(f"Cross-prompt transplant failed: max error {error}")
    return error, difference


def check_capture_consistency(
    blocks: Sequence[nn.Module], hidden_forward: HiddenForward, states: dict[int, Tensor]
) -> dict[int, float]:
    """Compare raw block captures with independently returned model states."""
    hidden_states = hidden_forward()
    if len(hidden_states) != len(blocks) + 1:
        raise RuntimeError("Unexpected number of model hidden states")
    errors = {}
    for layer, captured in states.items():
        if layer == len(blocks) - 1:
            continue  # The model's final hidden state may be post-normalization.
        reference = hidden_states[layer + 1]
        if reference.ndim != 3 or reference.shape[1] == 0:
            raise RuntimeError("Invalid model hidden-state shape")
        reference = reference[:, -1, :]
        if reference.shape != captured.shape or not torch.isfinite(reference).all():
            raise RuntimeError("Invalid model hidden-state reference")
        error = float((reference - captured).abs().max())
        if error > IDENTITY_ATOL:
            raise RuntimeError(f"Capture consistency failed at block {layer}: max error {error}")
        errors[layer] = error
    return errors


@dataclass(frozen=True)
class GraftChecks:
    baseline: ForwardResult
    identity_errors: dict[int, float]
    zero_change: float
    transplant_error: float
    transplant_baseline_change: float
    capture_errors: dict[int, float]


def check_grafts(blocks: Sequence[nn.Module], prepared: PreparedBatch) -> GraftChecks:
    """Run identity, reach, cross-prompt and independent capture checks."""
    layers = check_layers(len(blocks))
    baseline, states = capture_states(blocks, prepared.run, layers)
    logits = baseline.label_logits
    errors = {}
    for layer in layers:
        identity = graft_forward(blocks, prepared.run, layer, states[layer], "replace").label_logits
        if identity.shape != logits.shape:
            raise RuntimeError("Identity graft changed label-logit shape")
        error = float((identity - logits).abs().max())
        if error > IDENTITY_ATOL:
            raise RuntimeError(f"Identity graft failed at block {layer}: max error {error}")
        errors[layer] = error
    middle = len(blocks) // 2
    zero = graft_forward(
        blocks, prepared.run, middle, torch.zeros_like(states[middle]), "replace"
    ).label_logits
    if zero.shape != logits.shape:
        raise RuntimeError("Zero graft changed label-logit shape")
    # The caller aggregates reach across all rows in the seed's check batches.
    transplant_error, transplant_change = check_transplant(
        blocks, prepared.run, logits, states[len(blocks) - 1]
    )
    capture_errors = check_capture_consistency(blocks, prepared.hidden_states, states)
    return GraftChecks(
        baseline, errors, float((zero - logits).abs().max()),
        transplant_error, transplant_change, capture_errors,
    )


def wilson_interval(correct: int, total: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for pooled binomial counts."""
    if total < 1 or not 0 <= correct <= total:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    radius = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)
