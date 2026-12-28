# Reading the communication controls

## Reachability of the mechanism

In the [N-3 audit](research-notes/n3-gate-role.md), distinguish a guard
rejecting a message at send time from a change in learning after
delivery. Check the receive count in the [guard run](../papers/paper1/figures/ablation_n3_guard.json)
and whether consolidation was active in the
[predictive run](../papers/paper1/figures/ablation_n3_predictive.json).
An inactive downstream path leaves its contribution unresolved.

## Comparing the LIF edge with the null

The [seed-level results and verdicts](../papers/paper1/figures/lif_edge_null_n50.json)
store three different checks under `verdict` for each size.

| Field | Comparison |
|---|---|
| `real_ci_excludes_zero` | Does the interval for the mean edge exclude zero? |
| `real_edge_exceeds_null_p95` | Does the observed mean exceed the absolute null percentile? |
| `real_ci_lo_above_null_p95` | Does the *lower endpoint* also exceed that percentile? |

At N = 32, the first two fields are true and the last is false. Read
`real_ci95` and `null_abs_p95` in the same units. The interval quantifies
uncertainty in the mean, while the reference percentile describes
variation in a same-substrate comparison. Keep these checks separate
when summarising the experiment.

## Reading guide · 2026-12-28

```mermaid
flowchart TD
    A["Inspect the ablation"] --> B["Message sent"]
    A --> C["Weight update expected"]
    B --> D["Check receipt and routing"]
    C --> E["Check consolidation was enabled"]
```

[Back to the README](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
