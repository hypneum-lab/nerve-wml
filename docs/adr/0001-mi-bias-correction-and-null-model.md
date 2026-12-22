# ADR 0001 — MI bias correction + permutation null for the MI(c_MLP;c_LIF)/H claim

> Status: accepted, 2026-06-04. Answers REVIEW.md item ② ("the strongest attack":
> plug-in MI/entropy estimator bias, Paninski 2003 / Panzeri 2007).
> Re-measurement script: `scripts/remeasure_mi_review_item2.py`.
> Estimators: `nerve_wml/methodology/mi_estimators.py`.
> Real data: `tests/golden/codes_mlp_lif.npz` (3 seeds, N=5000 eval samples,
> MLP/LIF trained 800 steps on HardFlowProxyTask).

> **Amended 2026-12-22.** Point 1 of the verdict (not a sampling-bias artefact) stands.
> Point 2 (the argmax "manufactures" the alignment, ~10× amplification) and the citation
> rule derived from it are **withdrawn**: see [Amendment](#amendment-2026-12-22). The
> original text below is kept as the record.

## Context

The flagship cites **MI(c_MLP;c_LIF)/H = 0.91–0.96** with a small polymorphism gap as
evidence of substrate-agnosticism. The external review attacked the headline as a possible
**estimator artefact**: plug-in MI carries a *positive* finite-sample bias (Panzeri 2007:
a true-MI=0 source yields ~0.202 bit at N=20), so an inflated MI could be the **null
expectation**, not evidence of alignment. The review demanded a **bias-corrected estimator
(Panzeri/NSB)** plus a **permutation null-model** before the number is cited.

## What we measured

Estimator currently producing the headline: **plug-in, entropy-normalised MI/H(a) on the
argmax (post-VQ) discrete codes** (`mi_plugin_discrete` / `mi_argmax_onehot`). Sample size
**N = 5000** per seed. We added a **Panzeri-Treves** analytic bias correction
(`mi_panzeri_treves_discrete`) alongside the pre-existing Miller-Madow, KSG (Kraskov on the
**pre-VQ continuous embeddings**, already ~debiased) and MINE estimators, and ran a
**permutation null for every estimator** (shuffle the c_MLP↔c_LIF pairing).

### Table (mean over 3 seeds, on the real saved codes)

| Estimator | MI/H observed | Null (permutation) mean | Excess over null |
|---|---|---|---|
| Plug-in (discrete, headline) | **0.932** | 0.0068 | 0.925 |
| Panzeri-Treves (debiased, discrete) | **0.931** | 0.0016 | 0.929 |
| Miller-Madow (debiased, discrete) | 0.939 | — | — |
| MINE (neural, continuous) | 0.985 | — | — |
| **Kraskov-KSG (debiased, on pre-VQ continuous embeddings)** | **0.095** | 0.0011 | 0.094 |

Per-seed plug-in: 0.992 / 0.982 / 0.822. KSG/H per-seed: 0.032 / 0.068 / 0.184.
All p-values vs the permutation null are < 0.01 (every estimator, every seed). The
**VQ amplification ratio** (plug-in / KSG) is ≈ **9.8×**.

### Sampling-bias control (reproducing the Panzeri argument)

Two **independent** streams over an 8-symbol alphabet (true MI = 0), plug-in vs PT, in bits:

| N | plug-in null MI | Panzeri-Treves null MI |
|---|---|---|
| 20 | 1.395 | 1.273 |
| 50 | 0.804 | 0.514 |
| 100 | 0.424 | 0.166 |
| 500 | 0.073 | 0.003 |
| **5000** | **0.007** | **−0.000** |

This confirms the review's mechanism quantitatively: at small N the plug-in floor is huge
(>1 bit at N=20 even when the truth is 0). But the repo measures at **N=5000**, where that
floor collapses to 0.007 bit and Panzeri-Treves drives it to ~0.

## Decision / Verdict

The 0.91–0.96 figure **splits into two distinct questions**, and the honest answer differs:

1. **Is it a sampling-bias / null artefact (the literal review attack)?** — **No.**
   At N=5000 the plug-in positive bias is negligible (0.007 bit). Panzeri-Treves and
   Miller-Madow leave the discrete number essentially unchanged (0.931 / 0.939 vs 0.932),
   and the permutation null sits at ~0.005 with p < 0.01 across all seeds. On the discrete
   codes, **the number survives bias correction and is far above the permutation null.**
   The seed-to-seed stability is *not* the only thing holding it up; the large N is.

2. **Does "MI/H ≈ 0.93" mean what the headline implies (substrate-agnostic shared code)?**
   — **Substantially weaker than advertised.** The 0.93 is measured *after* vector
   quantisation (argmax over a ~7–27-symbol alphabet). On the **pre-VQ continuous
   activations**, the debiased KSG estimator reports MI/H ≈ **0.095** — a ~**10× drop**.
   The discretisation step itself manufactures most of the apparent alignment: collapsing
   each substrate to a handful of dominant symbols inflates normalised MI because H(a) also
   collapses. This is an *estimator/representation* artefact of a different kind than the
   one the review named (VQ amplification, not sampling bias), but it is real and it is
   internal to this repo's own data.

**Net:** the headline is **robust to the specific attack in REVIEW ②** (bias + null), but it
is **fragile to estimator/representation choice**: it holds on discretised codes and via
MINE, yet drops by ~10× under a debiased continuous estimator on the same activations.

## Consequences / recommended wording

When citing this number, it MUST be qualified as **MI/H on post-VQ discrete codes
(N=5000, bias-corrected, permutation p<0.01)**, and reported **alongside** the
continuous-embedding KSG value (≈0.095). Citing 0.91–0.96 bare, as substrate-agnostic
shared information, overstates it by ~10×. The polymorphism-gap claim inherits the same
caveat and should be re-derived on the continuous estimator before load-bearing use.

Paper text was **not** modified by this ADR; any claim edit must be done in lockstep and
tagged. This ADR is the falsifiability artefact REVIEW ③ asked for (permutation null +
bias-corrected estimator now both exist and are tested).

## Amendment (2026-12-22)

**Withdrawn:** point 2 of the verdict, the "VQ amplification ratio", the "Net" paragraph's
~10× drop, and the whole citation rule under "Consequences": citing the 0.93 alongside the
KSG value ≈0.095, the "overstates it by ~10×" statement, and the advice to re-derive the
polymorphism-gap claim on the continuous estimator.

### Why

The emitted codes are deterministic functions of the saved embeddings: an argmax over a
linear head, after a spike threshold on the LIF side (`scripts/save_codes_for_checks.py`).
By the data-processing inequality, I(c_MLP; c_LIF) ≤ I(X; Y), where X and Y are the
embeddings. An argmax cannot create shared information. The table above violates this
inequality, so the KSG value is an estimator failure. Both ratios were divided by the same
H(a), so "H(a) collapses" cannot explain the gap either.

Script `scripts/check_ksg_lower_bound.py`, output
`papers/paper1/figures/mi_ksg_lower_bound.json`. All values in nats, seeds 0 / 1 / 2:

| Quantity | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| I(c_MLP; c_LIF), Panzeri-Treves (N=5000) | 1.779 | 1.758 | 1.824 |
| KSG, raw embeddings (the ADR value; N=2000) | 0.058 | 0.122 | 0.409 |
| KSG, each dimension standardised (N=2000) | 1.962 | 1.970 | 2.599 |
| Permutation-null maximum, standardised KSG (99 draws) | 0.031 | 0.038 | 0.034 |

Standardising is invertible, so it leaves the true MI unchanged, yet it moves the estimate
by a factor of 6 to 34. The LIF embeddings have a standard deviation about 10 to 14 times
that of the MLP ones (11.6–15.6 against 1.1–1.4), and KSG uses one joint Chebyshev distance.

### What the codes share

HardFlowProxyTask draws each input from one of 6 clusters (ln 6 = 1.792 nats).

| Quantity (nats) | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| I(c_MLP; cluster) | 1.792 | 1.792 | 1.772 |
| I(c_LIF; cluster) | 1.779 | 1.758 | 1.762 |
| I(c_MLP; c_LIF given cluster) | 0.001 | 0.000 | 0.077 |
| Its null maximum (99 within-cluster permutations) | 0.001 | 0.000 | 0.005 |

The shared information is almost entirely the cluster identity. The remainder does not
exceed its null maximum for seeds 0 and 1; for seed 2 it does, and is 4 % of the code MI.
Both substrates receive the same input and train on the same task, so two encoders that each
recover the cluster would already give a high MI/H, with no further common code. The ratio
also depends on H(c_MLP): it is 0.82 for seed 2, where the MLP codes carry 2.22 nats, more
than ln 6. The headline still needs a caveat, for this reason and not the withdrawn one.

### What this does not show

- It does not give the "true" pre-argmax MI. X and Y are noiseless functions of one input,
  so that quantity is not well defined as a finite number; only the inequality is used.
- It does not show that KSG always fails, or that scale is the whole cause. In the script's
  control with well-separated clusters, KSG recovers ln 6 even with Y multiplied by 10.
- It covers 3 seeds, one task and d = 16.
- MI/H ≈ 0.93 alone is not evidence of substrate-independent communication. The round-trip
  and cross-merge results are accuracy ratios with a high floor: the input cluster alone
  gives 0.52–0.59 accuracy on the 3 saved seeds, so they do not settle this either.

### Replacement citation rule

Cite MI/H ≈ 0.93 as post-VQ, bias-corrected, N=5000, 3 seeds, and state that the shared
content is almost entirely the input cluster. Do not cite 0.095 as pre-VQ shared information.

### Other errors found, not fixed here

- "All p-values < 0.01 (every estimator, every seed)" is wrong for KSG, whose recorded null
  has 50 draws: its smallest possible p-value is 1/51 ≈ 0.0196.
- No permutation null is recorded for MINE, although the text says every estimator has one.
- `mi_miller_madow_discrete` adds the bias term where the correction for MI should subtract
  it, so 0.939 is not a debiased value. The effect here is about +0.007.
- `scripts/save_codes_for_checks.py` takes the argmax over all 64 logits, while training
  supervises only the first 12, and it seeds the training and evaluation task generators
  identically. Neither affects the inequality above; both limit what the saved codes say
  about the trained models.
