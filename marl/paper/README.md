# AAMAS paper draft

`paper.tex` is a complete draft of a full-paper submission built from the actual
work in `marl/`. Every number in it is either measured (traceable to a source
file or a logged W&B series) or wrapped in `\needsrun{}`.

## Build

```bash
# needs the acmart class (TeX Live: texlive-publishers, or download from
# https://www.acm.org/publications/proceedings-template)
pdflatex paper
bibtex   paper
pdflatex paper
pdflatex paper
```

`\documentclass[sigconf, nonacm]{acmart}` is set for drafting. **Before
submission** swap in the official AAMAS template for the target year (IFAAMAS
distributes its own `aamas.cls`-flavoured acmart configuration and a required
copyright block) and drop `nonacm`.

Two draft-only macros are defined near the top of `paper.tex` and must be
deleted before submission: `\needsrun{}` (red, marks an unmeasured number) and
`\draftnote{}` (blue, marks a prose decision for us). If either still renders,
the paper is not ready.

## What the paper claims

Thesis: coordination failures in cooperative MARL get diagnosed as
credit-assignment failures and treated with better credit-assignment
algorithms. We hit three degeneracies elsewhere in the system that each
independently destroyed the information credit assignment was supposed to
distribute, and none of them showed up in reward, loss, or entropy curves.

| § | Finding | Source |
|---|---|---|
| 4.1 | Bounded-logit confidence ceiling: max prob $\le e^b/(e^b+n-1) = 0.45$ | `models/policy_network.py` `TargetLogitHead` |
| 4.2 | Action aliasing: entropy bonus biased by alias multiplicity; COMA advantage attenuated to 0 | `training/mappo.py` `compute_ship_action_mask` |
| 4.3 | Counterfactual residual amplification: COMA advantage dominated by the Q head's own error, then normalized to unit variance | `training/mappo.py` `COMA_LAMBDA` |
| 5.1 | Temporal/spatial credit factorisation for a **transient** agent population | `mappo.blend_advantages`, `policy_network.coma_q` |
| 5.3 | De-aliasing by consequence-distinct legality | `mappo.compute_ship_action_mask`, `rollout.compute_send_sizes` |
| 5.4 | Arrival-bucketed claim ledger (`COVERED_MARGIN`) | `training/rollout.py`, `config.py` |
| 5.5 | Exact on-policy replay under sibling-dependent masks | `mappo.recompute_log_probs_and_value` |
| 6 | Diagnostic discipline: denominators, conditioned ratios, derived chance baselines, negative controls | `training/metrics.py`, `training/train.py` |

Propositions 1–3 are stated and proved in-line; they are short and are the
part of the paper that does not depend on getting more runs.

## Blocking gaps before submission

Ordered by how much each one costs us with reviewers.

1. **Win rate against `precise_expansion`, for the repaired agent.** This is
   the headline number and it is absent. The paper currently reports only the
   pre-work 50–63% plateau as context. 5 seeds, mean ± 95% CI.
2. **Ablation grid** (Table 2 in the paper, all cells empty): full system;
   −unbounded logit; −de-aliasing; −GAE blend (COMA only); −COMA; −attention;
   −claim ledger. The −GAE-blend and −de-aliasing rows are the direct
   empirical tests of §4.3 and §4.2 respectively — without them those two
   sections are mechanism arguments only.
3. **External baselines**: IPPO, plain MAPPO (no attention/COMA), and a
   value-decomposition method adapted to the factored action space.
4. **`std(coma_adv)` over active planets vs `sqrt(2 * q_loss)`.** One logged
   scalar. It converts §4.3 from a mechanism argument into a measured
   signal-to-noise ratio. Cheapest high-value item on this list.
5. **Realised `max_i pi(i)`** under the old bounded head and the new one.
   Directly confirms Proposition 1 empirically. Also cheap.
6. **Joint-sufficiency counter** in `compute_double_targeting`: for each
   co-arriving group, whether the *combined* fleet exceeds the requirement.
   The `(P,P)` co-arrival pair mask is already computed, so this is nearly
   free, and it is the only way to split the rising `same_window_double_frac`
   into productive massing vs overkill. The paper currently reports that split
   as **unresolved**, which is honest but weak.
7. **Stage-1-only alias measurement** (`floor as legality`, without
   distinctness) for the middle row of Table 1 — we have the alias fraction
   (0.562) but not the legal/distinct counts.
8. Re-measure `mean_distinct_sizes` **foreign-only** so Table 1's first and
   last rows compare the same population. Right now the 1.606 figure is an
   all-decision number and the table says so in its caption.

## Two metrics deliberately excluded

Both are logged, both are mis-defined, and neither appears as a result. §6
discusses them as instrumentation failures instead, which is a legitimate use
of them; do not promote either to a results table.

- **`large_capture_success_rate`** — numerator counts planets that changed
  owner, gated to previously-non-active-player owners, and is not attributed
  to the `CAPTURE` action; denominator counts `CAPTURE` actions at large
  targets. Different populations. Captures from a live opponent can never
  enter the numerator.
- **`early_win_rate`** — `eliminations / terminations` where the elimination
  predicate is `active_player_count <= 1`, which is symmetric. Our agent
  *being* wiped out counts the same as our agent winning. Valid as a
  decisiveness measure, invalid as a win rate.

Fixing either is production-side (`training/train.py`, `training/metrics.py`).

## Citation status

`references.bib` entries have correct authors/titles/venues/years to the best
of my knowledge, but **page numbers, volumes and exact proceedings titles are
unverified**. Regenerate every entry from DBLP before submitting. Two to check
carefully: the VDN entry (arXiv 2017, AAMAS 2018 — the bib currently says
AAMAS 2018) and the Wolpert & Tumer entry (2001 vs 2002 depending on the
volume).

## Missing metadata

Author affiliation, email, and the ACM copyright/DOI block are all
placeholders.
