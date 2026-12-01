# AAMAS paper draft

`paper.tex` is a draft of a full-paper submission built from the work in
`marl/`. Every number in it is either measured (traceable to a source file, a
commit message or a logged W&B series) or wrapped in `\needsrun{}`.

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

The last revision of the draft was checked statically only (labels, citations,
balanced environments); it has not been compiled since.

## What the paper claims

Thesis: coordination failures in cooperative MARL get diagnosed as
credit-assignment failures and treated with better credit-assignment
algorithms. We hit three degeneracies elsewhere in the system that each
independently destroyed the information credit assignment was supposed to
distribute, and none of them showed up in reward, loss, or entropy curves.

| § | Finding | Where it lives now |
|---|---|---|
| 4.1 | Bounded-logit confidence ceiling: max prob $\le e^b/(e^b+n-1) = 0.45$ | `models/policy_network.py` `TargetLogitHead` (the repaired head) |
| 4.2 | Action aliasing: entropy bonus biased by alias multiplicity; in fully aliased states it is the only gradient | `training/mappo.py` `compute_ship_action_mask` |
| 4.3 | Counterfactual residual amplification in the COMA advantage | **Earlier revision only.** The COMA head was removed; this section is a post-mortem |
| 5.1 | Credit for a transient agent population: attributed per-planet reward streams and traces, plus a team advantage (hybrid) | `training/attribution.py`, `training/reward.py`, `training/mappo.py` (`W_TEAM`, `team_value`, `compute_planet_gae`, `compute_team_gae`) |
| 5.3 | De-aliasing by consequence-distinct legality | `mappo.compute_ship_action_mask`, `rollout.compute_send_sizes`, `tests/capture_size_test.py` |
| 5.4 | Arrival-bucketed claim ledger (`COVERED_MARGIN`) | `training/rollout.py`, `training/config.py` |
| 5.5 | Exact on-policy replay under sibling-dependent masks | `mappo.recompute_log_probs_and_value` |
| 6 | Diagnostic discipline: denominators, conditioned ratios, derived chance baselines, negative controls | `training/metrics.py`, `training/train.py` |
| 7.5 | Mirror self-play standoff, exploration collapse onto `WAIT`, discount hiding the outcome | `training/train.py` (league), `training/mappo.py` (`ENTROPY_COEF`, `GAMMA`) |
| 7.6 | Hybrid credit beats attributed credit alone 76.6% / 89.2% / 87.0% head to head | commit "Hybrid credit assignment: per-planet advantage plus a team advantage" |

The results in §7.3 and §7.4 were logged on the earlier COMA-blend
configuration; the paper labels them as such.

## Blocking gaps before submission

Ordered by how much each one costs us with reviewers.

1. **Win rate against a fixed scripted opponent, for the current agent.** This
   is the headline number and it is absent. The scripted opponent
   (`precise_expansion`) lives only in the git history of this repository and
   has to be ported back first. 5 seeds, mean ± 95% CI.
2. **Ablation grid** (Table 2, all cells empty): full system; −unbounded logit;
   −de-aliasing; −team advantage; −attributed credit; −league; −attention;
   −claim ledger.
3. **Hybrid comparison statistics**: games per comparison, confidence
   intervals, and more than one training run per arm.
4. **External baselines**: IPPO, plain MAPPO (no attention or attribution), and
   a value-decomposition method adapted to the factored action space.
5. **§4.3 is unmeasured and now harder to measure.** It needs the COMA head of
   the earlier revision reinstated, with `std(coma_adv)` over active planets
   logged against `sqrt(2 * q_loss)`. Decide whether to do that or cut the
   section down to a remark.
6. **Realised `max_i pi(i)`** under the old bounded head and the new one.
   Directly confirms Proposition 1 empirically. Cheap.
7. **Re-measure `CAPTURE` share and overshoot** under arrival-time sizing. This
   is the test of the "trap action" hypothesis in §7.4.
8. **Report the massing / overkill / jointly-insufficient split** for the
   current configuration. The counter exists in `training/metrics.py`; the
   numbers are not in the paper.
9. **Stage-1-only alias measurement** (`floor as legality`, without
   distinctness) for the middle row of Table 1.
10. Re-measure `mean_distinct_sizes` **foreign-only** so Table 1's first and
    last rows compare the same population.
11. A figure showing the defective runs' reward, loss and entropy curves
    looking healthy. The paper's central "silent" claim currently rests on
    prose.

## Two metrics deliberately excluded

Both were logged in the COMA-blend revision, both were mis-defined, and neither
appears as a result. §6 discusses them as instrumentation failures instead.

- **`large_capture_success_rate`** — numerator counted planets that changed
  owner, gated to previously-non-active-player owners, and was not attributed
  to the `CAPTURE` action; denominator counted `CAPTURE` actions at large
  targets. Different populations.
- **`early_win_rate`** — `eliminations / terminations` where the elimination
  predicate is symmetric, so our agent being wiped out counted the same as our
  agent winning. Valid as a decisiveness measure, invalid as a win rate.

## Citation status

`references.bib` entries have authors, titles, venues and years from memory;
**page numbers, volumes and exact proceedings titles are unverified**.
Regenerate every entry from DBLP before submitting. Check three carefully: the
VDN entry (arXiv 2017, AAMAS 2018), the Wolpert & Tumer entry (2001 vs 2002),
and the newly added Baram, Tennenholtz & Mannor entry (UAI 2021).

## Missing metadata

Author affiliation, email, and the ACM copyright/DOI block are all
placeholders.
