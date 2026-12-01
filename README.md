# OrbitWars MARL

Cooperative multi-agent reinforcement learning for **Orbit Wars**, a real-time
strategy game from a Kaggle simulation competition. One player controls many
planets; here **every owned planet is its own agent**, and the research question
is how to make those agents attack together instead of independently.

Everything is written in JAX: the game engine, the physics used for aiming and
forecasting, the feature pipeline and the MAPPO trainer are jitted and vmapped
end to end, so a full training iteration (64 environments x 128 steps, then
PPO) runs on a single GPU without leaving the device.

## The problem

In Orbit Wars a player launches fleets from owned planets to capture neutral
and enemy planets on a 100x100 board with a sun at the centre
([full rules](docs/GAME_RULES.md)). Three properties make it a hard
coordination problem:

- **Delayed consequences.** A fleet takes tens of steps to arrive, and the
  target keeps producing ships while it is in flight.
- **Joint action is required.** A strong planet often cannot be taken by any
  single source, so several planets must send fleets that land together.
- **The agent set changes.** Capturing a planet creates an agent and losing one
  destroys it, so per-agent credit cannot simply be indexed by a fixed slot.

## Approach

| Component | What it does | Code |
|---|---|---|
| Per-planet agents, shared parameters | Each owned planet scores up to 10 visible targets (35 features per source-target pair), picks a target, then picks a fleet size: `HALF`, `ALL`, `CAPTURE` (exactly what is still needed) or `WAIT`. | [policy_network.py](marl/models/policy_network.py), [pairwise_features.py](marl/features/pairwise_features.py), [vision.py](marl/features/vision.py) |
| Self-attention across source planets | A planet's decision can depend on what its siblings see. The attended context feeds both policy heads and the critic. | [policy_network.py](marl/models/policy_network.py) |
| Claim ledger | Planets commit in sequence within a step and share a ledger of ships already promised to each target, bucketed by predicted arrival time. A target leaves later planets' candidate sets once it is covered, so massing is possible and piling on is not. | [rollout.py](marl/training/rollout.py), [physics_masking_jax.py](marl/physics/physics_masking_jax.py) |
| De-aliased action space | A sizing action is legal only if its realised fleet size differs from every other legal action, so the policy never spends probability on two labels for one outcome. Verified by enumerating the whole input domain. | [mappo.py](marl/training/mappo.py), [capture_size_test.py](marl/tests/capture_size_test.py) |
| Hybrid credit assignment | The engine step is recomposed to recover which fleet arrived where, so each capture is credited to the planets whose ships delivered it. Each planet has its own reward stream, value estimate and GAE trace. A second, team-level critic supplies a team advantage, and the policy trains on the sum of the two standardised advantages. | [attribution.py](marl/training/attribution.py), [reward.py](marl/training/reward.py), [mappo.py](marl/training/mappo.py) |
| League self-play | The learner plays against frozen past checkpoints drawn from a pool rather than a live mirror of itself, which removes the symmetric standoff that mirror self-play converged to. | [train.py](marl/training/train.py) |
| Exact physics for aiming and sizing | Lead angles for orbiting targets, sun and planet obstruction checks, and a timeline of in-flight arrivals that `CAPTURE` sizes against. | [lead_angle.py](marl/physics/lead_angle.py), [physics_masking_jax.py](marl/physics/physics_masking_jax.py), [forecast.py](marl/physics/forecast.py) |
| Cooperation diagnostics | Metrics that separate productive massing from overkill, measure action aliasing, and decompose the reward term by term. | [metrics.py](marl/training/metrics.py) |

The network has about 271k parameters and is trained with MAPPO.

## Repository layout

```
marl/
  engine/      JAX game engine and auto-reset environment wrapper
  physics/     lead-angle solver, arrival timelines, short-horizon forecast
  features/    vision-restricted candidate selection and pairwise features
  models/      actor-critic network; scripted heuristic agent used in tests
  training/    config, rollout, MAPPO update, rewards, attribution, metrics, train loop
  scripts/     play a match from a checkpoint, benchmark the engine, plot a training log
  tests/       regression and invariant tests
  paper/       draft write-up (see Status)
  COLAB.md     runbook for training on Google Colab
docs/
  GAME_RULES.md
Dockerfile     CUDA image with JAX, Flax, Optax and W&B
```

## Quick start

```bash
cd marl
pip install -e ".[cpu]"      # or ".[cuda]" on a machine with an NVIDIA GPU

python training/train.py     # resumes from ./checkpoints if one exists
```

Useful environment variables:

| Variable | Effect |
|---|---|
| `ORBITWARS_CHECKPOINT_DIR` | Where checkpoints are written (default `checkpoints/`) |
| `WANDB_MODE` | `online` (default), `offline` or `disabled` |

Hyperparameters live at the top of [train.py](marl/training/train.py); game and
reward constants live in [config.py](marl/training/config.py). For Colab, follow
[COLAB.md](marl/COLAB.md).

Play one match with a trained checkpoint and save a replay:

```bash
python scripts/play_match.py --checkpoint checkpoints/checkpoint_000399.pkl
```

## Tests

Each test file is a standalone script that prints its measured values and exits
non-zero on failure:

```bash
cd marl
python tests/run_all.py                 # everything
python tests/capture_size_test.py       # one file
```

| Test | What it establishes |
|---|---|
| [capture_size_test.py](marl/tests/capture_size_test.py) | Fleet-sizing and legality rules, enumerated over their whole input domain: no two legal actions share a size, and no expressible size is lost. |
| [capture_engine_test.py](marl/tests/capture_engine_test.py) | A fleet of exactly the solved `CAPTURE` size really captures the planet when flown through the engine, with enemy and allied fleets in flight. |
| [arrival_timeline_test.py](marl/tests/arrival_timeline_test.py) | The predicted timeline of in-flight arrivals matches the engine ship for ship. |
| [checkpoint_wandb_test.py](marl/tests/checkpoint_wandb_test.py) | Checkpoints and the W&B run survive a crash or interrupt and resume correctly. |

## Status

This is research in progress, not a finished result.

- Hybrid credit against per-planet-only credit, seat-balanced head-to-head at
  matched training iterations: 76.6% wins at iteration 49, 89.2% at 99 and
  87.0% at 149 (recorded with the change, commit `ebcb2bd`).
- There is no multi-seed evaluation and no comparison against an external
  baseline yet.
- [marl/paper/](marl/paper/) is a draft describing an earlier iteration that
  used a COMA counterfactual critic. The code has since moved to the hybrid
  credit scheme above, and the draft has not been updated to match.

## History

Earlier phases of the project (imitation learning, evolution strategies, a
single-policy PPO agent, a rule-based agent and the Kaggle submission packages)
were removed from the tree to keep the repository focused. They remain in the
git history; the last commit containing them is `ebcb2bd`.

The game itself comes from
[kaggle-environments](https://github.com/Kaggle/kaggle-environments); the engine
in [marl/engine/](marl/engine/) is a JAX reimplementation of it.
