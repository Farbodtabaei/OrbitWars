"""
Single source of truth for every shared constant across the engine, physics,
features, and training code. Every other module should import from here
rather than redefining values locally — we hit real cross-file drift bugs
multiple times before consolidating (MAX_PLANETS, MAX_FLEETS mismatches).

Anything marked "VERIFY" was inferred from earlier snippets and needs a
final check against your actual orbit_wars_jax.py / state_builder.py.
"""

# ============================================================
# Board / physics constants (must match orbit_wars_jax.py exactly)
# ============================================================
CENTER = 50.0
BOARD_SIZE = 100.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MAX_DISTANCE = 141.4  # ~ diagonal of a 100x100 board (sqrt(2)*100)

SUN_RADIUS = 10.0  # VERIFY: physics_masking.py used 10.0, but generate_planets_jax's
                    # overlap check references SUN_RADIUS without defining it locally —
                    # confirm this matches orbit_wars_jax.py's actual value exactly.

MIN_SOURCE_SHIPS = 10.0

# How over-covered a non-owned target must already be, by friendly fleets ALREADY
# IN FLIGHT that land in the same arrival window, before the claim ledger treats it
# as saturated and removes it from every source's candidate set.
#
# Strictly > 1 because an in-flight friendly is not a certainty (it can be
# intercepted before arrival), so a false "covered" reading makes planets skip live
# targets — the dangerous direction. Measured coverage ratios at redundant launches
# are heavily over-covered (p50 1.80, p75 3.26, p90 5.56), so the conservative end
# already suppresses ~83% of them: 1.2 admits 16.8%, 1.1 admits 7.5%, 1.5 admits
# 36.0%. Start conservative and watch mean_reward.
COVERED_MARGIN = 1.2
PLANET_CLEARANCE = 2.0  # VERIFY: used in generate_planets_jax overlap checks, value
                         # inferred/placeholder — confirm against your real constant.

SUN_BUFFER = 0.5  # VERIFY: used in compute_lead_angle.py's _segment_dist_to_sun

# ============================================================
# Fixed shapes (padding sizes) — MUST match orbit_wars_jax.py / state_builder.py
# ============================================================
MAX_PLANETS = 40      # confirmed fixed by competition rules; verified across all files
MAX_FLEETS = 500       # corrected after Test 3 crash revealed 200 was wrong
MAX_COMETS = 4          # concurrent active comet slots (state.comet_active length)
MAX_COMET_PATH_LENGTH = 33
MAX_EPISODE_COMET_SPAWNS = 5  # scheduled spawn events precomputed at reset (steps 51..451)
MAX_ACTIONS_PER_PLAYER = 30

MAX_AGENTS = 4          # game is always 2 or 4 players, never other counts
MAX_PRODUCTION = 5
MAX_STEPS = 500          # episodeSteps

# Planet generation rejection-sampling group counts — VERIFY these against your
# real orbit_wars_jax.py; only used if/when you adopt the scan-based
# generate_planets_jax rewrite from earlier in this conversation.
MIN_PLANET_GROUPS = 4    # PLACEHOLDER — confirm real value
MAX_PLANET_GROUPS = 10   # PLACEHOLDER — confirm real value
MIN_STATIC_GROUPS = 2    # PLACEHOLDER — confirm real value

# ============================================================
# Fleet-arrival / obstruction prediction (physics_masking_jax.py)
# ============================================================
HORIZON_STEPS = 101   # prediction horizon for _fleet_arrivals_jax_core; changing this
                        # requires the comet-window padding in _prepare_obstacles_from_state
                        # to be updated in lockstep (see physics/forecast.py notes)
COMET_PROXIMITY_THRESH = 5.0  # used by _comet_risk_on_path's distance-to-risk falloff

# ============================================================
# Lead-angle geometry (physics/lead_angle.py)
# ============================================================
CANDIDATE_HORIZON = 60  # how many future steps to search for a valid arrival window
                          # when computing a lead angle toward a moving target

# ============================================================
# Discounted forecast rollout (physics/forecast.py)
# ============================================================
FORECAST_STEPS = 10
FORECAST_GAMMA = 0.93   # discount factor per forecast step; ~7-27% weight remaining
                          # by step 25 depending on exact value — tune during training

# ============================================================
# Vision-restricted action space (features/vision.py)
# ============================================================
VISION_RADIUS = 40
MAX_VISIBLE_TARGETS = 10

# ============================================================
# Feature tensor shape (features/pairwise_features.py)
# ============================================================
NUM_OWNERSHIP_FEATURES = MAX_AGENTS + 1  # [self, opp1, opp2, opp3, neutral]

# Scalar feature count: the original 26 channels, MINUS matrix_dist_rank_norm
# (flagged as a near-redundant candidate vs matrix_dist_norm/matrix_travel_time_norm,
# not yet removed — keep at 26 until you actually decide to drop it) PLUS new
# forecast-derived channels (forecast_instability, forecast_fleet_loss_risk,
# forecast_future_ownership uses the ownership-onehot pattern separately).
# UPDATE THIS as you finalize which forecast channels get added — treat as the
# current running total, verify it matches pairwise_features.py's actual stack.
NUM_SCALAR_FEATURES = 30  # 26 original + 2 forecast (instability, loss_risk) + 2 static/orbiting flags (source, target)
NUM_FEATURES = NUM_SCALAR_FEATURES + NUM_OWNERSHIP_FEATURES

# ============================================================
# Ship-action categorical head (models/policy_network.py)
# ============================================================
SHIP_ACTION_HALF = 0
SHIP_ACTION_ALL = 1
SHIP_ACTION_CAPTURE = 2
SHIP_ACTION_WAIT = 3
NUM_SHIP_ACTIONS = 4

# ============================================================
# Reward shaping (training/reward.py)
# ============================================================
SHIP_VALUE_COEF = 0.5
SHIP_VALUE_NORM = 50.0        # normalizes ship-count deltas to a reasonable RL reward scale
PLANET_COUNT_COEF = 0.65 # was 0.5
PRODUCTION_COEF = 0.85 # was 0.2 -- production growth is the compounding quantity, so
                      # weight it closer to planet count; watch r_production against
                      # r_planet_count in W&B, since a planet capture moves BOTH.

STEP_PENALTY = 0.003           # small constant per-step cost, encourages decisive play
DENIAL_COEF = 0.3 # was 0.5
REINFORCEMENT_BONUS_COEF = 0.0 # was 0.3 
REINFORCEMENT_WASTE_PENALTY_COEF = 0.0 # was 0.5
CAPTURE_VALUE_COEF = 0.01
LARGE_TARGET_SHIP_THRESHOLD = 30.0

TERMINAL_ELIMINATION_WIN_REWARD = 45.0  # last opponent planet taken
TERMINAL_TIMEOUT_WIN_REWARD = 5.0       # leading at max steps, enemy still alive
TERMINAL_LOSS_REWARD = -10.0
TERMINAL_TIE_REWARD = 0.0
EARLY_WIN_COEF = 50.0  # added on elimination: 15 * (steps_left / episode_steps)