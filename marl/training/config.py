"""Shared constants for the engine, physics, features and training code.

Import from here rather than redefining locally; cross-file drift on MAX_PLANETS
and MAX_FLEETS caused real bugs before this was consolidated.
"""

# ============================================================
# Board / physics (must match orbit_wars_jax.py)
# ============================================================
CENTER = 50.0
BOARD_SIZE = 100.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MAX_DISTANCE = 141.4  # diagonal of a 100x100 board
SUN_RADIUS = 10.0
SUN_BUFFER = 0.5  # lead_angle._segment_dist_to_sun clearance
MIN_SOURCE_SHIPS = 10.0

# How over-covered a non-owned target must be, by friendly fleets already in flight
# landing in the same window, before the claim ledger drops it from every candidate
# set. Strictly > 1: an in-flight friendly can still be intercepted, and a false
# "covered" reading makes planets skip live targets, which is the dangerous direction.
COVERED_MARGIN = 1.2

# ============================================================
# Fixed shapes (padding sizes)
# ============================================================
MAX_PLANETS = 40
MAX_FLEETS = 500
MAX_COMETS = 4
MAX_COMET_PATH_LENGTH = 33
MAX_EPISODE_COMET_SPAWNS = 5
MAX_ACTIONS_PER_PLAYER = 30
MAX_AGENTS = 4
MAX_PRODUCTION = 5
MAX_STEPS = 500

# ============================================================
# Fleet-arrival / obstruction prediction (physics_masking_jax.py)
# ============================================================
# Changing this requires updating the comet-window padding in lockstep.
HORIZON_STEPS = 101
COMET_PROXIMITY_THRESH = 5.0

# ============================================================
# Lead-angle geometry (physics/lead_angle.py)
# ============================================================
CANDIDATE_HORIZON = 60  # future steps searched for a valid arrival window

# ============================================================
# Discounted forecast rollout (physics/forecast.py)
# ============================================================
FORECAST_STEPS = 10
FORECAST_GAMMA = 0.93

# ============================================================
# Vision-restricted action space (features/vision.py)
# ============================================================
VISION_RADIUS = 40
MAX_VISIBLE_TARGETS = 10


# ============================================================
# Feature tensor shape (features/pairwise_features.py)
# ============================================================
NUM_OWNERSHIP_FEATURES = MAX_AGENTS + 1  # [self, opp1, opp2, opp3, neutral]
# 26 original + 2 forecast (instability, loss_risk) + 2 static/orbiting flags.
NUM_SCALAR_FEATURES = 30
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
# Ship value is scaled by SHIP_VALUE_COEF / SHIP_VALUE_NORM = 0.01 per ship.
SHIP_VALUE_COEF = 0.5
SHIP_VALUE_NORM = 50.0
PLANET_COUNT_COEF = 0.65
PRODUCTION_COEF = 0.85
DENIAL_COEF = 0.3  # paid BOTH ways: taking from a rival, and losing to one

# Territory RENT: paid every step on production currently held, not just on the
# step it changes hands. Every other term is an event-delta, so in mirror self-play
# a capture and the mirror's recapture cancel and attacking is worth ~0 in the long
# run -- which is exactly what the critic learned (ev 0.886) before the policy went
# to 95% WAIT. Rent makes a planet worth the steps you hold it for, so taking one at
# step 50 pays 9x taking it at step 450. That is what "conquer quickly" has to mean
# in the reward. A 3-production planet held 300 steps is worth 0.005*3*300 = 4.5,
# comparable to the one-time capture bundle, so it roughly doubles a capture's value
# and makes the value time-dependent.
PRODUCTION_RATE_COEF = 0.005

# Per step, shared equally across the planets a player owns. At 0.003 this was
# -1.5 over a 500-step episode against a 30-point terminal pot -- no cost to
# stalling at all, and the policy duly stalled. At 0.02 it is -10, a third of the
# pot, so dragging a game to the step limit is a real loss and finishing early is
# worth something. Symmetric across players, so it biases toward ENDING the game
# (only elimination ends it early), not toward either side winning.
STEP_PENALTY = 0.02

# Size premium on a capture, against (garrison + 10 * production). Must stay ABOVE
# SHIP_VALUE_COEF / SHIP_VALUE_NORM (0.01), where it exactly cancels the combat ship
# loss and every capture is worth the same regardless of garrison. At 0.02 the net
# premium is +0.01 per garrison ship, so a 120-ship planet pays ~2x a 5-ship one.
CAPTURE_VALUE_COEF = 0.02
LARGE_TARGET_SHIP_THRESHOLD = 30.0

TERMINAL_ELIMINATION_WIN_REWARD = 45.0  # last opponent planet taken
EARLY_WIN_COEF = 50.0  # added on elimination, scaled by steps_left / episode_steps

# Timeout pot, scaled by a zero-sum ship-share margin in [-1, 1]. GAME_INFO's own
# rule is "most ships on planets + in fleets wins", so this IS the objective; the
# old flat +5/-10/0 paid the same for winning by one ship as by the whole board,
# which left ~85% of episodes with no gradient toward actually ending ahead.
TERMINAL_TIMEOUT_MARGIN_POT = 30.0

# Share of the timeout margin measured on production rather than ships. Ships are
# the game's literal tiebreak but are hoardable; production is not. See
# reward._dominance_margin.
TIMEOUT_PRODUCTION_WEIGHT = 0.6
