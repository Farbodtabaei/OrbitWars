# 🚀 Planet Wars AI: 24-Feature Spectrum Cheat Sheet

This master document details the structured feature vector calculated for every valid `(Source, Target)` permutation on the game board. These values are completely optimized via unique caching tracks and a vectorized broadcast matrix layer to fit neural network inputs seamlessly.

---

## 🟢 Section 1: Source Planet Metrics (Indices 0 – 2)

| Index | Feature Code | Mathematical Calculation / Rule | Target Bounds | Strategic AI Meaning |
| :---: | :--- | :--- | :---: | :--- |
| **0** | `source_support_capacity` | `0.7 * min(src_ships / 200, 1.0) + 0.3 * (src_prod / 5.0)` | `[0.0, 1.0]` | Measures if this base can afford to launch or reinforce others without crippling itself. |
| **1** | `source_threat` | `min(enemy_fleets_to_source / (src_ships + 1.0), 1.0)` | `[0.0, 1.0]` | Evaluates the immediate pressure from enemy armadas flying straight at this base. |
| **2** | `source_ships_absolute` | `min(src_ships / 500.0, 1.0)` | `[0.0, 1.0]` | Cleanly scales raw fleet mass so large numbers don't destabilize model weights. |

---

## 🔵 Section 2: Target Planet Metrics (Indices 3 – 8)

| Index | Feature Code | Mathematical Calculation / Rule | Target Bounds | Strategic AI Meaning |
| :---: | :--- | :--- | :---: | :--- |
| **3** | `target_capture_value` | `tgt_production / max(tgt_ships + 1.0, 1.0)` | `[0.0, 5.0+]` | Calculates the economic ROI—high yield means a weak target with excellent production value. |
| **4** | `target_defensibility` | `total_friendly_pressure / max(total_pressure_ships, 1.0)` | `[0.0, 1.0]` | Proportional local defense odds. *Includes static neighbors + incoming fleets.* |
| **5** | `target_threat` | `min(enemy_fleets_to_target / (tgt_ships + 1.0), 1.0)` | `[0.0, 1.0]` | Identifies if the enemy is aggressively trying to capture or reinforce this planet. |
| **6** | `target_ships_absolute` | `min(tgt_ships / 500.0, 1.0)` | `[0.0, 1.0]` | Cleanly scales target fleet size for model input layers. |
| **7** | *Placeholder* | Hardcoded constant: `0.0` | `0.0` | Static spacer slot for structural model layer padding consistency. |
| **8** | `target_ownership` | `1.0` if Mine \| `-1.0` if Enemy \| `0.0` if Neutral | `{-1, 0, 1}` | Explicit categorical indicator tracking who controls the territory. |

---

## 🟡 Section 3: Pairwise / Tactical Vectors (Indices 9 – 15)
*Note: These metrics utilize the broadcast matrix variables that simulate the flight timeline.*

| Index | Feature Code | Mathematical Calculation / Rule | Target Bounds | Strategic AI Meaning |
| :---: | :--- | :--- | :---: | :--- |
| **9** | `sim_safe_ship_ratio` | `log((src_ships + 1.0) / (simulated_target_garrison + 1.0))` | Unbounded (`[-∞, +∞]`) | Log-ratio of your fleet vs. what the target will have **after** its transit-time production. |
| **10**| `production_ratio` | `src_production / max(tgt_production, 1.0)` | `[0.0, 5.0]` | Long-term sustainability ratio. High values mean you can safely absorb attrition. |
| **11**| `sim_fleet_advantage` | `(ships_to_send - sim_target_garrison) / max(total, 1.0)` | `[-1.0, 1.0]` | True simulated battle margin. Values `> 0` indicate a projected conquest victory. |
| **12**| `distance_normalized` | `raw_distance / 141.4` (Diagonal of a 100x100 grid) | `[0.0, 1.0]` | Spatial separation indicator. Closer means faster response times. |
| **13**| `travel_time_norm` | `(raw_distance / fleet_intercept_speed) / 50.0` | `[0.0, 1.0+]` | Explicit time-delay factor telling the model when its action will actually execute. |
| **14**| `position_uncertainty`| `0.0` if Static \| `(angular_velocity * travel_steps) / pi` | `[0.0, 1.0+]` | Measures orbit shift. Tells the bot if a target will swing wildly away mid-transit. |
| **15**| `ally_support_norm` | `min(friendly_fleets_already_en_route / 200.0, 1.0)` | `[0.0, 1.0]` | Keeps track of help already on the way so the bot doesn't over-commit reinforcements. |

---

## 🟣 Section 4: Global & Strategic Balances (Indices 16 – 19)

| Index | Feature Code | Mathematical Calculation / Rule | Target Bounds | Strategic AI Meaning |
| :---: | :--- | :--- | :---: | :--- |
| **16**| `target_local_balance`| `(total_friendly - total_enemy) / max(total, 1.0)` | `[-1.0, 1.0]` | Regional sector balance. Tells the bot if it dominates or is failing the local area. |
| **17**| `my_planets_norm` | `owned_planets_count / max(total_map_planets, 1)` | `[0.0, 1.0]` | Macro game-state context. Represents your current percentage of board control. |
| **18**| `enemy_planets_norm`| `enemy_planets_count / max(total_map_planets, 1)` | `[0.0, 1.0]` | Macro enemy context. Tracks how close the opponent is to global victory. |
| **19**| `time_remaining` | `(500.0 - current_step) / 500.0` | `[0.0, 1.0]` | Match progression clock. Forces the model to shift from greed to urgency near limits. |

---

## 🔴 Section 5: Defense & Holdability Timelines (Indices 20 – 23)

| Index | Feature Code | Mathematical Calculation / Rule | Target Bounds | Strategic AI Meaning |
| :---: | :--- | :--- | :---: | :--- |
| **20**| `source_loss_risk` | `1.0` if timeline simulation falls `≤ 0` else `-1.0` | `{-1.0, 1.0}` | **Doom Flag**: Signals an immediate, active defense crisis at your source location. |
| **21**| `source_local_balance`| Static neighbors balance within `30.0` of source | `[-1.0, 1.0]` | Local defensive insulation check around your source planet's immediate neighbors. |
| **22**| `target_holdability` | `1.0` if `sim_garrison > 0` and owned by me else `0.0` | `{0.0, 1.0}` | Security confirmation. Identifies if a friendly base is actively surviving its current threats. |
| **23**| `reinforcement_value`| `1.0` if `tgt_owner == 0` and `enemy_incoming > tgt_ships` | `{0.0, 1.0}` | Panic beacon. Flashes `1.0` to tell the AI that a friendly base needs emergency ship transfers. |

---
*Generated exclusively for the optimized pipeline configuration.*
