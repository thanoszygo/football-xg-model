# Data dictionary

## The raw shot table

Every column of the shot table built from StatsBomb Open Data (`data/processed/shots.parquet`),
exactly as StatsBomb names it. Analysed in [notebook 01](../notebooks/01_data_overview.ipynb) §3.

**Role:** **F** = candidate feature (known before the shot), **L** = leakage (known only after
the shot), **T** = target, **ID** = identifier or match information, **–** = no information.

| Column | Meaning | Example | Role |
|---|---|---|---|
| `id` | Unique ID of this event | `a9494c8c-…` | ID |
| `index` | Order of the event within the match | 1934 | ID |
| `period` | 1 = first half, 2 = second half | 2 | F |
| `timestamp` | Time within the period (hh:mm:ss.ms) | 00:07:11.053 | F |
| `minute`, `second` | Match clock at the shot | 52, 11 | F |
| `type` | Event type: always "Shot" in this table | Shot | – |
| `possession` | Number of the possession spell in the match (1, 2, 3, …) | 104 | ID |
| `possession_team`, `possession_team_id` | Team in possession during this spell | Chelsea | ID |
| `play_pattern` | How the possession started (regular play, corner, counter, …) | From Free Kick | F |
| `team`, `team_id` | Team of the shooter | Chelsea | ID |
| `player`, `player_id` | The shooter | Kurt Zouma | ID |
| `position` | The shooter's position in the line-up | Right Center Back | F |
| `location` | Where the shot was taken, `[x, y]` in yards | [112.3, 42.5] | F |
| `duration` | Seconds from the strike to the end of the event (ball flight) | 0.93 | **L** |
| `under_pressure` | An opponent was pressing the shooter | True / missing | F |
| `off_camera` | The event happened outside the camera view | True / missing | – |
| `out` | The ball went out of play after the event | True / missing | **L** |
| `related_events` | IDs of linked events, e.g. the save or block that followed | [9465…] | **L** |
| `shot_statsbomb_xg` | xG from StatsBomb's own model | 0.197 | **L** (benchmark) |
| `shot_end_location` | Where the ball ended up, `[x, y(, height)]` | [120.0, 43.3, 0.9] | **L** |
| `shot_key_pass_id` | ID of the pass that assisted the shot | ca8c… | F (via the pass) |
| `shot_body_part` | Right foot, left foot, head, other | Head | F |
| `shot_type` | Open play, free kick, penalty, corner | Open Play | F |
| `shot_outcome` | Goal, saved, blocked, off target, … | Goal | **T** |
| `shot_technique` | Normal, volley, half volley, lob, … | Normal | F |
| `shot_first_time` | Shot without controlling the ball first | True / missing | F |
| `shot_one_on_one` | Shooter alone against the goalkeeper | True / missing | F |
| `shot_aerial_won` | Shot after winning an aerial duel | True / missing | F |
| `shot_open_goal` | Goal not defended by the goalkeeper | True / missing | F |
| `shot_follows_dribble` | Shot straight after beating an opponent | True / missing | F |
| `shot_redirect` | Shot that redirects another shot (a touch on a shot) | True / missing | F |
| `shot_deflected` | Shot deflected on its way | True / missing | **L** |
| `shot_saved_off_target` | Saved, although it was going wide | True / missing | **L** |
| `shot_saved_to_post` | Saved onto the woodwork | True / missing | **L** |
| `shot_freeze_frame` | Positions of nearby players at the moment of the shot | list of players | F |
| `match_id` | StatsBomb match ID | 3754217 | ID |
| `match_date` | Date of the match | 2015-09-19 | ID |
| `home_team`, `away_team` | Teams in the match | Chelsea, Arsenal | ID |
| `home_score`, `away_score` | **Final** score: includes this shot's result | 2, 0 | **L** |
| `competition` | League-season (added by us) | Premier League 2015/16 | ID |

## The model table

One row per open-play shot (`data/processed/features.parquet`), built in
[notebook 03](../notebooks/03_cleaning_features.ipynb). **Role:** **ID** = identifies the shot
(used to split the data and for analysis, never as a feature), **T** = target,
**B** = benchmark, **F** = feature.

| Column | Meaning | Role | From |
|---|---|---|---|
| `id`, `match_id`, `competition`, `team`, `player`, `position` | Who and where; `match_id` keeps a match's shots together when splitting train and test | ID | raw |
| `is_goal` | The shot was a goal | **T** | raw |
| `statsbomb_xg` | StatsBomb's xG for this shot | **B** | raw |
| `x`, `y` | Shot location on the 120 × 80 pitch (goal line at x = 120, centre at y = 40) | F | raw |
| `distance`, `angle` | Yards to the centre of the goal; how wide the goal looks (degrees) | F | 02 §2 |
| `body_part` | Foot, Head, Other (left and right foot grouped) | F | 02 §3 |
| `technique` | Normal, Volley, Half Volley, Lob, Other (backheel, overhead kick, diving header grouped) | F | 02 §3 |
| `play_pattern` | How the possession started; "Other" folded into "Regular Play" | F | 02 §4 |
| `assist_type` | How the chance was created: cross, cut-back, through ball, set piece, ground or lofted pass, or none | F | 03 §3 |
| `under_pressure`, `first_time`, `one_on_one`, `aerial_won`, `open_goal`, `redirect` | Yes/no flags from StatsBomb (missing = no) | F | 02 §3 |
| `rebound` | Same team shot at most 3 seconds earlier | F | 03 §4 |
| `after_ball_win` | Shot straight after winning the ball | F | 03 §4 |
| `defenders_in_cone` | Defenders between the ball and the two posts | F | 03 §5 |
| `nearest_defender_distance` | Yards from the shooter to the closest defender | F | 03 §5 |
| `gk_distance_to_goal` | Yards from the goalkeeper to the centre of the goal | F | 03 §5 |

## Added features

Two more tables are joined onto the model table by shot `id`
(`data.load_model_table`). Every value is known **before** the shot; team-level values use
earlier matches only. **Used** = in the final model (`models.WITH_CONTEXT`).

| Column | Meaning | Built in | Used |
|---|---|---|---|
| `goal_visible` | Share of the goal mouth with an open straight path past every opponent (0–1) | [05](../notebooks/05_new_features_and_models.ipynb) | yes |
| `gk_angle_off_line` | Degrees between the keeper and the ball → goal-centre line | 05 | yes |
| `carry_after_pass` | Yards from where the key pass arrived to where the shot was taken | 05 | yes |
| `gk_distance_to_shooter` | Yards from keeper to shooter | 05 | no: near-copy (VIF 142) |
| `close_opponents` | Outfield opponents within 2 yards of the shooter | 05 | no |
| `key_pass_height`, `key_pass_length` | Height and length of the key pass | 05 | no |
| `weak_foot` | Foot shot with the foot the player uses for fewer passes | [06](../notebooks/06_beating_statsbomb_and_test_set.ipynb) | yes |
| `score_difference` | Shooting team's goals minus the opponent's, before the shot | 06 | yes |
| `possession_seconds`, `possession_passes` | Time and passes from the start of the possession | 06 | no |
| `dribble_before` | The shooter completed a dribble in the 5 seconds before | 06 | no |
| `inswinging_pass`, `outswinging_pass` | How the key pass curved | 06 | no |
| `minute`, `home` | Match minute; the shooting team plays at home | 06 | no |
| `team_form`, `opponent_form` | Points per match over the previous 5 matches | 06 | no |
| `team_shots_per_match`, `opponent_shots_conceded_per_match` | Season averages before the match | 06 | no |

Data provided by StatsBomb (Hudl).
