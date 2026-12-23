# Tracking and event data

Three passages: `c1` (Man City v Chelsea clip), `g1` (goal at 5:32), `g2` (goal at 92:43).
**These cover the passages only, not whole matches.** Private: positions of individual players. Do not publish.

All places are in metres on one pitch frame: `x` runs along the length from 0, `y` runs across from 0, `z` is ball height. Pitch size: `c1` 105 x 68 (assumed), `g1` and `g2` 101.0 x 65.6 (measured from the markings). Files join on `frame` and `track_id`.

| File | One row is |
|---|---|
| `tracking_*.csv` | one player, or the ball, in one frame |
| `events_*.csv` | one action, with its tactical context |
| `pass_options_*.csv` | one possible pass at one moment |

## Tracking
- `source`: **seen** = found in that frame. **filled** = joined between frames where the player was found. **placed from the head** = feet hidden. For the ball, **3d fit** = flight worked out in 3D; **as if on the ground** = height not known, so a ball in the air can look too far from the camera; **in the air: place of the player on it** = the player's place was used instead.
- `shirt` is filled only where the number was read. `attacking` is the goal that team attacks: left is x = 0.
- Player places are good to roughly half a metre near the camera and worse far away. Speeds are over 0.4 seconds.
- `c1` is 25 pictures a second. `g1` and `g2` are 30, but players were detected on about every other picture, so about half their rows are "filled".
- Missing: players out of shot; some players in the goal 2 scramble; the ball when it was hidden or in the air without a fit.

## Events
- Type, order, player and outcome were read from the video by eye. Places and context come from the tracking.
- `to_goal_m` is to the goal that team attacks. `opponents_goal_side` counts outfield players nearer that goal than the ball. `opponents_in_shot` is how many outfield opponents could be counted.
- `open_ground_m`: how far the ball could be run towards goal before an opponent met it. An estimate.
- `passes_on`: team-mates clearly open. An estimate. Blank where it was not worked out.
- `certainty` says where something was hidden. The last touch of goal 2 is likely, not certain.

## Pass options
- `label`: on, tight, covered or offside. `score` runs from 0 to 1 and is how often the pass got there across different assumptions. `into`: feet, run or space.
