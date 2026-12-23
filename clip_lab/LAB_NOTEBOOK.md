# Clip Lab notebook

A running record of each idea: what was tried, with what, how, and whether it worked.
Verdicts: GOOD, PARTIAL, BAD, PENDING. Footage and per-player data are never committed.

Test clip: 46.6 s, 1280x720, 30 fps, elevated camera behind the goal, professional 11v11.
Machine: 4 CPU cores, no GPU.

## 1. Is the clip usable? GOOD
- **Idea:** check speed, cuts and frame rate before measuring anything.
- **Used:** ffprobe, ffmpeg scene detection, on-screen match clock.
- **How:** compared clock time with video time; looked for hard cuts.
- **Result:** 45 s of clock in 45 s of video, no hard cuts found. The clip contains no goal (0-0 throughout).

## 2. Reading contacts by eye at 10-15 fps. PARTIAL
- **Idea:** crop and enlarge around the ball at each contact to find who touched it.
- **Used:** ffmpeg crops tiled into contact sheets.
- **Result:** order of events is clear. Three things stayed unclear: last touch in the touchline
  challenge (0:07.6), what the keeper saved with (0:13.0), and whether a defender touched the rebound (0:13.3).

## 3. Player and ball detector. GOOD for players, ball PENDING
- **Idea:** pretrained detector, no training on this footage.
- **Used:** RF-DETR Medium (COCO weights) on CPU, whole frame plus six overlapping tiles for small objects.
- **Problem:** the package's default weights host was blocked here; the same official file is on Google storage.
- **Result:** test frame gave 19 people at 0.60-0.87 confidence. About 0.7 s whole frame, 1.4 s for tiles.

## 4. Finding the painted lines. GOOD
- **Idea:** lines are thin and bright on green, so no learned model is needed.
- **Used:** OpenCV top-hat filter, green-pitch mask, small-blob removal, broadcast graphics masked out.
- **Result:** all visible markings come out cleanly. Goal net and players leak in; the fit tolerates them.

## 5. Camera position from hand-picked points. PARTIAL
- **Idea:** solve one fixed 3D camera (position, lens) with pan, tilt, roll and zoom per frame.
- **Used:** SciPy least squares; about 10 picked landmarks in each of two frames; standard pitch dimensions.
- **Result:** within roughly 0-7 px. Two of my picked points were wrong (far box corner, touchline crossing);
  the solver exposed both as outliers of 18-50 px.

## 6. Refining the camera on the painted lines. GOOD
- **Idea:** slide the virtual pitch until it sits on the detected lines.
- **Used:** distance transform + robust least squares over 9 frames sharing one camera position.
- **Result:** median error 0.00-0.21 px on those frames. Camera about 35.7 m behind the goal line, 18.6 m high.
- **Limit:** assumes a 105 x 68 m pitch. Errors in metres grow with distance from the camera.

## 7. Tracking the camera through every frame. GOOD, one weak spot
- **Idea:** predict each frame's camera from background motion, then re-fit to the painted lines.
- **Used:** OpenCV optical flow + homography for the prediction, step 6 for the correction.
- **Result:** all 1,399 frames solved; median line error rounds to 0 px. Frames 1341-1364 (fast swing at 0:44.7)
  and 48-53 (quick zoom) fit less well, because of motion blur and fewer clear lines.

## 8. Testing the camera on hidden markings. GOOD
- **Idea:** hide a marking, solve without it, then measure how far the prediction misses.
- **Result (90% of points within):** six-yard box 0.03 m, penalty arc 0.06 m, penalty area 0.08 m, centre circle 0.23 m.
- **Caveats:** the shared camera position had already been fitted using these markings, so this is not fully
  independent. Points over 12 px off were treated as hidden by players and left out, which flatters the figures.
- **Bonus check:** a piece of litter about 70 m up the pitch stayed within about 0.4 m for 160 frames.

## 9. Body pose. MediaPipe BAD, RF-DETR keypoints GOOD
- **Idea:** compare two pretrained models on 7 enlarged player crops (players are about 50-80 px tall).
- **Result:** MediaPipe Heavy posed the wrong person or nobody in 4 of 7. RF-DETR Keypoint Preview found the right
  player in 7 of 7, but adds duplicate skeletons that need filtering. About 1.2 s per crop on CPU.
- **Limit:** neither gives toes, so the exact part of the foot touching the ball is not measured.

## 10. Player tracking in metres. GOOD on the first 115 frames
- **Idea:** match players by position on the pitch instead of in the picture, so camera moves do not matter.
- **Used:** foot point on the ground plane, alpha-beta motion filter, Hungarian matching, shirt-colour rules (HSV).
- **Result:** 17 people followed without a break; all 10 City outfield players found; kit colour consistent per track.
- **Problem:** some IDs break when two players overlap; these need joining up.

## 11. Ball tracking. Three attempts
- **v1 BAD:** best path through all candidates locked onto a piece of litter, which was visible more often than the ball.
- **v2 PARTIAL:** ignoring anything that never moves fixed that, but took over 2 minutes and jumped to a distant boot
  when the ball was hidden.
- **v3 GOOD:** batched camera maths (about 6 s) plus a 42 m/s speed limit. Leaves gaps where the ball is hidden.

## 12. Ball speed and height from one camera. GOOD in simulation, real clip PENDING
- **Idea:** between touches a ball either rolls or flies. Fit both through the camera and keep the better one.
- **Used:** rolling with friction; flight with gravity and air drag (size 5 ball); BIC to choose; 95% range from the fit.
- **Test:** 4 simulated balls through the real camera with 1 px noise. Rolling/flying correct 4 of 4 and
  true speed inside the range 4 of 4.
- **Limit:** short flights give wide ranges. Four cases is a sanity check, not proof of accuracy.

## 13. Checking the clock. GOOD, and it changed every speed
- **Clue:** the ball's position repeated exactly every sixth frame.
- **Test:** compared every frame with the one before. All 232 repeats sit at the same step in the cycle (frames 5, 11, 17...).
- **Finding:** the file says 30 fps but holds 25 fps footage with every sixth frame copied. Ignoring this makes short-window
  speeds up to 20% too high and invents fake "touches".
- **Fix:** all speeds now use the true 25 fps clock. The goalkeeper's pass went from 6 fake pieces to one roll plus its start.
- **Lesson:** check for copied frames before measuring speed in any video.

## 14. Ball speeds on the real clip. GOOD where the ball is in clear view
Speed at the start of each free stretch. Ranges cover measurement noise only, not every possible error.

| Stretch | Best fit | Speed (95% range) | Fit error |
|---|---|---|---|
| Goalkeeper's wide pass, 0:03.1 | rolling | 15.6 m/s (15.3-15.8) | 0.9 px |
| Pass to the touchline, 0:05.9 | rolling | 12.6 m/s (12.0-13.1) | 0.6 px |
| Through ball, 0:10.9 | rolling | 9.1 m/s (8.8-9.4) | 1.1 px |
| Second shot, 0:13.7 | flying | about 16.5 m/s, 60 km/h (15.4-19.5) | 0.4-0.7 px |

- **Second shot:** tied to the shooter's feet at contact. Three start frames agree. It crossed the goal line
  about 1.2 m outside the post (0.8-1.25 m).
- **Left out:** the first shot at 0:13.0. Only 3 clear ball frames exist before the block, so there is no honest number.
- **Doubt:** the goalkeeper's pass slows at 8 m/s2, the most the model allows, so a skid or small hops are likely.

## 15. Joining broken player IDs. GOOD, thresholds tuned on this clip
- **Idea:** join two tracks if the kit matches and one could have run to where the other starts.
- **Result:** 7 repairs, including the second shooter, who was split in two at the first shot. The join distance was
  loosened to get that one, so it needs testing on other footage.

## 16. Automatic possession and events. GOOD
- **Idea:** the ball belongs to the player whose lower body is nearest in the picture; flag it as contested if an opponent
  is just as close.
- **Result:** with no hand input it gave the same order of possession as the frame-by-frame reading, including the turnover
  at 0:10.1 and both shots.
- **Problem:** "near the ball" is not "touched the ball". It credits a defender at 0:10.4 and 0:13.1 where a touch is unclear.

## 17. Pressure, offside line and space control. PARTIAL
- **Used:** distance to nearest opponents; second-last defender or ball; time for each player to reach every square metre.
- **Result:** plausible numbers. At 0:10.1 the ball carrier had an opponent within 1 m. City's modelled share of the penalty
  area rose from 24% at 0:10.0 to 42% at 0:12.9.
- **Limit:** feet positions are good to roughly half a metre, so tight offside calls are not possible. Space control is a
  model with assumed running speeds, and only covers players in view.

## 18. Did the rebound touch #6? Leans no
- **Idea:** if one free flight explains the ball from the block to the second shot, nothing hit it on the way.
- **Result:** one flight fits 14 ball positions to 1.2 px. Allowing an extra touch was not worth its added complexity (BIC).
- **Limit:** a light brush cannot be ruled out. Reported as "no measurable change of direction", not "no touch".

## 19. How much of the goal the goalkeeper covered. GOOD, estimated
- **Idea:** look from the ball towards the goal and measure the share of the opening hidden by the goalkeeper's body.
- **Result:** ball to goalkeeper went from 9.4 m (0:12.3) to 2.4 m (0:13.0); share covered went from about 14% to 49%.
  With the body 20% thinner or thicker the last figure is 40-57%.
- **Limit:** body depth is not measured, and it assumes shots in straight lines.

## 20. Hearing the ball being struck. BAD
- The sound track in this file is completely silent, so nothing could be tested. Worth retrying on a clip with sound.

## 21. 3D view of the key moment. GOOD, with a rule about angles
- **Idea:** stand each skeleton on the pitch at the player's measured position, facing the camera, and view it from elsewhere.
- **Used:** RF-DETR keypoints, camera geometry, smoothing over 5 real frames, three.js in a local browser. Plain figures, no faces.
- **Result:** the shooter's foot met the ball at the right moment without being placed there.
- **Limit:** one camera cannot see depth within a body, so figures look flat from the side. Only views from the goal end and
  the shooter's end are used.

## 22. A false alarm
- A close-up seemed to show the ball tracker locked on to a player's head. It had not: the ball was not detected in that
  frame and the close-up fell back to a fixed spot. The clean-up step written to fix it removed nothing and is not used.

## 23. Checking the scale with player heights. GOOD
- **Idea:** if the scale is right, players should measure like real people wherever they stand.
- **Result:** 23 people, median 1.85 m, spread 0.08 m, and no real drift with distance (-0.005 m per 10 m, from 10 m to 88 m away).
- **Limit:** boxes include hair and a small margin, so heights read slightly tall. This checks scale, not any one player's height.

## 24. Running speed and distance. GOOD
- **Used:** half-second smoothing on the true clock; top speed held for 0.2 s.
- **Result:** top speeds from 8 to 30 km/h, all believable. Foot positions wobble by about 0.04-0.11 m around the smoothed path.

## 25. Open passing lanes. PROMISING, tiny sample
- **Idea:** measure how close opponents are to the line of each possible pass, allowing more room for longer passes.
- **Result:** before the through ball, the most open lane by far was to the player who received it. Before #31's pass, the
  receiver's lane was one of the two most open.
- **Limit:** two passes prove nothing. Needs a whole match to test.

## 26. Timeline chart. GOOD, and it caught a mistake
- The "deepest defender" line jumped 4 m at 0:08.6. That was a player leaving the picture, not the defence moving.
  The line now breaks there. Any team-shape number from one moving camera needs this check.

## 27. Second look at the unclear contacts. GOOD, and it corrected an earlier reading
- **Earlier reading (wrong):** "City foot likely touched the ball last at 0:10.1".
- **Idea:** enlarge the contact frames 9 times now that the ball's position is known, then test the claim with flight physics.
- **Result:** the foot against the ball has a white Chelsea sock, and the City boot is clear of it. One low flight fits
  19 ball positions from that contact to the City receiver at 0:10.9 to 0.7 px, at about 11-12 m/s. So nobody
  touched it in between. The Chelsea player played the ball under pressure. Whether it was a pass or a clearance is not known.
- **The block at 0:13.0:** the ball passed under the goalkeeper's right arm and turned back beside the leg.
  Leg contact is likely, not certain.
- **Entries 16 and 17** call this a turnover won by City. The order of possession is still right; the cause is corrected here.
- **Lesson:** kit details plus physics beat a first impression. The overhead map now uses the flight path too, because a
  ball in the air looks further away than it is.

## 28. Short film. GOOD
- **Used:** real clip at its true 25 fps, rings, ball trail and overhead map, captions that say how sure each fact is,
  then the block and rebound in 3D at one third speed from two viewpoints. 39 seconds, no names or faces added.
- **Pose for 8 players near the ball:** a crop that follows each player gave a full set for the 3D passage, better than
  crops around the ball.
- **Found by watching it:** one defender appeared twice in 3D. A flickering duplicate track caused it. Tracks seen in fewer
  than 60% of their frames are now dropped if they are short.
- The film stays private and is not in this repository.

## 29. Ball tracking on the corner, 0:40-0:46. BAD, then rescued by a different method
- **What failed:** the detector-based tracker followed litter behind the goal. The real ball was a fast blur, mostly out of shot.
- **What worked:** comparing each frame with the ones either side and ignoring players. It showed the ball arriving
  (0:43.6), being headed by Chelsea #28 (about 0:43.75) and leaving. The detector picked it up again from about 0:45.4,
  heading for the left touchline.
- **Lesson:** use frame differences as a second ball finder whenever the detector loses the ball.

## 30. Speed of the corner and the header. PARTIAL and BAD
- **Corner:** a flight from the left corner flag to the header fits, at about 28 m/s (100 km/h). Only 3 frames show the
  ball, the kick is out of shot, and swerve is ignored. Treat it as a rough guess that assumes it was a corner.
- **Header:** left out. The best flight still missed by about 5 px, against 1 px or less for the trusted speeds. Spin,
  a missed touch or camera error during the fast swing could each explain it.

## 31. Counting players at the corner. BAD
- **Automatic count:** 10 Chelsea outfield players against 6 City in the box. **Counted by eye at 0:43.4:** 8 against 5.
- **Cause:** the goal net and crowding break tracks, so some players are counted twice. Marking distances from this passage
  are not reported.
- **Next idea:** when two same-kit tracks stay under 1 m apart and rarely appear in the same frame, merge them.

## 32. Middle of the clip, 0:15-0:40. GOOD tracking, little football
- Play was stopped before the corner. Looking at one frame in three still gave steady tracks for the players in view, which
  cuts detection time by two thirds. That suits slow play; it is untested on fast play.
- No ball speeds here: the ball was out of shot.

## 33. Fixing the double count. PARTIAL
- **Correction to entry 31:** the by-eye count of 8 Chelsea outfield players was wrong. Zoomed in, there are **9** Chelsea and
  5 City players in the box at 0:43.4. The one missed stands about 3 m inside the edge of the area.
- **Idea:** track the whole passage in one go so each player keeps an identity from the quiet spell before the corner, then
  merge same-kit tracks that stay within 1.2 m but are rarely detected in the same frame.
- **Result:** Chelsea 10 -> 9 (correct). City 6 -> 6 (true answer 5). Checked by eye at this one moment only.

## 34. Tactical commentary. GOOD on this passage, numbers measured, wording written by hand
- **Idea:** pause the film at seven moments and show the tactical picture: which passing lines were clear, where City's
  players had shifted, who was goal side, who was near the rebound.
- **Used:** player tracks and ball position. A line counts as clear when no opponent in view is within 2.5 m of it. That
  distance was chosen by hand for this clip.
- **Checks:** lines were re-measured 400 times with 0.35 m of random error on each axis (about half a metre in all), and a few
  frames either side. The script refuses to render if a number in a caption no longer matches the tracks.
- **Corrected in entry 35:** the passing-line rule was too strict, and the 0:10 finding below is wrong.
- **Result:** when the goalkeeper passed, 4 of 10 City outfield players in view were in the left third; at 0:07 it was 7 of 9.
  At 0:10 an opponent was within about 1 m of every line to a Chelsea team-mate in view. At 0:12 one Chelsea outfield
  player was clearly goal side of the ball.
- **Limits:** the system measures; a person still picks the moments and writes the words. Lines treat every pass as along the
  ground, so a lofted pass over an opponent still shows as covered. Players out of view are not counted. One passage
  shows what happened, not what either team intended or usually does.
- **Wording:** past tense, no advice, no ratings, no names.

## 35. Which passes were on. GOOD on this clip, and it corrected entry 34
- **Prompted by feedback:** some available passes were not being recognised.
- **Old rule, BAD:** any opponent within 2.5 m of the line made a pass "covered". It ignored ball speed, whether the opponent
  could get there in time, passes into space and lofted passes.
- **New idea:** a race. Try each pass at several speeds, along the ground or lofted, to feet or ahead of the runner. It is on if
  the ball beats every opponent and the receiver gets there. Opponents react in 0.25 s and accelerate to 7.5 m/s.
- **Labels:** on, tight or covered, from 24 repeats with position error and 16 other sets of assumptions about defenders,
  averaged over neighbouring frames. City receivers in an offside position are left out.
- **Correction to entry 34:** at 0:10 every line was called covered. That was wrong. #6, the goalkeeper and a midfielder inside
  were on; #6 and the goalkeeper stayed on for the whole second before the ball was lost. The four further forward were covered.
- **Bugs found on the way:** (1) opponents reached top speed instantly, which hid long passes; (2) a pitch-edge limit ruled out a
  receiver standing on the touchline. The second was caught because a pass that was really completed came out as covered.
- **Check:** all three completed passes tested come out as on. That is a low bar: nothing here tests passes called covered.
- **Limits:** it does not know which way the player on the ball was facing, what they could see, or which foot was free. It
  ignores players out of view. "On" means reachable, not that it was the right choice.

## 36. Second video: a full non-league match, one camera. SETUP
**Used:** a 96-minute 720p file, 30 real frames a second, with sound. One camera on a stand near halfway that turns and zooms.
**How:** checked the container, the frame timing (no copied frames), then viewed the match as one thumbnail every ten seconds.
**Result:** goals can be found from the huddles. The first is at 5:32 and entries 37 to 43 cover only that goal.

## 37. Finding the camera and the pitch size. FAILED TWICE, then GOOD
**Used:** goal frame, centre circle, halfway line and near touchline in a few stills, solved together.
**What went wrong:** the first search started with the camera facing the wrong way. The second gave a pitch of 96 x 65 m
because one still came from the second half, when the camera appears to have been moved.
**Result:** with first-half stills only: camera about 5.8 m up and 5 m behind the touchline, pitch about 101 x 66 m.

## 38. Following a camera that turns and zooms. BAD, then GOOD
**Used:** background detail matched between frames (SIFT), because few pitch lines are in shot.
**What went wrong:** pinned at one end only, the halfway line drifted about 60 pixels by the other end.
**Fix:** solve all frames together, pinned to the goal and the halfway line.
**Result:** halfway line within 10 cm, including on two frames held out of the fit. The close-up goal frame is still a few
pixels out, about 3 percent.

## 39. Scale check from player heights. GOOD, the best check so far
**How:** measured the height of every upright player from the picture. Nothing about players was used in the camera fit.
**Result:** 224 measurements, middle value 1.76 m, most between 1.66 and 1.87 m, the same in each area of the pitch checked.

## 40. Shot speed. BAD from the ball alone, GOOD with its shadow
**Used:** the ball and, new here, its shadow on sunny grass, which marks the point on the ground beneath it.
**What went wrong:** ball alone gave 130 to 156 km/h. From a low camera, fast and far looks like slower and near.
**Result:** ball and shadow together give an average of 95 to 100 km/h, by fits with different drag, by a simple shadow path,
and by a method with no gravity or drag in it. Peak height about 1.1 m, struck about 25 m out.
Launch speed is not quoted: it moves between 107 and 123 km/h with the drag assumed.
The fitted shadow direction matches a player's shadow measured separately. Its angle does not (about 20 against 31 degrees),
but forcing 25, 31 or 35 degrees left the average speed at 96 to 97 km/h.

## 41. Tracking players and the ball. GOOD on this goal
**Result:** the scorer kept one ID from winning the ball to the finish. Team colours were right in the four frames checked by
eye. The ball was found in most frames. It was lost in the sky and between the scorer's legs.

## 42. Placing a player whose legs are hidden. BAD, then GOOD
**What went wrong:** a defender directly behind the scorer was placed about 7 m away, because the visible box stopped at the knees.
**Fix:** place hidden players from the head, assuming 1.76 m. On players in full view this agrees with the feet to 0.4 to 1.4 m.
**Result:** the defender came out under 1 m from the scorer, as the footage shows.

## 43. Film of the goal. GOOD after two corrections
**What went wrong:** the 3D view first showed a second goalkeeper (a mislabelled yellow player) and the defender from entry 42
too far away. An early reading said near post; the measured positions show far post.
**Limits:** the path after the bounce is drawn as a straight join. A goalkeeper touch cannot be ruled in or out.

## 44. Finding every goal without knowing the score. GOOD, after three attempts
**Idea:** three separate checks, all from the video. Look closely at every goalmouth scene, look for the kick-off that follows
a goal, and look by eye at whatever the kick-off check could not read.
**Result:** two goals, yellow at 5:32 and white at 92:43. All three checks agree.
**Kick-off finder:** a kick-off has both teams in their own halves with the centre spot in view.
Version 1 was BAD. Version 2 caught three of the four known kick-offs and missed 6:16, because the camera was zoomed in.
Version 3 added more reference views and caught all four. It also raised three false alarms (15:04, 59:40, 64:08), all open play.
It could read 57% of the frames checked. The 73 gaps longer than 12 seconds were checked by eye.
**Sound:** PARTIAL. Crowd noise did not separate goals from other moments. Whistles helped once the time was known.
**Limits:** the recording cuts for a few seconds just before half-time and stops at 96:04, so nothing in those moments can be ruled out.

## 45. The second goal was first read wrongly. BAD, then GOOD
**What went wrong:** the goal was first placed at a white header, partly because white players had their arms up. Those arms were
up before the header, so it was an appeal. The referee then put both arms out, which looks like play on, and the scramble continued.
**Now:** white #6 slid in about a second later, and the ball is seen in the net 0.4 seconds after that. The last touch is hidden
behind yellow #5, so #6 is likely, not certain. Two things support it: the direction of the slide, and team-mates chasing #6.
**Lesson:** raised arms are not proof of a goal. Look for the ball in the net, then the restart.

## 46. The camera for a second passage of play. GOOD
**What:** two views were solved together with one camera position, then every second frame was matched to them.
**Result:** match error about 0.4 pixels. Solving the views one at a time had disagreed on zoom by 6.6%.
**Limits:** the right edge of the penalty arc is still 0.5 to 1 m out.

## 47. Measuring a ball that leaves the picture. GOOD for height, LIMITED for the rest
**Idea:** #9's ball went out of the top of the picture and came back. One flight path was fitted to both visible parts.
**Result:** about 14 m high and 3.2 seconds in the air. The height did not change with any drag setting tried.
**Check it was not told about:** the path ends about 1.7 m up, near the players who challenged for it.
**What went wrong:** without wind the path missed by 9 pixels and started 3 to 8 m from #9. Allowing for wind brought the miss to under
6 pixels, but that run also held the start near #9. Wind and spin cannot be told apart here, so no launch speed is given in the film.

## 48. Which passes were on, second video. GOOD at the eight frames checked by eye
**Goal 1:** three on at the first touch, three on after the nudge, one on just before the shot (#9, onside).
**Goal 2:** two on when #9 hit it first time. The ball was dropping, so both would have been played first time.
**Fixed:** arrow tips jumped between frames, so they are now averaged. One pause was moved because a ball into space looked
like a pass to an opponent.
**Limits:** only players in shot are counted. No passes are shown at 5:21, where the player on the ball was not tracked well
enough, or in the goalmouth scramble.

## 49. Films of both goals with passes. GOOD after corrections
**What went wrong:** "far side" was unclear, so it became "far post". The 3D camera first stood so close that players hid the ball.
The clock on the video runs 0.6 seconds behind the file time late in the match, so the film uses the clock on the video.
**Limits:** in the 3D finish the ball is hidden for about 13 frames and is drawn as a straight line between two sightings.

## 50. Why were passes being missed? The tracking was not the cause
**Idea:** compare every team-mate detected in the picture with the ones the pass model used, at the two goals.
**Result:** 11 of 251 sightings looked missing. By eye, all 11 were part-boxes around players the model already had.
So the model was at fault, not the tracking. This was only checked at the two goals.

## 51. A test set of completed passes from the full match. FAILED
**Idea:** pick passages with many players and a visible ball, then test the model on passes that were completed.
**Result:** none of the six passages was usable: a dribble, a free kick, a stoppage, a goal kick and two passages of duels and loose balls.
"Ball visible and many players" does not find passing. A larger test still needs doing.

## 52. Pass model 3. GOOD on the cases checked, small sample
**What was wrong:** the old model only tried a ball to feet or straight along a run, so it missed balls into a gap. It also chose
a new best target in every what-if test, which flattered some passes. And it let the ball go close by an opponent who could stick a leg out.
**Now:** it also tries spots 2 and 4 m around each team-mate and short chips. It picks one target and tests that same one against position
error, aiming error and 32 sets of assumptions, half of them with opponents able to stop and turn. Targets out of the picture are not allowed.
**First try was BAD:** it turned 110 readings from covered to on. By eye, one of seven examples was right. Others landed out of the picture
or 6 to 8 m from the receiver. After the limits, 14 readings make that change.
**Result:** a pass inside from the goalkeeper in the first clip, missed before, is now on. The three completed passes are still on.
**Correction to entry 48:** at 5:27 in goal 1 one pass was on, not three. The other two are tight, just under the cut-off. At 5:31 the
pass to #9 is on the line between on and tight. Goal 2 is unchanged, two on.
**Limits:** the limits were set after looking at the first clip, and only three completed passes test the model. It does not know which way
the player on the ball was facing.

### 53. Watching the films back: is the intelligence there?
- **Idea:** watch films 08, 09 and 10 as a coach would, one frame a second.
- **Result: not yet.** The measuring was there, but the football reasoning mostly was not. Every open pass counted the same, the carry in goal 1 was never explained, the repeated second balls in goal 2 were never stated, and every caption was chosen by hand.

### 54. One yardstick for carrying and passing (goal 1)
- **Idea:** ask how close to goal the ball could be run before an opponent in front met it. Use that for the carry and for every pass, so they can be compared.
- **Used:** `think.py`, with the player positions and the running model from pass model 3.
- **How:** step along the line to goal every half metre and compare the ball's arrival with each goal-side opponent. The turning point is the third of a second or so in which open ground grew most, beyond the distance the carry itself covered.
- **Result: good.** The system picked the touch past white #4 at 5:28 without being told. Open ground went from about 1 m to about 8 m (6.5 to 10.5 m across 64 settings). 62 of the 64 settings put it at the same moment, as did 23 of 24 runs with #4's position moved at random by about 0.7 m.
- **Limits:** #4's feet are hidden after the touch, so #4 is placed from the head. The switch from feet to head falls inside the turning window. The frames do show #4 in front before it and beside after it.

### 55. Explaining the defending
- **Used:** `findings.py`, which writes a sentence only when its measurement passes a test, and ranks the sentences.
- **Result: good.** The white player in front dropped about 5 m over about 1.4 seconds, then held, and was about 4.6 m from the ball at the shot. Two white players were within about 4 m of yellow #9 at the shot. The player who dropped was checked by eye in nine frames as the same person throughout.
- **Not known:** why the player dropped. The system does not guess.

### 56. Did a pass beat carrying?
- **Result: partly good.** Just before the shot, no clearly open pass got the ball much closer to goal than carrying it.
- **Bad first version:** the end card said this was true from the touch onwards. It was not: a pass to the far side was briefly tight at 5:29, and another for a single reading at 5:30.9. The caption now makes only the claim that was tested.
- **Weak spot:** the yardstick jumps when no opponent in shot is in front of the receiver, so those large values are not trusted. Players out of shot are not counted.

### 57. Film 11, led by the finding
- **Used:** `film5.py`. It opens with the turning point, shows open ground before and after, then the drop, #9, the shot, and a 3D view of the touch only.
- **Fixed after watching it back:** open ground was labelled as measured when it is an estimate; "not in front of the ball" was wrong for one of the players near #9; the 3D view cut off the scorer; the player in front was said to drop all the way to the shot, but stopped and held.
- **Still by hand:** the system chooses and ranks the findings, but the caption wording and layout were written by hand. This has been tried on one goal only.

### 58. One engine for every passage
- **Idea:** stop writing a new analysis per goal. Put each passage in one common form (`export3.py`) and let one program read it (`brain.py`).
- **How:** one scale, the nearest to goal the ball could be run before an opponent met it. The goalkeeper now counts as an opponent, which removed the jumps noted in entry 56. A ball being fought over in the air counts half.
- **Result: good.** It picked City winning the ball in clip 1 (24 of 24 reruns), the touch past #4 in goal 1 (47 of 48), and #12's header back across goal in goal 2 (17 of 20 once the touch places were also moved; the high ball the other 3).

### 59. Say it only if it survives
- **Idea:** every sentence has a test, and is written only if the test holds in 9 of 10 reruns with players moved about 0.4 m, touches moved about 1.5 m, and different running speeds.
- **Used:** `explain.py`, `tally.py`, `say.py`. The captions are filled in from the numbers.
- **Result: good, and it removed claims.** "#9 had two white players close by", used in film 11, held in only 85% and was dropped. "Closed to under 2 m" in clip 1 also failed at 85%.
- **Limit:** the sentence patterns were written by hand. The system chooses which apply. Three passages were used to build it, so it has not been tested on one it has never seen.

### 60. Checking the picks by eye
- **Result: useful.** An untracked yellow player looked as if they were next to white #14 in goal 2. Placed on the pitch from the head, they were about 9 to 12 m away, so the pass to #14 still counts as on. The other key frames had no missing players in clip 1 or goal 1. Several are missing in the goal 2 scramble, mostly yellow.

### 61. Tracking and event data
- **Used:** `data_out.py` (tables), `data_check.py` (tests), `DATA_FORMAT.md` (what each column means). The tables themselves are private and not in this repository.
- **Result: good, after three faults the tables exposed.**
  - The ball was in the air when City won it, so its place was about 4 m wrong (25 m from goal, now 22 m). The player's place is now used.
  - Speeds in clip 1 were frame to frame and reached 14 m/s. They are now over 0.4 seconds, top 8.5 m/s. This changed 95 of 1,422 pass labels, none between on and covered. The three completed passes are still on.
  - White #4 in goal 1 was three tracks, one of which jumped 8 m on to someone else. It is now one track.
- **Knock-on:** with the corrected speeds, "going on got closer than passing" in clip 1 fell to 60% and was dropped. The caption in film 09 calling the pass into the box tight is also out of date: it now reads as on.
- **Limits:** three passages, not whole matches. Event type, order and player were read by eye. Only places and context are automatic.

### 62. Film 12, real footage only
- **Used:** `film6.py`. No 3D, as asked. At most four findings per passage.
- **Fixed after watching:** a ring count that did not match its caption, and a caption covering the goalkeeper.

## What to trust, in one table

| Part | Verdict |
|---|---|
| Camera position, distances on the ground | Good, except 0:44.7-0:45.5 |
| Player tracking and running speed in open play | Good |
| Ball speed near the ground in clear view | Good |
| Who had the ball | Good on this clip |
| Body pose and 3D view | Good from in front or behind, not from the side |
| Space control, goal coverage, which passes were on | Useful estimates |
| Corners, high balls, crowded boxes | Not reliable yet |
| Finding goals in a full match | Good on this match, with checking by eye |
| Sound | First clip is silent. In the match, whistles helped a little |

The first 35 entries were tuned on one 47-second broadcast clip. Entries 36 to 62 test the ideas on both goals from a second
video. The camera step, ball flight and tracker had to be rewritten for it, so this is not yet a system that runs by itself.

## Running it again
Set `CLIP_LAB_DIR` to a private folder with `frames/`, `models/`, `work/` and `out/`, and run the scripts from its `work/`
folder. Order: `dups` (check for copied frames), `refine0`, `runcam`, `holdout`, `detect`, `track`, `stitch`, `ball`,
`physics`, `speeds`, `tactics`, `posetrack`, `scene3d`, `film3d`, `film`, `film_tactical`, `passlive`, `film_passes`. The camera step needs a few pitch markings
picked by hand in one frame. `speeds`, `shot2`, `turnover`, `header`, `scene3d`, `film`, `film_tactical`, `passlive` and `film_passes` hold frame numbers for this clip, and
`isdup`/`tsec` in `geom` hold its 25 fps clock, so all of those must be changed for a new video.

The second video uses the scripts in `src/clip2`. Order: `detect2`, `calib2`, `match2`, `solve2`, `joint2`, `every2`, `track2`,
`check2`, `shot2b`, `shot2c`, `sun2`, `facts2`, `film2`. These hold frame numbers and hand-picked points for that goal.
Goal search: `scan`, `reg`, `reg2`, `ko`, `kf`. Second goal: `calib3`, `joint3`, `cam_g2b`, `cam_g2c`, `detect_g2`, `track_g2`, `ballg2`,
`high9`, `goalsheet`, `finish2`, `passes_g2`, `pview_g2`, `film_g2`. First goal with passes: `ballpx`, `passes2`, `pview`, `film3`.
Pass model 3: `pm3` (the model), `cmp3` (old against new), `cover`, `miss`, `look3`, `lane3` (checks), `vpull`, `film_passes3`, `film4`.
