# Addendum 47, road check at the central spot: Part 1 only

**2027-01-01 13:30 PST. Report only. Chosen after seeing results; R-1 to R-3 do not change. Case A only, no new solves.
Steve's heads were not read. Part 2 was not done (see the outcome).**

## Outcome

- By the rule, **not confirmed**: 0 % of the traced path lies within 10 m of a TIGER road or trail (at least half needed).
  The nearest TIGER line is a median 82 m from the path.
- On the hillshade the path does follow a built feature that TIGER does not place there: a straight, smooth strip about
  25 m wide on the valley floor, and the path runs along its upslope edge for about 250 m. TIGER's line for the valley
  road lies on the other side of the valley floor. TIGER holds 29 features on the domain, all class S1400 (local road),
  and no trail class.
- Both stop conditions of the directive are met (not confirmed; a road visible but missing from TIGER), so the map is
  sent and Part 2 is not done.

## What was measured

![Is the spot where the low thresholds fail a road?](figures/a47/figR1_is_the_spot_where_the_low_thresholds_fail_a_road.png)

**What it shows.** The 1 m lidar hillshade around the spot, with the channels of the 440 m2 network, the channels added at
360 m2, the path traced from the added channel at the spot, and the TIGER roads with their 10 m buffer.

| Quantity | Value |
| --- | ---: |
| Cells that are channel at 360 m2 but not at 440 m2 (whole domain) | 4,949, in 151 groups |
| Groups with a cell within 75 m of the spot | 1 (272 cells) |
| Path from its uppermost cell to the 440 m2 network | 272 cells, 339 m, all of it the added channel |
| Drainage area along the path | 1,548 to 19,523 m2 (47,532 m2 at the junction) |
| Rise along the path, model (360 m2 surface) | 89.7 m (mean slope 0.26) |
| Rise along the path, lidar | 29.7 m (mean slope 0.09) |
| Model minus lidar at the top of the path | +99.8 m |
| Model minus lidar at the junction | +39.9 m |
| Path cells within 10 m of a TIGER road or trail | 0 of 272 (0 %) |
| Model minus lidar at the spot itself, 360 m2 | +61.9 m |

- The added channel starts about 70 m west of the spot, runs west, turns, and then runs straight to the southeast
  beside the 440 m2 channel of the valley floor, which it joins.
- The model makes this channel three times as steep as the lidar's flow path there, so its upper end stands 60 m higher
  above the junction than the ground does. The junction is already 40 m too high. Together that gives the +100 m.

## What I make of it

- My reading of the hillshade is that the long straight part of the path is a ditch or edge along a graded road or
  trail bed, so the added channel is probably an artifact of built ground. That is a judgment from one picture. I have
  not checked it against any other map.
- The test as fixed cannot confirm it, because TIGER does not carry a line there.
- Either way, the model's error at the spot has a plain cause: a low-gradient flow path on the valley floor is given
  the steepness of a small channel.

## Where it is weak

- The 75 m radius for "there" was my choice, made before the run.
- One location. The other 150 groups of channels added at 360 m2 were not examined.
- The rule uses TIGER only, and TIGER is known to be incomplete here (no trail class on the domain).

## Files

- Script `reports/v2/scripts/a47_road_part1.py` (job 57652414); numbers in `<run>/road/part1.json`.

---

# Correction, 13:40 PST: the check at the western patch

Steve: the spot meant was the western patch, where the largest error sits at 440, 550 and 1,081 m2 (x 539474, y 4191010,
model about 70 m too low). Part 1 was run again there, same steps and rule (`a47_road_part1.py west`, job 57652642,
numbers in `<run>/road/part1_west.json`). The section above is about the central spot and stands as a separate finding.

## Outcome

- By the rule, **confirmed, but on very little**: 17 of 30 path cells (56.7 %) lie within 10 m of a TIGER road. The
  30 cells are two short threads, 22 m and 15 m long. One lies wholly on the road buffer, the other is 80 m from any road.
- The hillshade shows roads that TIGER does not carry or places wrongly. A switchback road winds through the patch; the
  TIGER line cuts straight across it and is up to about 30 m off. Two curved tracks in the patch (one west of the spot,
  one in the south) have no TIGER line at all.
- So the stop condition "a road is visible on the hillshade but missing from TIGER" applies. The map is sent and
  **Part 2 was not done.** A mask built from these TIGER lines would miss the roads that are actually on the ground.

![Is the western patch of largest error a road?](figures/a47/figR2_is_the_western_patch_of_largest_error_a_road.png)

**What it shows.** The 1 m lidar hillshade around the western patch, with the channels of the 440 m2 network, the
channels added at 360 m2 and their traced paths, the TIGER roads with their 10 m buffer, and the outline of the patch of
largest error at 440 m2. White ground is outside the domain.

| Quantity | Thread 1 | Thread 2 |
| --- | ---: | ---: |
| Cells added at 360 m2 | 17 | 13 |
| Path to the 440 m2 network | 22 m | 15 m |
| Drainage area along the path (m2) | 1,599 to 3,884 | 822 to 1,614 |
| Rise along the path, model / lidar (m) | 7.2 / 4.1 | 6.8 / 5.0 |
| Model minus lidar at the top (m) | -61.2 | -63.2 |
| Model minus lidar at the junction (m) | -64.4 | -65.1 |
| Path cells within 10 m of a TIGER road | 17 of 17 | 0 of 13 |

The patch itself (descriptive, not part of the rule): 77,582 cells (7.8 ha), 11.7 % of them within 10 m of a TIGER road.
It holds 531 channel cells of the 440 m2 network, 18.5 % of them within 10 m of a TIGER road.

## What I make of it

- There is a road in the patch, and more of it than TIGER shows. Steve's eye was right about that.
- The error here is not made by the channels added at low thresholds. Those threads are tens of meters long and
  change the rise by 2 to 3 m. The model is already 64 to 65 m too low at the points where they join the 440 m2 network,
  and the patch is there at every threshold.
- So the channels of the patch are themselves set about 65 m too low, and the hillslopes follow them down. Whether
  the road is the reason (for instance by changing where the lidar's flow paths and drainage areas run) or the ground
  there is simply steeper than one steepness value allows, this check cannot say.

## Where it is weak

- The rule was met on 30 cells, and it turns on one 17-cell thread.
- The test as written looks at channels added between 440 and 360 m2. That fits the central spot. It does not fit this
  patch, whose error does not depend on the threshold.
- TIGER is both incomplete and displaced here, so any road mask from it is unreliable.
