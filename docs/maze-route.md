# Route through the maze

Added 2026-12-23. Code: `src/hm2p/maze/route.py`, `junctions.py`,
`route_measures.py`; page summary `src/hm2p/qc/behaviour.py`; page
`docs/qc/qc-behaviour.html`.

## Purpose

Describe each recording as a sequence of maze squares, so that the behaviour can
be stated in terms that can be set against the imaging: which squares the mouse
visits, what it does at each junction, and how that changes over a recording
and with the room lights.

The maze graph of `hm2p.maze.topology` has 23 squares: 7 T-junctions, 9 dead
ends (one square each) and 7 corridor squares; it is a tree. Dividing a maze
into nodes and a session into a node sequence follows Rosenberg et al. 2021.

## Input

`kinematics.h5` of stage 3, at camera rate (30 frames per second):
`frame_times`, head and body position in mm, the body position in maze units
(`x_maze`, `y_maze`), and, when present, `bad_behav`, `light_on`, `move_state`
and `hd_deg`.

Stage 3 stores the body centre in maze units, clipped to the maze outline, and
does not store the head in maze units. `fit_maze_affine` fits the map from mm
to maze units on the body centre and applies it to the head. In the 26
recordings the map reproduces the stored body position to within 0.001 squares
in 99.0 % of frames or more; the rest are frames the clip moved. One square is
65.7 to 75.4 mm between recordings.

Maze units have x to the right and y down the image in every recording,
whatever the `orientation` of the session.

## The rule

The tracked point is the head. The body centre often stays out of the end
square of a dead end that the head enters (it entered a median 77 % of the
dead-end visits of the head, 90 % of the others).

| Setting (`RouteParams`) | Value | Meaning |
| --- | --- | --- |
| `margin` | 0.15 squares | the head is well inside a square when it is in it and at least this far from every doorway of it |
| `min_frames` | 3 | frames in a row well inside a square before the route moves to it |
| `gap_s` | 1.0 s | a stretch without position longer than this ends the route segment |
| `max_outside` | 0.6 squares | a head up to this far outside the squares (over a wall) is given the nearest square |
| `max_head_body` | 1.0 square | head and body centre further apart count as no position |
| `peek_depth` | 0.5 squares | a there-and-back visit with the head less far past the doorway is a peek |

- A frame has a position when the head is in or near a square, the body centre
  is tracked and near the head, and the frame is not marked `bad_behav`.
- A move is timed at the frame the head crossed the doorway, not at the frame
  it had been well inside for three frames.
- A move to a square two steps away has the square between filled in (`filled`).
- A move of more than two steps, or a long stretch without position, starts a
  new segment (`break_before` = "jump" or "gap").

The head-to-body limit is there because keypoints are sometimes placed on the
fibre. The distance between head and body centre has median 0.52 squares, 99th
percentile 0.78 and 99.9th percentile 1.0.

### Why a margin and a minimum stay

Counted over the 26 recordings on 2026-12-23, before the head-to-body limit was
added:

| Margin (squares) | Frames in a row | Moves | Steps into a square and back within 0.5 s |
| --- | --- | --- | --- |
| 0 | 1 | 27,020 | 6,975 |
| 0.10 | 3 | 17,693 | 480 |
| 0.15 | 3 | 16,618 | 223 |

There is no plateau: every further 0.05 of margin removes 4 to 6 % of moves.
0.15 was chosen as the value at which the there-and-back steps that remain look
like real looks into the next square on video. With all settings as above the
route has 16,901 visits, 193 of them steps into a square and back within 0.5 s,
902 filled in, 232 breaks after a stretch without position and 72 after a jump.
It covers a median 99 % of the frames not marked `bad_behav` (lowest 88 %).

## Peeks

A peek is a visit that left to the square it came from and in which the head
went less than `peek_depth` past the doorway (frames with a position only).
`remove_peeks` takes peeks out of the route: the stay in the square the peek
was made from carries on through it. Among there-and-back visits the depth is
graded, with no gap between two kinds; the body centre enters the square in
half of them at a depth of about 0.45 to 0.6 squares, which is where the limit
of 0.5 comes from.

A head moving to and fro across one doorway gives one stay with peeks into the
other square. It does not give peeks into the square of the stay itself.

## Junction passes

`junction_passes` gives one row per stay in a T-junction that has the square
before and the square after in the same segment: arm in, arm out, turn, time
in the junction, time still (movement state of stage 3) and whether that is
0.5 s or more (`paused`), change of head direction, peeks and which arm they
went into, lights at entry and exit, and how long ago each arm was last left.

The two arms opposite each other are the bar, the third is the stem.

| Kind | Junctions | Definition |
| --- | --- | --- |
| corner | (1,0) (5,0) (1,4) (5,4) | both bar arms are dead ends |
| side | (1,2) (5,2) | the others |
| centre | (3,2) | nothing but a dead end lies beyond the stem (the pillar) |

Left and right are from the mouse's point of view, taking the video as an
unmirrored view from above. With x to the right and y down, a positive cross
product of the way in and the way out is a right turn.

The name of a turn describes the path through the squares. It is also the way
the head turns when the mouse comes along a corridor or up the stem, but not
when it comes out of a dead end: the mouse has usually not turned to face the
way out before it leaves the dead end, and the head then turns the other way
(see check 5 below). The turn bias on the page uses passes from the stem only.

Two older functions named left and right for a frame with y up, so their
"left" was "right" for these data. Both were changed on 2026-12-23 and now
agree with `turn_direction`:

- `hm2p.maze.analysis.classify_turn`, used by `turn_bias`,
  `per_junction_turn_bias`, `hm2p.maze.choice_models`, `hm2p.maze.neural`, the
  Streamlit maze page and `scripts/run_behaviour_analysis.py`;
- `hm2p.analysis.conjunctive_frame.turn_code`, used for the `ego_side` and
  `ego_turn` labels of `scripts/run_conjunctive_frame.py`.

Results made with them before that date have left and right exchanged. That
includes the left fractions in `docs/manuscripts/behaviour-results.json` and
`behaviour-results-summary.md` (which are right fractions; the two overall
values are 0.499 and 0.493, so the conclusion of no bias stands) and any
per-junction left fraction. Measures that do not depend on the name are
unchanged: turn alternation, forward and back shares, and the scores of the
reference-frame analysis, which are free of sign.

The route without peeks can be given to
`hm2p.maze.choice_models.extract_choice_events` as its visit sequence in place
of the output of `hm2p.maze.discretize.cell_sequence`.

## Measures

`measures_table` gives one row for the whole recording, one for each third of
its frames, and one each for the frames with the lights on and off. The
measures are listed in the docstring of `hm2p.maze.route_measures`. Entropies
use the Miller-Madow correction (Miller 1955; Paninski 2003). Choice entropy is
not given for fewer than 30 passes.

Paired comparisons of two parts of the recording
(`hm2p.qc.behaviour.across_recordings`) take the animal under one fibre as the
unit, average its recordings, leave out recordings marked `exclude`, and use
the Wilcoxon signed-rank test (Wilcoxon 1945). The p-values are not corrected
for the number of measures. Choice entropy is not compared between thirds: the
last third has about half the passes of the first, and the estimate falls with
the number of passes even after the correction.

## Checks made on 2026-12-23

These were made with scripts kept outside the repository
(`results/maze-route-2026-12-22/`, not tracked), on the stage 3 files of
2026-12-19.

1. **Graph against the track.** The head and body position of each of the 26
   recordings was drawn on the maze outline and looked at. The 23 squares, the
   two walls in row 4 and the pillar fit every recording, including those with
   `orientation` 90 and 180. The head is over a wall or outside the outline in
   0.8 to 8.4 % of frames.
2. **Squares against video.** Eight frames per recording (208) were labelled by
   eye from the video before the route was read: two at random times, three
   taken 0.2 s after a move, two in a brief there-and-back visit, one at a
   filled-in square or after a jump. The square of the route was the first
   choice in 192, the second choice (head on that border) in 12 and neither in
   4. All 78 frames taken 0.2 s after a move agree. The 4 misses: one where
   three squares meet, one without head position, two with keypoints on the
   fibre.
3. **Left and right against video.** Ten passes over sessions of all three
   orientations were named by eye from strips of video frames before the table
   was read: 10 of 10 agree.
4. **Package against those outputs.** With the depth of a visit taken over all
   frames and rounded to two decimals, as in the scripts, the package gives
   the same visits (16,901), routes and junction passes (6,723) for all 26
   recordings, and the same measures.
5. **Left and right against head direction.** For every pass that turned left
   or right, the head direction in the 0.5 s after the pass minus that in the
   0.5 s before it. In passes that did not come out of a dead end the head
   direction rises in 87 % of 1,431 left turns (median +64 degrees) and falls
   in 92 % of 1,643 right turns (median -64 degrees); left turns rise more
   often than right turns in 26 of 26 recordings. In passes out of a dead end
   it is the reverse (rises in 17 % of 647 left turns and in 82 % of 584 right
   turns). So `hd_deg` of stage 3 rises in a turn to the left, which is
   counter-clockwise seen from above.

The package differs from the scripts of those checks in three ways:

- The depth of a visit is taken over frames with a position only. 14 more
  visits are peeks; junction passes go from 6,723 to 6,709.
- The scripts listed 233 peeks into the square of the stay itself (a head
  moving to and fro across a doorway). These are no longer listed; there are
  1,378 peeks.
- A peek is counted in the part of the recording it was made in, not in the
  part its stay began in.

## First description (2026-12-23)

For the 23 recordings not marked `exclude` (16 animals under one fibre). The
page `docs/qc/qc-behaviour.html` has the numbers per recording and the full
tables.

- 21 moves between squares per minute (7 to 39), 10 junction passes and 2
  peeks per minute; 47 % of the time in junction squares, 27 % in corridor
  squares, 23 % in dead ends.
- All nine dead ends entered in 20 of 23 recordings, after a median 4.2 minutes
  in the route.
- Left turns from the stem 47 % (27 to 64 % across recordings); arm left longer
  ago taken in 47 %; back the way it came 7 %; choice entropy 1.11 bits (1.58
  for a random walk).
- First third against last third: moves 27 to 15 per minute (lower in 15 of
  16), passes with a pause 8 to 18 % (higher in 14 of 16), time in the junction
  0.9 to 1.6 s, going back 5.9 to 8.5 %.
- Lights on against off: moves 22.4 against 21.6 per minute (p 0.27); peeks
  2.5 against 1.6 per minute (lower in 15 of 16, p 0.001); going back 8.0
  against 6.0 % (p 0.011); straight on from a bar arm 44 against 48 %
  (p 0.005); time in the right three columns 36 against 47 % (higher in 13 of
  16, p 0.013; not explained, and not a loss of tracking: the head position is
  as complete with the lights off).

These are a first look. About twenty measures are compared in two ways without
correction, and the thirds of a recording differ in tiredness and in the pull of
the fibre as well as in time spent in the maze.

## Use

```python
import h5py
from hm2p.maze.route_measures import analyse_session

keys = ("frame_times", "x_head_mm", "y_head_mm", "x_body_mm", "y_body_mm",
        "x_maze", "y_maze", "bad_behav", "light_on", "move_state", "hd_deg")
with h5py.File("kinematics.h5") as f:
    kin = {k: f[k][:] for k in keys}
s = analyse_session(kin)
s.route      # stays in squares, peeks removed
s.peeks      # one row per peek
s.passes     # one row per junction pass
s.measures   # measures per part of the recording
```

The page is collected and built like the data-quality pages
(`docs/qc-reports.md`):

```bash
python scripts/make_qc_reports.py --reports behaviour
python scripts/build_qc_reports_html.py --reports behaviour
```

## Open

- **Exposure to the maze.** The page orders the recordings of an animal by
  date. `maze_session_num` of `experiments.csv` is filled in for 9 recordings
  and differs from that order in 5. Not resolved.
- **Head in maze units.** Stage 3 could store it, which would remove the fit.
- **Sign of angular head velocity.** Check 5 shows that positive `ahv_deg_s`
  is a turn to the left. `hm2p.analysis.ahv` described positive as clockwise
  and `hm2p.analysis.event_aligned.turn_events` labelled positive onsets
  `turn_right`; both were corrected on 2026-12-23 (`docs/hd-computation.md`,
  "Zero and sign"). The labels are made by
  `scripts/run_celltype_hypotheses.py` only; no pipeline stage stores them.
- **Not stored.** The tables are computed when the page is collected. No stage
  writes them to a file.
- **Video mirror.** Left and right assume the overhead video is not a mirror
  image.

## References

Miller 1955. "Note on the bias of information estimates." In: Information
Theory in Psychology: Problems and Methods II-B, ed. H. Quastler, Free Press,
pp. 95-100 (book chapter, no DOI).

Paninski 2003. "Estimation of entropy and mutual information." Neural
Computation 15(6):1191-1253. doi:10.1162/089976603321780272

Rosenberg et al. 2021. "Mice in a labyrinth show rapid learning, sudden
insight, and efficient exploration." eLife 10:e66175. doi:10.7554/eLife.66175.
Code: https://github.com/markusmeister/Rosenberg-2021-Repository

Wilcoxon 1945. "Individual comparisons by ranking methods." Biometrics
Bulletin 1(6):80-83. doi:10.2307/3001968
