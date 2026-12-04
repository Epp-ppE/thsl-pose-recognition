# ThSL pose recognition

CMKL course assignment: recognize 6 Thai Sign Language (ThSL) words from video using
pose estimation (MediaPipe keypoints → normalization → DTW template matching, with a
small classifier for comparison).

| label       | Thai     | English      |
|-------------|----------|--------------|
| `im_fine`   | สบายดี    | I'm fine     |
| `hello`     | สวัสดี    | hello        |
| `yes`       | ใช่       | yes          |
| `no`        | ไม่ใช่     | no           |
| `unwell`    | ไม่สบาย   | unwell       |
| `thank_you` | ขอบคุณ    | thank you    |

## Data

- **Dictionary reference clips** from the Thai Sign Language dictionary at
  <https://www.th-sl.com/> (600×600, 50 fps). Files: `fine.mp4`, `hello_1.mp4`,
  `hello_2.mp4`, `no.mp4`, `thank.mp4`, `unwell.mp4`, `yes.mp4` (`hello` has two variants).
  All credit for these videos goes to th-sl.com. **They are not redistributed in this repo**;
  download them yourself into `data/dictionary/`.
- **Self-recorded clips**: two people × 6 words, one phone video (portrait) per word per person,
  each with ~10 repetitions separated by pauses with hands down. Put them at
  `data/recorded/<name>/<word>.mp4`, one folder per person (e.g. `data/recorded/earth/yes.mp4`).
  Accepted word names: `fine`/`im_fine`, `hello`, `yes`, `no`, `unwell`, `thank`/`thank_you`
  (`.mp4`/`.mov`, any case).

No video files are committed (`.gitignore` blocks them). Extracted keypoints are.

## Layout

```
data/dictionary/            th-sl.com clips (gitignored)
data/recorded/<name>/       own recordings, one folder per person (gitignored)
keypoints/raw/              one .npz per video (mirrors data/ layout), MediaPipe "full" model
keypoints/raw_lite/, raw_heavy/   same with the lite / heavy model (pose-version comparison)
keypoints/segments/         one .npz per repetition + index.csv
previews/                   QA overlay videos (gitignored)
clips/<name>/               one short video per repetition, for viewing (gitignored)
src/config.py               labels, filename maps, keypoint indices, all thresholds
src/extract.py              MediaPipe Holistic keypoint extraction
src/segment.py              split recordings into repetitions
src/preview.py              skeleton + active/idle + segment overlay video
src/clips.py                cut the videos into one clip per repetition
src/features.py             normalization + feature sequences
src/dtw.py                  DTW distance + 1-nearest-neighbour
src/evaluate.py             test setups, accuracy, confusion matrices -> results/dtw/
src/compare_pose.py         compare MediaPipe lite / full / heavy -> results/pose_versions/
src/demo.py                 result video: recognizing an unseen person's signs -> previews/demo_<name>.mp4
src/utils.py                video I/O (rotation handling), path parsing
notebooks/  results/  tests/
```

### Keypoint format

`kp` is `(T, 75, 3)` float32: 33 pose + 21 left-hand + 21 right-hand landmarks, `(x, y, z)` in
normalized image coordinates (`x/width`, `y/height`). Missing landmarks are **NaN** (not 0).
Left/right mean the person's own left and right hand. Also stored: `left_present`, `right_present`,
`pose_present` `(T,)`, `pose_vis` `(T, 33)`, `fps`, `width`, `height`, `source`, `rotation`.
Segment files add `start_frame`, `end_frame` (end exclusive).

## Setup

Python 3.10–3.12 (tested on 3.11). `mediapipe` is pinned to 0.10.21, which still has the
legacy Solutions API (`mp.solutions.holistic`).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

## Pipeline

```bash
# 1. keypoints for every video under data/ (skips done files; --force to redo)
python -m src.extract --input data/ --output keypoints/raw/

# 2. split into repetitions -> keypoints/segments/*.npz + index.csv
python -m src.segment --input keypoints/raw/ --output keypoints/segments/

# 3. QA: overlay video in previews/ (check segment count and boundaries)
python -m src.preview --video data/recorded/earth/yes.mp4

# 4. (optional) one short video per repetition in clips/<name>/, for viewing
python -m src.clips

# 5. DTW recognition + evaluation -> results/dtw/
python -m src.evaluate

# 6. result video: P2's signs recognized from Earth's examples only -> previews/demo_p2.mp4
python -m src.demo              # or: --person earth
```

Step 2 splits the keypoint data, not the video files; each segment records the frame range it
came from in the original video. Step 4 uses those frame ranges to cut viewable clips.

Segmentation rule: a frame is active when a wrist is above the same-side elbow (the hand
model's wrist when the hand is detected, otherwise the pose model's wrist, so brief hand
dropouts mid-sign don't split a repetition). The mask is median-filtered, runs closer than
0.3 s are merged, runs shorter than 0.4 s dropped, and each segment padded by 0.15 s.
Recordings drop a repetition that is still in progress on the first or last frame (cut off
by starting/stopping the camera). Dictionary clips keep only the longest segment. All
thresholds live in `src/config.py`.

If a phone video comes out sideways, re-run extraction for it with `--force --rotate 90`
(or `270`).

## Method

**Normalization** (`src/features.py`), per repetition:
1. Convert to pixel proportions (x × width, y × height) so portrait frames aren't squashed.
2. Fill missing hands: position from the pose wrist (tracked in every frame), shape
   (fingers relative to the hand's wrist) interpolated across frames where the hand was lost.
3. Center on the shoulder midpoint and divide by shoulder width: removes position in frame,
   distance to camera and body size.
4. Keep nose, shoulders, elbows, wrists and both hands (x, y) → 98 values per frame.
5. Optional **handshape block**: each hand's points relative to its wrist, divided by hand size,
   times a weight (+84 values). Without it, finger positions are tiny next to arm movement and
   DTW mostly ignores handshape.
6. Resample to 30 fps (dictionary clips are 50 fps).

**Recognition** (`src/dtw.py`): multi-dimensional Dynamic Time Warping between two sequences
(Sakoe-Chiba band 50% of the longer one), divided by the summed lengths; a repetition gets the
label of its nearest template (1-NN).

**Evaluation** (`src/evaluate.py`):
- *cross_person*: templates from one person, test on the other, both directions (main result).
- *dict_only*: the 7 dictionary clips as the only templates.
- *person+dict*: other person + dictionary clips as templates.
- *same_person*: leave-one-out within a person (optimistic upper bound).

The handshape weight is picked from a grid by leave-one-out accuracy on the people **not** in
the test set, so the test person never influences it. `weight_sweep.csv` lists every weight for
reference only; picking its best row would be tuning on the test set.

## Results

DTW 1-NN accuracy (148 repetitions; chance = 16.7%):

| test setup | body | body + handshape |
|---|---|---|
| cross_person (main) | 89.4% | **94.3%** |
| dict_only | 75.9% | 87.9% |
| person+dict | 90.1% | 96.5% |
| same_person (upper bound) | 93.6% | 97.9% |

- Handshape features fix the main error: "no" read as "yes" (both use similar arm motion).
- With dictionary templates only, every "hello" version-2 repetition matched the dictionary's
  "unwell": the dictionary signer raises the hand much higher (0.84 vs ~0.5 shoulder widths),
  so one clip from a different signer doesn't capture how others sign.
- Remaining cross-person errors are mostly "hello" → "thank_you".

Details: `results/dtw/summary.csv`, `predictions.csv`, `confusion_*.png`.

### MediaPipe model size (lite / full / heavy)

Same 148 repetitions (frame ranges fixed), only the keypoints differ
(`python -m src.compare_pose`, results in `results/pose_versions/`):

| | lite | full (used) | heavy |
|---|---|---|---|
| cross-person accuracy (body + handshape) | 94.3% | 94.3% | 97.9% |
| hand detected during signing (left / right) | 87% / 79% | 87% / 81% | 87% / 81% |
| recordings split into the right number of reps | 14/14 | 14/14 | 12/14 |
| speed on this laptop | 24 fps | 19 fps | 7.5 fps |

- The model size only changes MediaPipe's **body** model; the hand model is the same, so hand
  detection doesn't improve and heavy doesn't fix hand dropouts.
- Heavy's higher cross-person score is 5 repetitions out of 141, all in one direction
  (P2 → Earth), and mostly because the fair rule picked a different handshape weight there
  (1.0 instead of 3.0; at weight 1.0 full also gets 95.7%). With this little data that is
  within noise.
- Heavy split two of P2's "hello" videos into 11 instead of 10, and is 2.5× slower.
- Conclusion: the full model is a reasonable choice; heavy gives no clear benefit here.

TODO: classifier comparison.
