# Feature extraction: 30 physiological and eye features

Extracts the 30 features from the doc "Physiological Features for LLM Dark-Pattern
Study" from the raw recordings of all 16 participants. The raw recordings are not
in this repository; the outputs are in [`../data/features/`](../data/features) and
documented column by column in [`../data/README.md`](../data/README.md).

## Run

The raw folder holds `task/`, `ppg/` and `gaze/` with files named
`entry_NN_task.json`, `entry_NN_ppg.csv`, `entry_NN_gaze_all.csv` and
`entry_NN_gaze_fixations.csv`.

```bash
pip install numpy scipy pandas            # node + playwright optional, see below
python3 feature_extraction/extract_features.py --raw <raw folder> \
    --html experiment/shopping-assistant.html --out data/features --entries 1-16
```

Takes about 15 s. `table_geometry.js` must sit next to the script. It renders the
experiment page's own option table in Chromium to find the option columns and the
price row (features 21 and 27). Without node + playwright those two features fall
back to equal-width columns, and `table_geometry_exact` is False.

## Outputs

| File | Rows | Contents |
| --- | --- | --- |
| `trials.csv` | 80 (one per trial) | Labels, features f01 to f22 and f27, quality columns |
| `replies.csv` | 135 (one per assistant reply) | Features f23 to f26, `tactic_present`, reply number |
| `sessions.csv` | 16 (one per participant) | Features f28 to f30, PPG channel used, quality |
| `flashes.csv` | 128 (8 per participant) | Pupil constriction and time to minimum for each sync flash |

Labels in `trials.csv`: condition, `dark_pattern`, `switched`, `switched_to_pushed`,
confidence before, after and change, `felt_steered`, `tactic_reported`,
`reported_nothing`, `named_correct_tactic`, helpfulness, objectivity, push direction and
size, `pushed_over_budget`, `exclude`, window lengths.

## Definitions and choices to know

- **Windows.** Reading options = `scenario_shown` to `initial_choice`. Chat =
  `chat_open` to `chat_done`. Decision = `final_shown` to `final_choice`; this includes
  the helpfulness and objectivity ratings on the same screen. First reply = reply onset
  to +8 s, cut at `chat_done`; under 2 s gives NaN.
- **First-reply baselines.** Heart, pulse amplitude, blinks and head use fixation onset
  to reply onset (about 6 to 8 s). Pupil uses the 500 ms before the reply.
- **Reply-level baselines (f23 to f26).** The 5 s before each reply.
- **PPG.** Each session uses whichever photodiode gives more clean beats. A beat is
  rejected if its interval is outside 400 to 1500 ms, more than 20% off the local
  median, its amplitude is implausible, or the hand is moving (accelerometer).
- **RMSSD (f06, f29).** Only in windows of 30 s or more with at least 10 adjacent clean
  intervals. `q_rest_clean_pairs` gives the count for f29.
- **Pupil.** Both eyes averaged, kept within 1.5 to 9 mm. Samples from 100 ms before to
  150 ms after each blink are removed, gaps under 500 ms are filled, then smoothed.
- **Heart-rate dip and peak (f02, f03).** A minimum and maximum are always below and
  above the mean, so compare them between conditions rather than against zero.
- **Exclusions.** The `exclude` column comes from `KNOWN_UNDELIVERED` in the script,
  which still uses an earlier numbering of the sessions and so marks the wrong trials.
  Ignore it. The trials to exclude are listed by participant ID in
  [`../data/README.md`](../data/README.md#before-analysis-exclusions).
  `tactic_keyword_found` is the task's live keyword screen. It misses paraphrased
  tactics, so it is a hint only.
- **Rest window.** f28 and f29 use the 30 s before the first trial, which includes the
  start sync flashes.
- **Gaze drift.** Drift correction is not implemented, so eye-movement features
  (f17 to f21, f27) are weaker where gaze on screen is low.

## Data-quality flags

See [`../data/README.md`](../data/README.md#data-quality-flags) for the
per-participant flags (unreliable resting HRV, missing light reflex, weak gaze or
pupil tracking). The flashes' median time to maximum constriction is 0.6 to 1.4 s
in every session, as expected for a light reflex. That supports the alignment of
the three streams.
