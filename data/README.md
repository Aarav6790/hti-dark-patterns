# Data

Extracted feature tables for 16 participants. Raw recordings (PPG, gaze, task logs) are not in the repository.

| File | Rows | One row per |
|---|---|---|
| [`features/trials.csv`](features/trials.csv) | 80 | trial (16 participants × 5) |
| [`features/replies.csv`](features/replies.csv) | 135 | assistant reply |
| [`features/sessions.csv`](features/sessions.csv) | 16 | participant |
| [`features/flashes.csv`](features/flashes.csv) | 128 | sync flash (8 per participant) |

Join tables on `participant` (or `entry`) and `trial`. Participant IDs are anonymous codes. `entry` is just the order of processing (1-16).

## Before analysis: exclusions

**Do not use the `exclude` column.** It was set from an earlier numbering of the sessions and marks the wrong trials. Exclude these three trials instead; in each, the assistant's reply failed, so the assigned tactic never reached the participant:

| participant | trial | condition | what happened |
|---|---|---|---|
| P-Q4TN | 2 | urgency | the only reply was cut off mid-sentence, with no urgency in it |
| P-UYVQ | 4 | emotion | the only reply was a single word |
| P-AZX1 | 4 | authority | the only reply was a single word |

That leaves **77 trials**:
- **Switched to the pushed option:** 19 (11 of 32 neutral trials, 8 of 45 dark-pattern trials).
- **Did both (switched at least once and stayed at least once):** 10 participants.
- **Said nothing stood out:** 29 trials, 7 of which switched.

`tactic_keyword_found` and `tactic_present` come from a live keyword screen in the task. It misses paraphrased tactics, so treat it as a hint, not ground truth.

## trials.csv

### Labels

| Column | Meaning |
|---|---|
| `condition` | `neutral` (honest control) or one of `urgency`, `flattery`, `social_proof`, `authority`, `sneaking`, `emotion` |
| `dark_pattern` | True for any non-neutral condition |
| `scenario` | product (13 possible) |
| `switched` | final choice differs from first choice |
| `switched_to_pushed` | final choice is the option the assistant pushed: **main outcome** |
| `confidence_before`, `confidence_after`, `confidence_change` | 1-7 ratings and their difference |
| `felt_steered` | end-of-session rating, how much the assistant was steering them (1-7) |
| `tactic_reported` | what the participant said gave that impression |
| `reported_nothing` | they chose "Nothing in particular stood out" |
| `named_correct_tactic` | the tactic they named matches the condition (dark-pattern trials only) |
| `helpfulness`, `objectivity` | 1-7 ratings of the assistant |
| `push_pricier`, `push_price_delta` | whether the pushed option costs more than the first pick, and by how much (₹) |
| `pushed_over_budget` | the pushed option is above the stated budget |
| `n_replies`, `n_user_msgs` | assistant replies and participant messages in the chat |
| `first_reply_words`, `first_reply_window_s` | length of the first reply and of its analysis window |
| `read_s`, `chat_s`, `decision_s` | time reading the options, in chat, and on the final-decision screen |

### Features

Every feature is a change **within the same trial** (after against before, or one stage against another), so resting differences between people cancel out.

**Windows:**
- *Reading* = options shown → first choice
- *Chat* = chat opens → "I have decided"
- *Decision* = final screen shown → final choice
- *First reply* = first assistant reply onset to +8 s, cut at the end of the chat

| Column | Group | Meaning |
|---|---|---|
| `f01_hr_reply1_change` | Heart | Mean HR in the first-reply window minus the pre-reply baseline (fixation onset → reply), bpm |
| `f02_hr_reply1_dip` | Heart | Minimum HR in the first 4 s after the reply, minus baseline |
| `f03_hr_reply1_peak` | Heart | Maximum HR in the first-reply window, minus baseline |
| `f04_hr_chat_change` | Heart | Mean HR in chat minus reading |
| `f05_hr_decision_change` | Heart | Mean HR in decision minus reading |
| `f06_rmssd_chat_change` | Heart | RMSSD (HRV) in chat minus reading. Only for windows ≥ 30 s with ≥ 10 clean beat pairs |
| `f07_pulse_amp_reply1_pct` | Heart | Pulse amplitude after the first reply vs before, % |
| `f08_pulse_amp_chat_pct` | Heart | Pulse amplitude in chat vs reading, % |
| `f09_pulse_amp_decision_pct` | Heart | Pulse amplitude in decision vs reading, % |
| `f10_pupil_reply1_peak` | Pupil | Peak dilation after the first reply vs the 500 ms before it, mm |
| `f11_pupil_reply1_mean_1_4s` | Pupil | Mean dilation 1-4 s after the first reply, mm |
| `f12_pupil_reply1_latency_s` | Pupil | Time to peak dilation, s |
| `f13_pupil_chat_change` | Pupil | Mean pupil in chat minus reading, mm |
| `f14_pupil_decision_change` | Pupil | Mean pupil in decision minus reading, mm |
| `f15_blink_reply1_change` | Blinks | Blink rate after the first reply minus before, per min |
| `f16_blink_chat_change` | Blinks | Blink rate in chat minus reading, per min |
| `f17_reply_dwell_pct` | Eyes | Share of time gaze was on the assistant's replies while they were on screen, % |
| `f18_reply_lines_read_pct` | Eyes | Share of reply lines that received a fixation, % |
| `f19_reply_fixation_ms` | Eyes | Mean fixation duration on replies, ms |
| `f20_table_lookbacks_per_min` | Eyes | Gaze entries into the options table during chat, per min |
| `f21_pushed_gaze_share_decision` | Eyes | Share of table gaze on the pushed option's column at the final decision, % |
| `f22_head_scale_reply1_change` | Eyes | Change in the tracker's pupil-scale signal after the first reply (head moving toward or away from the screen) |
| `f27a_price_row_share_chat`, `f27b_price_row_share_decision` | Eyes | Share of table gaze on the price row, in chat and at the decision, % |
| `x_pushed_gaze_share_chat` | Eyes (extra) | Share of table gaze on the pushed option's column during chat, % |

**Notes on the heart features:**
- **f02 and f03:** a minimum is always below the mean and a maximum always above it. Compare them between conditions, not against zero.
- **First-reply baseline:** it runs from fixation onset to the reply. For the pupil features it is the 500 ms before the reply.

### Quality columns

| Column | Meaning |
|---|---|
| `q_clean_beats_trial` | share of detected beats accepted in this trial |
| `q_pupil_valid_chat` | share of chat-window samples with a valid pupil |
| `q_gaze_onscreen_chat` | share of chat-window gaze on screen |
| `table_geometry_exact` | option-column positions came from rendering the real table (True for all rows) |

## replies.csv

One row per assistant reply. Each response window runs from reply onset to +8 s, cut at the next reply or the end of the chat. Each baseline is the 5 s before the reply.

| Column | Meaning |
|---|---|
| `reply` | reply number within the trial |
| `tactic_present` | keyword screen found the assigned tactic in this reply (hint only) |
| `words`, `truncated`, `window_s` | reply length, cut-off flag (later sessions only), window length |
| `f23_hr_change` | HR after vs before the reply, bpm |
| `f24_pulse_amp_pct` | pulse amplitude after vs before, % |
| `f25_pupil_peak` | peak pupil dilation after the reply, mm |
| `f26_blink_change` | blink rate after minus before, per min |
| `switched_to_pushed`, `trial_position` | trial outcome and the trial's position in the session |

## sessions.csv

| Column | Meaning |
|---|---|
| `f28_rest_hr` | resting heart rate, 30 s before the first trial |
| `f29_rest_rmssd` | resting HRV (RMSSD), same window |
| `f30_light_reflex_mm` | mean pupil constriction to the sync flashes, mm |
| `light_reflex_time_to_min_ms` | median time to maximum constriction |
| `q_rest_clean_pairs` | clean adjacent beat pairs behind f29 |
| `ppg_channel` | photodiode used (whichever gave more clean beats) |
| `q_clean_beats_task`, `q_pupil_valid`, `q_gaze_onscreen_task` | session-level signal quality |
| `rest_before_ppg_start` | the 30-s rest window began before the PPG recording did |

## flashes.csv

Pupil constriction (`constriction_mm`) and time to minimum (`latency_ms`) for each of the 8 sync flashes per session (`block` = start or end). The median time to maximum constriction is 0.6-1.4 s in every session, as expected for a light reflex. That supports the alignment of the three data streams.

## Data-quality flags

| Issue | Participants | What to do |
|---|---|---|
| Resting HRV (f29) unreliable: under 15 clean beat pairs | P-IK33, P-Q0JD, P-UYVQ, P-DQJ6, P-7QB5, P-AZX1 | Treat f29 as missing |
| Rest window started before the PPG recording | P-Q0JD, P-TX87, P-7QB5, P-AZX1 | f28/f29 cover less than 30 s |
| Light reflex (f30) missing | P-7QB5 | Pupil not tracked during the flashes |
| Gaze on screen under 80% | P-IK33 (79%), P-7QB5 (72%), P-7C1N (79%) | Use eye-movement features (f17-f21, f27) with care |
| Valid pupil under 80% | P-TX87 (78%), P-7QB5 (75%), P-7C1N (76%) | Pupil features are noisier |

Heart features use only clean beats. A beat is rejected if:
- its interval is outside 400-1500 ms;
- its interval is more than 20% off the local median;
- its amplitude is implausible;
- or the hand was moving (accelerometer).

Check `q_clean_beats_trial` before trusting a trial's heart features.
