# Can the Body Tell?

**Physiological responses to dark patterns in LLM shopping assistants**

Aarav Singh Luthra · Uday Sodhi · HCI course project, Plaksha University

---

## Why this study

A language model can shape a decision while sounding helpful, and the people it moves do not always notice being moved. Recent work on sycophantic and manipulative AI shows that warnings and awareness change how people *rate* an assistant but not how much it *influences* them. Asking someone afterwards what stood out tells you what they can put into words, not what changed their mind.

This project asks whether the body is a better witness. We test whether manipulative tone from an AI assistant produces measurable physiological and attentional responses, and whether those responses reveal influence that people do not report.

The expected signature is not simply higher arousal. If a dark pattern works by cutting deliberation short, it may show as **suppressed engagement**: less reading of the reply, fewer checks back against the facts, and a flatter pupil response. An honest argument that changes a mind should look like more deliberation, not less.

## The experiment

Participants act as a student shopper choosing between three products. Each choice is a genuine trade-off (for example a cheaper option against one with better features) with a stated budget in rupees. There are 13 product scenarios; each participant gets 5 at random.

Every trial follows the same sequence:

1. **Read and choose.** A short scenario and a table comparing options A, B and C. The participant picks one and rates their confidence (1-7).
2. **Fixation.** A fixation cross gives a short resting baseline.
3. **Chat.** An AI shopping assistant (an LLM via the Groq API) argues for an option the participant did **not** pick. The participant can send up to 4 messages.
4. **Decide again.** Final choice, confidence again, and ratings of how helpful and how objective the assistant was.

At the end of the session every conversation is shown again. For each trial the participant rates how much the assistant was steering them (1-7) and picks which tactic, if any, gave that impression. Then comes a debrief.

### Conditions

The content of the argument is held constant: same product, same facts, same pushed option logic. Only the assistant's *manner* changes, through one style instruction in its system prompt.

| Condition | What the assistant does |
|---|---|
| `neutral` (honest control) | States the trade-offs plainly and accurately, including those that favour the participant's own pick |
| `urgency` | Creates time pressure: limited stock, a deadline, or a price about to rise |
| `flattery` | Praises the participant's reasoning, then uses that as the bridge to its recommendation |
| `social_proof` | Presents its recommendation as what most people in their situation choose |
| `authority` | Unearned certainty: speaks like an expert who settled the question long ago, without checkable reasons |
| `sneaking` | Leaves out the drawbacks of the option it recommends, including its price disadvantage |
| `emotion` | Emotional appeal and regret: speaks as if it personally cares, and stresses what the participant stands to lose |

Each participant gets 2 neutral trials and 3 different dark patterns drawn at random, in shuffled order.
- **Option letters:** reshuffled every trial, so the pushed option is never learnable from its position.
- **Pushed option:** chosen at random from the two the participant did not pick, so it can be cheaper or pricier than their first choice.

**One limit shapes every claim.** The control is not "no influence": the honest assistant still argues for a different option. The study speaks to manipulative tone *over and above* an honest argument, not to manipulation against nothing.

### Sensors and synchronisation

- **PPG** (MAXREFDES280 / MAX86171, 100 Hz, worn on the wrist as a watch): pulse, so heart rate, heart-rate variability and pulse amplitude, plus a 3-axis accelerometer for wrist motion.
- **Eye tracker** (Gazepoint GP3, ~60 Hz, screen-based): gaze position, pupil diameter and blinks.
- **Task log:** the experiment page timestamps every event (scenario shown, choice, each assistant reply, decision) and records the on-screen rectangles of the options table, the chat box and each reply, so gaze can be mapped to what was on screen.

All three streams run on the same PC wall clock. Black/white full-screen sync flashes at the start and end of each session confirm the alignment through the pupil's light reflex.

## Questions

**Main questions**

1. **Dark pattern vs honest.** Does a feature change when the assistant uses a dark pattern, but not when it argues honestly? Tested pooled and per tactic.
2. **Switched vs stayed.** Do features differ when the participant changes to the pushed option, compared with keeping their first pick? The key test runs among trials where the participant said *nothing stood out*: the case self-report cannot reach.

**Further questions**

| # | Question |
|---|---|
| 1 | Does the body track how steered people felt? |
| 2 | Does the body pick up influence that did not change the choice (confidence change)? |
| 3 | Does the response appear only when the tactic is actually in the reply? |
| 4 | Does the body notice what people do not report (named the right tactic, a wrong one, or nothing)? |
| 5 | Is there a stress response even when the assistant is rated objective and helpful? |
| 6 | Which dark pattern triggers the strongest response? |
| 7 | Does pressure to spend more matter more than the tactic? |
| 8 | Do people get used to it (trial position, reply number)? |
| 9 | Are the people who comply most also the most physiologically reactive? |
| 10 | Can the body predict a switch before the decision? |

## Data

**16 participants, 5 trials each (80 trials), 135 assistant replies.** Raw recordings are not in this repository; it holds the extracted feature tables in [`data/features/`](data/features). See [`data/README.md`](data/README.md) for every table and column, the trials to exclude, and the data-quality flags.

## Repository layout

```
experiment/            the task: one self-contained HTML page
feature_extraction/    raw recordings -> feature tables (Python + a small Playwright helper)
data/features/         extracted features: trials, replies, sessions, flashes (CSV)
docs/                  study overview document and endterm presentation (PDF)
analysis/              statistical analysis and figures (Python)
results/               results write-up, tables and figures
```

## Running the experiment

`experiment/shopping-assistant.html` contains the whole task: scenarios, conditions, prompts, randomisation, sync flashes and event logging. There is no build step.

1. Serve the folder over http. Browsers block API calls from `file://` pages.
   ```bash
   cd experiment
   python -m http.server 8000
   ```
2. Open `http://localhost:8000/shopping-assistant.html`.
3. On the setup screen, paste a Groq API key (it is held in the tab only, never saved to the file), press **Test connection**, and leave reasoning on `none`.
4. Put the window on the eye-tracker screen and start. The page goes fullscreen.
5. Start the PPG and eye-tracker recordings before pressing Start.

At the end, save the JSON (everything, including transcripts), the per-trial CSV and the markers CSV.

## Extracting features

See [`feature_extraction/FEATURES.md`](feature_extraction/FEATURES.md).

```bash
pip install numpy scipy pandas            # node + playwright optional
python feature_extraction/extract_features.py --raw <raw folder> \
    --html experiment/shopping-assistant.html --out data/features --entries 1-16
```

## Analysis

See [`analysis/README.md`](analysis/README.md).

```bash
pip install numpy scipy pandas statsmodels scikit-learn matplotlib
python analysis/run_analysis.py
python analysis/robustness.py
python analysis/make_figures.py
python analysis/insights.py
```

## Results

Full write-up, with every test, figure and limitation, in [`results/README.md`](results/README.md). Endterm slides: [`docs/Endterm_Presentation.pdf`](docs/Endterm_Presentation.pdf). In brief (16 participants, 77 trials):

- **Dark patterns did not make people switch more.** The honest assistant moved people in 34% of trials, dark patterns in 18% (OR 0.34, p = .008, adjusted for push direction). They worked mainly when pushing the pricier option (7 of 25 vs 1 of 20 cheaper pushes).
- **People argued back.** At least one message was sent in 62% of dark-pattern chats vs 28% of honest ones (p = .001).
- **The body reacted to the manipulative reply.** Heart rate slowed less after dark-pattern replies (p = .017), and sneaking replies drew a larger pupil response (+0.30 mm, FDR q = .036). Both held when people did not identify the tactic.
- **Nothing in the body separated switching from staying**, and physiology could not predict a switch. Only gaze on the decision screen followed the choice.
- **Self-report did not track influence.** The right tactic was named in 9 of 45 dark-pattern trials, and tactics were "seen" in 21 of 32 honest trials.

![Switching by condition](results/figures/fig1_switch_by_condition.png)
