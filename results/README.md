# Results

Analysis of the extracted features for **16 participants, 77 trials**. 3 of 80 trials are excluded because the assistant's reply failed and the tactic never reached the participant (see [`../data/README.md`](../data/README.md#before-analysis-exclusions)).
- **Switched to the pushed option:** 19 trials.
- **Both switched and stayed at least once:** 10 participants.

Code is in [`../analysis/`](../analysis), every table in [`tables/`](tables) and every figure in [`figures/`](figures).

## How effects were tested

- **Within participant.** Every physiological comparison centres each measure on the participant's own mean, then shuffles the condition or outcome labels *within* each participant (5,000 permutations). Stable differences between people (resting heart rate, pupil size, reading speed) therefore cannot produce an effect. A linear mixed model with a random intercept per participant is reported alongside as a cross-check.
- **Multiple comparisons.** Each question tests up to 24 measures, so p-values are corrected with Benjamini-Hochberg FDR within each question. A pre-specified "engagement" family of six measures is corrected separately: pupil peak, pupil 1-4 s, reply dwell, lines read, look-backs, HR change.
- **Effect sizes.** Reported as *d*: the within-participant difference divided by the within-participant standard deviation.
- **Behaviour.** Switching is binary, so it is also modelled with logistic GEE clustered by participant.
- **Robustness.** Every result described as a finding was re-run leaving out each participant in turn ([`tables/robustness_checks.txt`](tables/robustness_checks.txt)).

With 16 people and 5 trials each, effects in any one tactic rest on 5-11 trials. Treat per-tactic results and anything that does not survive correction as exploratory.

## Headline findings

1. **Dark patterns did not make people switch more. They mostly made them switch less.** The honest assistant moved people in 34% of trials and the dark-pattern assistants in 18%.
2. **People argued back.** With a manipulative assistant they sent almost three times as many messages and stayed in the chat 22 s longer.
3. **The body responded to the reply, not to the decision.** Dark-pattern replies drew less heart-rate slowing and more acceleration. Sneaking replies drew a much larger pupil response, the only physiological difference between conditions that survives correction.
4. **No physiological measure, and no eye measure before the decision, separated switching from staying**, including among people who said nothing stood out. Only gaze on the decision screen followed the choice. The pupil effect seen in the first 8 participants did not replicate in the next 8.
5. **Self-report did not track influence.** Feeling steered was the same whether people switched or not, and only 9 of 45 dark-pattern trials had the tactic correctly identified.
6. **The body registered manipulation people could not name** (exploratory). The heart-rate effect held in dark-pattern trials where no tactic was identified, and so did the sneaking pupil effect, in the 9 of 11 sneaking trials where it went unnamed. See [Additional insights](#additional-insights).
7. **Dark patterns worked mainly when upselling, and resistance grew over the session** (exploratory). 7 of 25 pricier pushes worked vs 1 of 20 cheaper ones. Switching fell with each decision after adjustment (p = .003).

---

## Behaviour

![Switching by condition](figures/fig1_switch_by_condition.png)

**Switch rate by condition:**

| Condition | Switched to pushed | Rate |
|---|---|---|
| Honest (control) | 11 / 32 | 34% |
| False urgency | 4 / 8 | 50% |
| Social proof | 2 / 6 | 33% |
| Emotion & regret | 1 / 5 | 20% |
| Sneaking | 1 / 11 | 9% |
| Flattery | 0 / 8 | 0% |
| Unearned certainty | 0 / 7 | 0% |

- **Dark patterns pooled vs honest:**
  - Odds ratio 0.43 [0.19, 0.98], p = .045.
  - Adjusted for whether the pushed option was pricier: **0.34 [0.15, 0.76], p = .008**.
  - Without urgency trials: 0.26, p = .006.
  - The within-participant permutation test points the same way but is not significant (p = .13): 7 participants switched more under the honest assistant, 3 under dark patterns, and 6 equally.
- **False urgency was the only tactic at or above the honest rate.** Flattery and unearned certainty never moved anyone.
- **Pushback:**
  - Messages sent to the assistant: 0.96 vs 0.34 per trial (d = 0.87, p < .001).
  - Time in chat: 62 vs 40 s (d = 0.71, p = .004).
  - Both hold with any participant left out.
  - Controlling for messages sent does not remove the lower switch rate (OR 0.39, p = .05), so arguing back alone does not explain it.

![Pushback](figures/fig2_pushback.png)

**Other behavioural results:**

| Comparison | Result |
|---|---|
| Felt steered, dark vs honest | 4.6 vs 4.0 on 1-7, d = 0.45, p = .08 |
| Objectivity rating, dark vs honest | 3.6 vs 4.0, p = .22 |
| Helpfulness rating, dark vs honest | No difference |
| Confidence after switching | Fell slightly (−0.05) vs rising +0.72 when staying, d = −0.64, p = .010 |
| Pushed option pricier | Switching somewhat more likely (30% vs 20%), p = .09 |
| Pushed option over budget | No effect on switching |

## Main question 1: does the body respond to a dark pattern but not to honest argument?

**Partly, at the moment the reply arrives.** Across all 23 measures, three differ at p < .05 and none survive FDR correction.

![Effects overview](figures/fig3_effects_overview.png)

| Measure | Dark minus honest (within participant) | d | p | Robustness |
|---|---|---|---|---|
| HR dip after first reply | +3.2 bpm (smaller dip) | 0.73 | .017 | p < .05 in 14/16 leave-one-out; holds in high-quality-PPG trials only (p = .031) |
| HR peak after first reply | +4.0 bpm | 0.60 | .048 | 8/16 leave-one-out |
| HR mean change after first reply | +2.4 bpm | 0.54 | .072 | |
| Head-distance signal after first reply | lower | −0.57 | .026 | |

After an honest reply, heart rate dipped by about 9 bpm. That slowing is the classic orienting response of calm, attentive intake. After a dark-pattern reply the dip was about a third smaller and the peak higher. The pattern fits a more defensive, aroused response rather than calm reading.

![Heart response](figures/fig4_heart_first_reply.png)

**Per tactic against the same person's honest trials:**

| Tactic | Measure | Effect | p | FDR q |
|---|---|---|---|---|
| **Sneaking** | Pupil peak dilation after first reply | **+0.30 mm**, d = 1.23 | **.001** | **.036** |
| Sneaking | Pupil dilation 1-4 s | +0.22 mm, d = 1.10 | .012 | .14 |
| Flattery | Pulse amplitude after first reply | −8.0% (consistent with vasoconstriction), d = −1.40 | .005 | .12 |
| Social proof | Pupil peak dilation | −0.31 mm, d = −1.37 | .016 | .27 |
| Social proof | Gaze dwell on replies | −13.7 points, d = −1.15 | .022 | .27 |

The sneaking result is the strongest in the study:
- It holds with any participant left out (p ≤ .008 in all 16 runs).
- It appears in 9 of 11 participants who had a sneaking trial.
- It is not explained by reply length: sneaking and honest first replies both averaged 62 words.

Sneaking replies leave out the recommended option's drawbacks, including its price, so the reader has to work out what is missing. A larger pupil response is the usual marker of that extra mental effort.

Social proof went the opposite way: a smaller pupil response and less reading of the reply.

![Pupil by tactic](figures/fig5_pupil_by_tactic.png)

## Main question 2: does the body separate switching from staying?

**No.** None of the 23 measures differs reliably between trials where the participant switched and trials where they stayed:
- **All trials:** the smallest permutation p is .054, for blink rate during chat (higher when switching).
- **One exception in the mixed model: gaze on the pushed option at the final decision.** This was 55% in switched trials vs 29% in stayed trials (mixed model p = .026; permutation p = .10). It reflects the choice being made, not a predictor of it; see Additional insights 10.
- **Trials where the participant said nothing stood out** (29 trials, 7 switches), which is the key test: no measure below p = .10.
- **Dark-pattern trials only:** no measure below p = .07.

**Earlier pilot result:** in the first 8 participants, switching went with a flatter pupil response to the first reply. With these features that is d ≈ −0.6 (p = .09-.16), and in the 8 new participants d ≈ −0.1 (p = .75-.81). The effect **did not replicate**. In the pooled 16 it is d = −0.3, p = .22.

An engagement index (the within-person average of pupil peak, reply dwell, lines read and look-backs) also did not differ by outcome (p = .64).

## Further questions

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Does the body track how steered people felt? | **Weakly** | Within a person, trials rated more steering had stronger blink suppression after the reply (r = −0.26, p = .039) and a shallower HR dip (r = 0.32, p = .054). Neither survives correction. |
| 2 | Does the body pick up influence that did not change the choice? | **No** | No measure tracks confidence change, overall or among trials where the choice stayed. The smallest p is .047, and nothing survives correction (all q > .5). |
| 3 | Does the response appear only when the tactic is in the reply? | **Hint, pupil only** | Replies where the keyword screen found the tactic drew a larger pupil peak (+0.08 mm, p = .07; mixed model p = .021). Within the same trial the difference shrinks (p = .28). The keyword screen misses paraphrased tactics, so this is a lower bound. |
| 4 | Does the body notice what people do not report? | **Partly** | In dark-pattern trials where people said nothing stood out, blink rate in the chat was lower (d = −0.67, p = .005, q = .13) and gaze on the price row higher (d = 0.62, p = .014). These people were still looking, especially at prices, but did not name a tactic. Switch rates: named the right tactic 3/9, named a wrong one 1/18, said nothing 4/18. |
| 5 | Is there a stress response even when the assistant is rated objective and helpful? | **No** | No measure tracks helpfulness or objectivity ratings (all q > .8). |
| 6 | Which dark pattern triggers the strongest response? | **Sneaking** (pupil) | Tactics differ in pupil response to the first reply (mixed-model LRT p = .013 for pupil 1-4 s, p = .040 for peak). Urgency and sneaking drew the largest dilation (+0.66, +0.63 mm peak), social proof the smallest (+0.20 mm). Not significant after correction across measures (q = .15). |
| 7 | Does pressure to spend more matter more than the tactic? | **It changes reading** | When the pushed option was over budget, people looked at the assistant's replies less (−7.7 points, d = −0.61, p = .011, q = .09; holds with any participant left out). Heart rate (−2.8 bpm, p = .006) and pupil (−0.17 mm, p = .006) at the decision were lower. The over-budget effect on reading points the same way with honest and with dark-pattern assistants (not significant within either alone). |
| 8 | Do people get used to it? | **Some signs** | Across the session, pupil during chat fell (r = −0.28, p = .023), lines read fell (r = −0.26, p = .040) and look-backs to the table rose (r = 0.25, p = .053). Switching fell across the session once condition and push direction are accounted for (OR 0.71 per decision, p = .003; unadjusted p = .057; see Additional insights 8). Within a chat, blink suppression weakens with each successive reply (r = 0.43, q = .002), but later replies have a different baseline (reading or typing instead of the fixation cross), so this is likely partly a baseline artefact. |
| 9 | Are the people who comply most also the most physiologically reactive? | **Yes, between people** | Participants with a larger HR rise at the final decision switched more often (Spearman ρ = 0.67, p = .005; 0.59-0.84 leaving out anyone; q = .13 across 27 measures). Those with larger pupil responses to the first reply did too (ρ = 0.56, p = .024). Resting HR, resting HRV and light reflex do not predict switching. |
| 10 | Can the body predict a switch before the decision? | **No** | Leave-one-participant-out logistic models: first-reply physiology AUC 0.29, whole-chat physiology and gaze 0.39, task context 0.47, task context + self-report 0.48, all at or below chance (0.5). Nothing predicts an individual switch out of sample at this sample size. |

![Awareness](figures/fig6_awareness.png)

![Participant level](figures/fig7_participant_hr_switch.png)

![Over budget](figures/fig8_over_budget_reading.png)

## Additional insights

These come from exploratory analyses beyond the planned questions ([`../analysis/insights.py`](../analysis/insights.py), [`tables/insights_output.txt`](tables/insights_output.txt)). They use the same within-participant permutation tests, and leave-one-out checks are given where noted. None was pre-specified, so present them as exploratory.

**1. The body registered manipulation people did not identify.** In 36 of 45 dark-pattern trials, people named no tactic or the wrong one.
- In those unidentified trials the heart's orienting dip after the first reply was still smaller than after an honest reply: +3.0 bpm, d = 0.69, p = .030 (p < .05 in 12/16 leave-one-out runs).
- Sneaking went unidentified in 9 of 11 trials, yet those 9 still drew a larger pupil response than honest replies: +0.25 mm, d = 1.11, p = .012 (16/16 leave-one-out).
- The physiological signal is therefore not just a by-product of consciously spotting the tactic.

![Body vs awareness](figures/fig9_body_vs_awareness.png)

**2. The heart effect holds beyond the first reply.** Across all 99 assistant replies with clean heart data, heart rate after dark-pattern replies rose 2.2 bpm more than after honest ones (d = 0.46, p = .049; 9/16 leave-one-out).

**3. Pushback was the main defence, and it was broad.**
- **Overall:** participants sent at least one message in 62% of dark-pattern chats vs 28% of honest ones (d = 0.87, p = .001; 16/16 leave-one-out).
- **By tactic:** flattery drew the most, with 88% of chats containing a message (+1.0 messages vs honest, p = .001). Sneaking (p = .016) and social proof (p = .027) also drew more messages.
- **Exception:** unearned certainty drew no more pushback than honest argument, yet still moved no one.

**4. People sensed bias they could not name.**
- Unearned-certainty replies were rated much less objective than honest replies: −1.6 on a 1-7 scale, d = −1.33, p = .012 (16/16 leave-one-out). Only 1 in 7 of those trials had the tactic named.
- Sneaking got the lowest objectivity rating of any condition (2.6 vs 4.0; p = .11).

**5. Naming the tactic did not protect.**

| Dark-pattern trials | Switched |
|---|---|
| Named the correct tactic | 3 / 9 (33%) |
| Said nothing stood out | 4 / 18 (22%) |
| Named a wrong tactic | 1 / 18 (6%) |

- False urgency was named in 3 of 8 trials and was still the most effective tactic (50%).
- Across tactics, how steered people felt barely related to how often the tactic worked (ρ = 0.14, 6 tactics, descriptive).

![Tactic profile](figures/fig10_tactic_profile.png)

**6. Body vs self-report as a manipulation detector.** Leave-one-participant-out models were asked to tell a dark-pattern trial from an honest one.
- First-reply physiology reached AUC 0.61 (p = .12).
- The participant's own steering rating also reached 0.61 (p = .09).
- Neither is reliable at this sample size. The physiology from a few seconds after one reply carried about as much information as the participant's own judgement after the whole chat.

**7. Dark patterns worked mainly when they upsold.**

| Push direction | Honest | Dark pattern |
|---|---|---|
| Toward the cheaper option | 7 / 20 (35%) | **1 / 20 (5%)** |
| Toward the pricier option | 4 / 12 (33%) | 7 / 25 (28%) |

- **Within dark-pattern trials:** pricier pushes worked far more often than cheaper ones (OR 7.7, p = .032, GEE; Fisher p = .059).
- **Honest vs dark gap:** it comes almost entirely from cheaper pushes (OR 0.10, p = .026). For pricier pushes, dark patterns were about as effective as honest advice (OR 0.85, p = .79).
- **Caveat:** the interaction is not significant (p = .17), and push direction was not randomised, so treat this as a strong lead rather than an established effect.

**8. People got harder to push as the session went on.**
- **Switch rates by decision:** 38%, 27%, 31%, 0%, 25%.
- **Adjusted for condition and push direction:** each later decision lowered the odds of switching (OR 0.71, p = .003). Unadjusted, the trend is p = .057.
- **Shape:** the decline is not monotonic. Decision 4 had 0 of 14 switches but also the fewest dark-pattern trials.
- **Body:** pupil response during chat and reading of replies also declined (further question 8).

![Upselling and session](figures/fig11_upsell_and_session.png)

**9. People "saw" tricks in honest advice too.**
- **Honest trials:** a tactic was reported in 21 of 32 (66%), most often "left out the downsides" or "spoke as if it personally cared".
- **Dark-pattern trials:** 27 of 45 (60%).
- **Within person:** reporting a tactic was no more likely after a dark pattern (p = .80).

Self-reported detection is therefore uninformative in both directions: it misses real tactics and flags absent ones.

**10. Gaze follows the choice at the final decision, not before it.**

| Gaze on the pushed option | Stayed | Switched | Test |
|---|---|---|---|
| Final decision screen, all trials | 29% | **55%** | mixed model p = .026; permutation p = .10 (8 informative participants) |
| Final decision screen, dark-pattern trials | 22% | **75%** | mixed model p = .003, but only 4 switches from 2 informative participants |
| During the chat, all trials | 27% | 19% | p = .09 (if anything, *less*) |

- **Gaze cascade:** this matches the "gaze cascade" effect (Shimojo et al., 2003), where gaze drifts to the option about to be chosen. It is the only signal that tracks the outcome.
- **Not a prediction:** it appears on the decision screen, not during the persuasion, so it marks the choice being executed rather than predicting it.

**11. Blink suppression is the most reliable attention marker.**
- **First reply:** blink rate dropped by 15 per minute when it appeared. 15 of 16 participants showed the drop (t(15) = −6.7, p < .001).
- **Honest vs dark:** −12 vs −18 per minute, not significantly different (p = .15).
- **Later replies:** the drop is much smaller (−3 to −6 per minute), partly because later replies have a different baseline.

It shows that people attended to replies, not that they were manipulated.

**12. Some replies were barely read.**
- **Quick closures:** 12 of 40 one-reply chats were closed within 10 s, although first replies ran a median of 60 words.
- **Usable measures** (of 77 trials): reply gaze 77, blinks 77, pupil 73, heart 59. Heart data were lost mainly when hands moved during typing.

**13. Trends between people (n = 16, not significant):**
- Participants who read dark-pattern replies less than honest ones switched more under dark patterns (ρ = −0.49, p = .052). This is the "disengagement goes with compliance" pattern the study hypothesised, visible only at the level of people.
- Switch rates under honest and dark assistants were only loosely related (ρ = 0.41, p = .11). Susceptibility looked partly, not fully, like a stable trait.

## Interpretation

1. **The study hypothesised that dark patterns work by suppressing deliberation**, which would show as flatter pupils, less reading and fewer checks. The data do not support that here. Dark-pattern replies drew *more* engagement:
   - more messages, longer chats;
   - a defensive heart-rate response;
   - for sneaking, a larger pupil response.

   That engagement went with *less* switching. In this setting, with a visible attribute table and a modest stake, participants mostly resisted the manipulative styles. Only false urgency did as well as an honest argument.

2. **The physiological response is tied to the reply, not to the decision.** Dark-pattern and sneaking replies are physiologically distinguishable from honest ones in the seconds after they appear. Within a person, nothing distinguishes the trials that end in a switch, and nothing predicts a switch. The body registered *that* something was off, not *whether* it worked.

3. **Self-report and influence are dissociated**, consistent with the literature that motivated the study. Felt steering was identical for switched and stayed trials, and tactic identification was poor (20%). Where the body did reflect unreported processing, it is in the "nothing stood out" trials: fewer blinks and more gaze on prices. It is suggestive, not a hidden marker of being influenced.

4. **Between people, reactivity and compliance go together.** The participants whose heart rate rose at the decision were the ones who switched more. That is a trait-level association across 16 people, not evidence that any single response causes a switch.

## Limitations

- **Sample size.** 16 participants and 19 switches; per-tactic cells hold 5-11 trials. Most effects do not survive correction for the number of measures, and the one pilot finding that looked strong did not replicate.
- **Control condition.** The honest assistant still argued for another option. Every comparison is manipulative tone *over and above* an honest argument.
- **Measurement.**
  - **Heart:** first-reply heart features exist for 59 of 77 trials. Some windows had too few clean beats, because the PPG watch was worn on the wrist and moved during typing.
  - **HRV:** within-trial HRV (f06) is too sparse to interpret.
  - **Resting HRV:** unreliable for 6 participants (see the data README).
  - **Pupil:** sensitive to screen luminance. Pupil features compare windows on the same screen type or against the moment just before the reply.
- **Tactic delivery.** The tactic keyword screen misses paraphrases, so `tactic_present` underestimates delivery.
- **Push direction.** The pushed option was cheaper than the participant's first pick in about half of trials. This changes what "being persuaded" means and is controlled for where relevant.

## Reproduce

```bash
pip install numpy scipy pandas statsmodels scikit-learn matplotlib
python analysis/run_analysis.py     # tables -> results/tables/
python analysis/robustness.py       # leave-one-out and sensitivity checks
python analysis/make_figures.py     # figures -> results/figures/
python analysis/insights.py         # additional insights, tables and figures 9-11
```
