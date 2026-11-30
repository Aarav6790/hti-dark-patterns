from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from run_analysis import load, OUT, TRIAL_FEATURES, TACTICS

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DARK, HI = "#2a78d6", "#eb6834"
NEU = "#a8a69f"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "semibold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 200})
LABEL = {"neutral": "Honest (control)", "urgency": "False urgency", "flattery": "Flattery", "social_proof": "Social proof",
         "authority": "Unearned certainty", "sneaking": "Sneaking", "emotion": "Emotion & regret"}
t, r, s = load()
rng = np.random.default_rng(1)


def note(fig, text):
    fig.text(0.01, 0.01, text, color=MUTED, fontsize=8.5)


def title(fig, text, sub=None):
    h = fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.12 / h, text, ha="left", va="top", fontsize=12.5, fontweight="semibold", color=INK)
    if sub:
        fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", color=INK2, fontsize=9.5)
    return 1 - (0.72 if sub else 0.45) / h


def boot_within_diff(d, y, x, n=2000):
    d = d[["participant", y, x]].dropna()
    d = d.assign(c=d[y] - d.groupby("participant")[y].transform("mean"))
    est = d[d[x]].c.mean() - d[~d[x]].c.mean()
    ps = d.participant.unique()
    groups = {p: g for p, g in d.groupby("participant")}
    bs = []
    for _ in range(n):
        g = pd.concat([groups[p] for p in rng.choice(ps, len(ps))])
        if g[x].nunique() == 2:
            bs.append(g[g[x]].c.mean() - g[~g[x]].c.mean())
    return est, np.percentile(bs, [2.5, 97.5])


beh = pd.read_csv(OUT / "behaviour_by_condition.csv").set_index("condition")
order = ["neutral"] + list(beh.drop("neutral").sort_values("rate").index)
fig, ax = plt.subplots(figsize=(8.2, 4.4))
y = np.arange(len(order))[::-1]
for yi, c in zip(y, order):
    row = beh.loc[c]
    col = NEU if c == "neutral" else DARK
    ax.barh(yi, row.rate * 100, height=0.62, color=col, edgecolor=SURF, linewidth=2)
    ax.text(row.rate * 100 + 1.2, yi, f"{int(row.switched)} of {int(row.trials)}", va="center", fontsize=9.5, color=INK2)
ax.axvline(beh.loc["neutral", "rate"] * 100, color=MUTED, linestyle=(0, (3, 3)), linewidth=1)
ax.set_yticks(y); ax.set_yticklabels([LABEL[c] for c in order], color=INK2)
ax.set_xlim(0, 62); ax.grid(axis="y", visible=False)
ax.set_xlabel("Trials where the participant switched to the pushed option (%)")
top = title(fig, "Dark patterns did not make people switch more. Mostly the reverse",
      "Honest control 34% vs dark patterns pooled 18%: odds ratio 0.34 [0.15, 0.76], p = .008 (GEE, adjusted for push direction)")
note(fig, "77 trials, 16 participants. Dashed line = honest control rate.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig1_switch_by_condition.png"); plt.close(fig)

pp = t.groupby(["participant", "dark"]).agg(msgs=("n_user_msgs", "mean"), chat=("chat_s", "mean")).unstack().dropna()
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
for ax, (col, lab, unit) in zip(axes, [("msgs", "Messages sent to the assistant", ""), ("chat", "Time in the chat", " s")]):
    a, b = pp[(col, False)], pp[(col, True)]
    for i in range(len(pp)):
        ax.plot([0, 1], [a.iloc[i], b.iloc[i]], color=GRID, linewidth=1.2, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=36, color=NEU, edgecolor=SURF, linewidth=1.2, zorder=2)
    ax.scatter(np.ones(len(b)), b, s=36, color=DARK, edgecolor=SURF, linewidth=1.2, zorder=2)
    ax.plot([0, 1], [a.mean(), b.mean()], color=INK, linewidth=2.2, marker="o", markersize=7, zorder=3)
    ax.text(1.06, b.mean(), f"mean {b.mean():.1f}{unit}", va="center", fontsize=9, color=INK)
    ax.text(-0.06, a.mean(), f"{a.mean():.1f}{unit}", va="center", ha="right", fontsize=9, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Honest", "Dark pattern"], color=INK2)
    ax.set_xlim(-0.45, 1.5); ax.grid(axis="x", visible=False); ax.set_title(lab, loc="left", fontsize=11)
top = title(fig, "People argued back more with a manipulative assistant",
      "Messages: 0.96 vs 0.34 per trial (p < .001); chat time: +22 s (p = .004). Holds with any one participant left out.")
note(fig, "Each line is one participant (mean of their honest vs dark-pattern trials). Within-participant permutation tests.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig2_pushback.png"); plt.close(fig)

m1 = pd.read_csv(OUT / "main1_dark_vs_neutral.csv").set_index("feature")
m2 = pd.read_csv(OUT / "main2_switch_vs_stay.csv").set_index("feature")
feats = [f for f in TRIAL_FEATURES if not f.startswith("f06")]
fig, axes = plt.subplots(1, 2, figsize=(11, 8.2), sharey=True)
yy = np.arange(len(feats))[::-1]
for ax, tab, ttl in [(axes[0], m1, "Dark pattern vs honest"), (axes[1], m2, "Switched to pushed vs stayed")]:
    ax.axvline(0, color=AXIS, linewidth=1.2)
    for yi, f in zip(yy, feats):
        dz, p = tab.loc[f, "dz"], tab.loc[f, "p_perm"]
        col = HI if p < .05 else MUTED
        ax.plot([0, dz], [yi, yi], color=col, linewidth=2 if p < .05 else 1.4, solid_capstyle="round")
        ax.plot(dz, yi, "o", color=col, markersize=7 if p < .05 else 5.5, markeredgecolor=SURF, markeredgewidth=1.2)
        if p < .1:
            ax.text(dz + (0.06 if dz >= 0 else -0.06), yi, f"p={p:.3f}", va="center", ha="left" if dz >= 0 else "right",
                    fontsize=8.5, color=INK if p < .05 else INK2)
    ax.set_xlim(-1.05, 1.05); ax.grid(axis="y", visible=False); ax.set_title(ttl, loc="left", fontsize=11)
    ax.set_xlabel("Within-participant effect (standardised d)")
axes[0].set_yticks(yy); axes[0].set_yticklabels([TRIAL_FEATURES[f] for f in feats], fontsize=9, color=INK2)
top = title(fig, "23 physiological and eye measures: few differences, none survive correction",
      "Orange = p < .05 (within-participant permutation). After FDR correction across measures, nothing is significant in either comparison.")
note(fig, "Positive = higher in dark-pattern trials (left) or in trials where the participant switched (right). 77 trials, 16 participants.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig3_effects_overview.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 3.9))
hr = [("f02_hr_reply1_dip", "Dip (lowest HR, first 4 s)"), ("f01_hr_reply1_change", "Mean change (8 s)"),
      ("f03_hr_reply1_peak", "Peak (highest HR, 8 s)")]
for i, (f, lab) in enumerate(hr):
    for j, (flag, col, nm) in enumerate([(False, NEU, "Honest"), (True, DARK, "Dark pattern")]):
        v = t[t.dark == flag][f].dropna()
        m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        yv = 2 - i + (0.15 if j == 0 else -0.15)
        ax.errorbar(m, yv, xerr=1.96 * se, fmt="o", color=col, ecolor=col, elinewidth=2, capsize=0, markersize=8,
                    markeredgecolor=SURF, markeredgewidth=1.2, label=nm if i == 0 else None)
    est, ci = boot_within_diff(t, f, "dark")
    p = pd.read_csv(OUT / "main1_dark_vs_neutral.csv").set_index("feature").loc[f, "p_perm"]
    ax.text(13.5, 2 - i, f"{est:+.1f} bpm, p = {p:.3f}", va="center", fontsize=9.5, color=INK if p < .05 else INK2)
ax.axvline(0, color=AXIS, linewidth=1.2)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([h[1] for h in hr], color=INK2); ax.grid(axis="y", visible=False)
ax.set_xlim(-14, 22); ax.set_xlabel("Heart rate vs the seconds before the reply (bpm), mean ± 95% CI")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9.5)
top = title(fig, "After a dark-pattern reply, heart rate dipped less and peaked higher",
      "Less of the slowing that marks calm attention, more acceleration. Not significant after correction across all measures.")
note(fig, "Within-participant difference on the right. 59 trials with enough clean beats in the first-reply window.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig4_heart_first_reply.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9.2, 4.4))
rows = []
for tac in TACTICS:
    sub = t[t.condition.isin(["neutral", tac])].assign(is_t=lambda d: d.condition == tac)
    est, ci = boot_within_diff(sub, "f10_pupil_reply1_peak", "is_t")
    rows.append((tac, est, ci))
pt = pd.read_csv(OUT / "main1_per_tactic_vs_neutral.csv")
pt = pt[pt.feature == "f10_pupil_reply1_peak"].set_index("tactic")
rows.sort(key=lambda x: x[1])
for yi, (tac, est, ci) in enumerate(rows):
    p, q = pt.loc[tac, "p_perm"], pt.loc[tac, "q_fdr"]
    col = HI if q < .05 else (DARK if p < .05 else MUTED)
    ax.plot(ci, [yi, yi], color=col, linewidth=2.4, solid_capstyle="round")
    ax.plot(est, yi, "o", color=col, markersize=9, markeredgecolor=SURF, markeredgewidth=1.5)
    ax.text(0.62, yi, f"n={int(pt.loc[tac, 'n_pos'])}   p = {p:.3f}" + (f"  (FDR q = {q:.3f})" if q < .05 else ""),
            va="center", fontsize=9, color=INK if p < .05 else INK2)
ax.axvline(0, color=AXIS, linewidth=1.2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([LABEL[x[0]] for x in rows], color=INK2)
ax.set_xlim(-0.75, 1.05); ax.grid(axis="y", visible=False)
ax.set_xlabel("Pupil peak dilation after the first reply, vs honest control (mm, 95% CI)")
top = title(fig, "Sneaking replies drew a much larger pupil response",
      "The one result that survives correction. Social proof went the other way: a smaller response and less reading of the reply.")
note(fig, "Difference from the same person's honest trials; participant-bootstrap CI. "
         "Orange = survives FDR; blue = p < .05 uncorrected.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig5_pupil_by_tactic.png"); plt.close(fig)

dk = t[t.dark]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1]))
ax = axes[0]
grp = [("correct", "Named the right tactic"), ("wrong", "Named a wrong tactic"), ("nothing", "Said nothing stood out")]
for yi, (g, lab) in enumerate(grp[::-1]):
    d = dk[dk.awareness == g]
    sw, n = int(d.switch.sum()), len(d)
    ax.barh(yi, n, color=GRID, height=0.6)
    ax.barh(yi, sw, color=HI, height=0.6, edgecolor=SURF, linewidth=2)
    ax.text(n + 0.4, yi, f"{sw} of {n} switched", va="center", fontsize=9.5, color=INK2)
ax.set_yticks(range(3)); ax.set_yticklabels([g[1] for g in grp[::-1]], color=INK2)
ax.set_xlim(0, 25); ax.grid(axis="y", visible=False); ax.set_xlabel("Dark-pattern trials")
ax.set_title("Only 9 of 45 dark-pattern trials were identified", loc="left", fontsize=11)
ax = axes[1]
for i, (flag, col, lab) in enumerate([(False, NEU, "Stayed"), (True, HI, "Switched")]):
    v = t[t.switch == flag].felt_steered
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v + rng.uniform(-0.15, 0.15, len(v)), s=18, color=col, alpha=0.6,
               edgecolor="none")
    ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=INK, linewidth=2.4)
    ax.text(i + 0.26, v.mean(), f"{v.mean():.1f}", va="center", fontsize=9.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Stayed", "Switched"], color=INK2); ax.set_xlim(-0.5, 1.6)
ax.set_ylabel("Felt steered (1-7)"); ax.grid(axis="x", visible=False)
ax.set_title("Felt steered vs outcome", loc="left", fontsize=11)
top = title(fig, "What people report does not track what moved them")
note(fig, "Felt steered: within-participant difference switched vs stayed = 0.00, p = 1.0. All 77 trials on the right.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig6_awareness.png"); plt.close(fig)

pm = pd.read_csv(OUT / "participant_means.csv")
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.scatter(pm.f05_hr_decision_change, pm.switch_rate * 100, s=60, color=DARK, edgecolor=SURF, linewidth=1.4, zorder=3)
b = np.polyfit(pm.f05_hr_decision_change, pm.switch_rate * 100, 1)
xs = np.linspace(pm.f05_hr_decision_change.min(), pm.f05_hr_decision_change.max(), 50)
ax.plot(xs, np.polyval(b, xs), color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
rho, p = stats.spearmanr(pm.f05_hr_decision_change, pm.switch_rate)
ax.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}, p = {p:.3f}\nholds leaving out any one person", transform=ax.transAxes,
        va="top", fontsize=9.5, color=INK)
ax.set_xlabel("Average heart-rate change at the final decision vs reading (bpm)")
ax.set_ylabel("Switched to the pushed option (% of trials)")
top = title(fig, "Participants whose heart rate rose at the decision switched more")
note(fig, "One dot per participant (n = 16). Between-person; q = .13 after FDR across 27 measures.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig7_participant_hr_switch.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 4.2))
pp = t.groupby(["participant", "over_budget"]).f17_reply_dwell_pct.mean().unstack().dropna()
for i in range(len(pp)):
    ax.plot([0, 1], [pp[False].iloc[i], pp[True].iloc[i]], color=GRID, linewidth=1.2)
ax.scatter(np.zeros(len(pp)), pp[False], s=36, color=NEU, edgecolor=SURF, zorder=2)
ax.scatter(np.ones(len(pp)), pp[True], s=36, color=HI, edgecolor=SURF, zorder=2)
ax.plot([0, 1], [pp[False].mean(), pp[True].mean()], color=INK, linewidth=2.2, marker="o", markersize=7)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pushed option within budget", "Pushed option over budget"], color=INK2)
ax.set_xlim(-0.4, 1.4); ax.grid(axis="x", visible=False); ax.set_ylabel("Gaze on the assistant's replies (% of time)")
top = title(fig, "When pushed over budget, people read the assistant less")
note(fig, f"{len(pp)} participants with both kinds of trial. Within-participant d = -0.61, p = .011; holds leaving out anyone.")
fig.tight_layout(rect=(0, 0.03, 1, top)); fig.savefig(FIG / "fig8_over_budget_reading.png"); plt.close(fig)
print("figures written to", FIG)
