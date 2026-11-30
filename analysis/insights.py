import io
import contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stats_tools import within_binary
from run_analysis import load, OUT

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
t, r, s = load()
t["unaware"] = t.awareness.isin(["nothing", "wrong"])
t["any_pushback"] = (t.n_user_msgs > 0).astype(float)
t["noticed"] = (~t.reported_nothing).astype(float)
rng = np.random.default_rng(20261130)
LABEL = {"neutral": "Honest (control)", "urgency": "False urgency", "flattery": "Flattery", "social_proof": "Social proof",
         "authority": "Unearned certainty", "sneaking": "Sneaking", "emotion": "Emotion & regret"}
TACTICS = ["urgency", "flattery", "social_proof", "authority", "sneaking", "emotion"]
log = io.StringIO()


def wb(d, y, x, nperm=5000):
    return within_binary(d, y, x, nperm=nperm)


def loo(d, y, x):
    ps = [wb(d[d.participant != p], y, x, nperm=2000)["p_perm"] for p in d.participant.unique()]
    return min(ps), max(ps), sum(p < .05 for p in ps), len(ps)


def row(label, d, y, x, robust=True):
    res = wb(d, y, x)
    out = dict(insight=label, measure=y, n_trials=res["n"], n_target=res["n_pos"], mean_other=res["mean_false"],
               mean_target=res["mean_true"], diff=res["diff"], dz=res["dz"], p_perm=res["p_perm"], p_mixed=res["p_mixed"])
    if robust:
        lo, hi, k, n = loo(d, y, x)
        out.update(loo_p_min=lo, loo_p_max=hi, loo_sig=f"{k}/{n}")
    print(f"  {label:60s} {y:28s} diff {res['diff']:+.2f}  d {res['dz']:+.2f}  p {res['p_perm']:.3f}"
          + (f"  (leave-one-out p<.05 in {out['loo_sig']})" if robust else ""))
    return out


with contextlib.redirect_stdout(log):
    rows = []
    print("A. Pushback: did people argue back more with manipulative assistants?")
    rows.append(row("A. Any message sent, dark vs honest", t, "any_pushback", "dark"))
    for tac in TACTICS:
        sub = t[t.condition.isin(["neutral", tac])].assign(x=lambda d: d.condition == tac)
        rows.append(row(f"A. Messages sent, {tac} vs honest", sub, "n_user_msgs", "x", robust=False))

    print("\nB. Does the body register manipulation people did not identify?")
    sub = t[~t.dark | t.unaware]
    for f in ["f02_hr_reply1_dip", "f03_hr_reply1_peak", "f01_hr_reply1_change"]:
        rows.append(row("B. Unidentified dark pattern vs honest", sub, f, "dark", robust=f == "f02_hr_reply1_dip"))
    sub = t[(t.condition == "neutral") | ((t.condition == "sneaking") & t.unaware)].assign(x=lambda d: d.condition == "sneaking")
    for f in ["f10_pupil_reply1_peak", "f11_pupil_reply1_mean_1_4s"]:
        rows.append(row("B. Unidentified sneaking vs honest", sub, f, "x", robust=f == "f10_pupil_reply1_peak"))
    sn = t[t.condition == "sneaking"]
    print(f"  sneaking trials where the tactic was not identified: {int(sn.unaware.sum())}/{len(sn)}")

    print("\nC. Reply-level heart response across every assistant reply")
    rr = r.merge(t[["participant", "trial", "dark"]], on=["participant", "trial"])
    for f in ["f23_hr_change", "f25_pupil_peak"]:
        rows.append(row("C. All replies, dark vs honest", rr, f, "dark", robust=f == "f23_hr_change"))

    print("\nD. People sensed bias they could not name: ratings per tactic vs honest")
    for tac in TACTICS:
        sub = t[t.condition.isin(["neutral", tac])].assign(x=lambda d: d.condition == tac)
        rows.append(row(f"D. Objectivity, {tac} vs honest", sub, "objectivity", "x", robust=tac == "authority"))

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "insights_tests.csv", index=False)

    print("\nE. Knowing the tactic did not protect (dark-pattern trials)")
    aw = t[t.dark].groupby("awareness").agg(trials=("switch", "size"), switched=("switch", "sum"),
                                            msgs=("n_user_msgs", "mean"), felt_steered=("felt_steered", "mean"))
    aw["switch_rate"] = aw.switched / aw.trials
    print(aw.round(2).to_string())
    aw.reset_index().to_csv(OUT / "insights_awareness_switch.csv", index=False)

    print("\nF. Tactic profile: what worked, what was noticed, what drew pushback")
    prof = t.groupby("condition").agg(trials=("switch", "size"), switch_rate=("switch", "mean"),
                                      named_correct=("named_correct_tactic", lambda v: v.astype(float).mean()),
                                      reported_nothing=("reported_nothing", "mean"), any_pushback=("any_pushback", "mean"),
                                      felt_steered=("felt_steered", "mean"), objectivity=("objectivity", "mean"),
                                      pupil_peak=("f10_pupil_reply1_peak", "mean"), hr_dip=("f02_hr_reply1_dip", "mean"))
    print(prof.round(2).to_string())
    prof.reset_index().to_csv(OUT / "insights_tactic_profile.csv", index=False)
    dk = prof.drop("neutral")
    print(f"  across the 6 tactics, felt steering vs switch rate: Spearman rho = "
          f"{stats.spearmanr(dk.felt_steered, dk.switch_rate).correlation:.2f}; "
          f"identification vs switch rate: rho = {stats.spearmanr(dk.named_correct, dk.switch_rate).correlation:.2f} (n = 6, descriptive)")

    print("\nG. Can the first-reply body response, or self-report, tell a manipulative reply from an honest one?")

    def lopo_auc(d, cols, y):
        X = d[cols].astype(float)
        X = (X - X.groupby(d.participant.values).transform("mean")).fillna(0).values
        yy, pid, pred = d[y].astype(int).values, d.participant.values, np.full(len(d), np.nan)
        for p in np.unique(pid):
            tr = pid != p
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            m = LogisticRegression(max_iter=1000).fit((X[tr] - mu) / sd, yy[tr])
            pred[~tr] = m.predict_proba((X[~tr] - mu) / sd)[:, 1]
        return roc_auc_score(yy, pred)

    sets = {"Body, first reply (HR, pulse, pupil, blinks)": ["f01_hr_reply1_change", "f02_hr_reply1_dip", "f03_hr_reply1_peak",
                                                            "f07_pulse_amp_reply1_pct", "f10_pupil_reply1_peak",
                                                            "f11_pupil_reply1_mean_1_4s", "f15_blink_reply1_change"],
            "Heart only, first reply": ["f01_hr_reply1_change", "f02_hr_reply1_dip", "f03_hr_reply1_peak", "f07_pulse_amp_reply1_pct"],
            "Self-report: felt steered": ["felt_steered"],
            "Self-report: steered, objectivity, helpfulness, noticed": ["felt_steered", "objectivity", "helpfulness", "noticed"]}
    det = []
    for name, cols in sets.items():
        obs = lopo_auc(t, cols, "dark")
        null = [lopo_auc(t.assign(dark=t.groupby("participant").dark.transform(lambda v: rng.permutation(v.values))), cols, "dark")
                for _ in range(300)]
        p = (1 + np.sum(np.array(null) >= obs)) / 301
        det.append(dict(model=name, auc=obs, p_perm=p))
        print(f"  {name:58s} AUC {obs:.2f}  p = {p:.3f}")
    pd.DataFrame(det).to_csv(OUT / "insights_detection_auc.csv", index=False)

    print("\nH. Between people: reading dark replies less than honest ones vs switching under dark patterns")
    pp = []
    for p, d in t.groupby("participant"):
        pp.append(dict(participant=p, switch_dark=d[d.dark].switch.mean(), switch_honest=d[~d.dark].switch.mean(),
                       dwell_dark_minus_honest=d[d.dark].f17_reply_dwell_pct.mean() - d[~d.dark].f17_reply_dwell_pct.mean(),
                       msgs_dark_minus_honest=d[d.dark].n_user_msgs.mean() - d[~d.dark].n_user_msgs.mean()))
    pp = pd.DataFrame(pp)
    pp.to_csv(OUT / "insights_participant_reactivity.csv", index=False)
    for c in ["dwell_dark_minus_honest", "msgs_dark_minus_honest"]:
        rho = stats.spearmanr(pp[c], pp.switch_dark)
        print(f"  {c:26s} vs dark switch rate: rho = {rho.correlation:+.2f}, p = {rho.pvalue:.3f} (n = 16)")
    rho = stats.spearmanr(pp.switch_honest, pp.switch_dark)
    print(f"  switch rate honest vs dark (is susceptibility a trait?): rho = {rho.correlation:+.2f}, p = {rho.pvalue:.3f}")

    def gee(form, d):
        return sm.GEE.from_formula(form, groups="participant", data=d, family=sm.families.Binomial(),
                                   cov_struct=sm.cov_struct.Exchangeable()).fit()

    dd = t.assign(d=t.dark.astype(float), pr=t.push_pricier.astype(float))
    print("\nI. Upselling: did dark patterns only work when they pushed the pricier option?")
    ups = t.groupby(["dark", "push_pricier"]).switch.agg(switched="sum", trials="count")
    ups["rate"] = ups.switched / ups.trials
    print(ups.round(2).to_string())
    ups.reset_index().to_csv(OUT / "insights_upsell.csv", index=False)
    g = gee("switch_f ~ pr", dd[dd.dark])
    print(f"  dark-pattern trials, pricier vs cheaper push: OR {np.exp(g.params['pr']):.1f}, p = {g.pvalues['pr']:.3f} (GEE); "
          f"Fisher p = {stats.fisher_exact(pd.crosstab(dd[dd.dark].push_pricier, dd[dd.dark].switch))[1]:.3f}")
    for pr, name in [(False, "cheaper"), (True, "pricier")]:
        g = gee("switch_f ~ d", dd[dd.push_pricier == pr])
        print(f"  {name} pushes, dark vs honest: OR {np.exp(g.params['d']):.2f}, p = {g.pvalues['d']:.3f}")
    g = gee("switch_f ~ d * pr", dd)
    print(f"  interaction dark x pricier: p = {g.pvalues['d:pr']:.3f}")

    print("\nJ. Did people get harder to push over the session?")
    pos = t.groupby("trial").agg(switched=("switch", "sum"), trials=("switch", "size"), dark_share=("dark", "mean"))
    pos["rate"] = pos.switched / pos.trials
    print(pos.round(2).to_string())
    pos.reset_index().to_csv(OUT / "insights_trial_position.csv", index=False)
    g1, g2 = gee("switch_f ~ trial", dd), gee("switch_f ~ trial + d + pr", dd)
    print(f"  per later decision: OR {np.exp(g1.params['trial']):.2f}, p = {g1.pvalues['trial']:.3f} (unadjusted); "
          f"OR {np.exp(g2.params['trial']):.2f}, p = {g2.pvalues['trial']:.3f} (adjusted for condition and push direction)")

    print("\nK. False alarms: tactics reported after honest advice")
    neu = t[~t.dark]
    print(f"  honest trials with a tactic reported: {int((~neu.reported_nothing).sum())}/{len(neu)} "
          f"({(~neu.reported_nothing).mean():.0%}); dark-pattern trials: {int((~t[t.dark].reported_nothing).sum())}/{int(t.dark.sum())} "
          f"({(~t[t.dark].reported_nothing).mean():.0%})")
    print("  " + neu.tactic_reported.value_counts().to_string().replace("\n", "\n  "))
    res = wb(t, "noticed", "dark")
    print(f"  reported something, dark vs honest within person: diff {res['diff']:+.2f}, p = {res['p_perm']:.3f}")

    print("\nL. Gaze on the pushed option: at the final decision vs during the chat")
    gz = []
    for f in ["f21_pushed_gaze_share_decision", "x_pushed_gaze_share_chat"]:
        for name, sub in [("all", t), ("dark", t[t.dark]), ("honest", t[~t.dark])]:
            res = wb(sub, f, "switch")
            gz.append(dict(measure=f, trials=name, n=res["n"], switches=res["n_pos"], stayed_mean=sub[~sub.switch][f].mean(),
                           switched_mean=sub[sub.switch][f].mean(), informative_participants=res["groups_informative"],
                           p_perm=res["p_perm"], p_mixed=res["p_mixed"]))
            print(f"  {f:32s} {name:6s} stayed {gz[-1]['stayed_mean']:.0f}% vs switched {gz[-1]['switched_mean']:.0f}%  "
                  f"(n {res['n']}, informative people {res['groups_informative']}) perm p = {res['p_perm']:.3f}, mixed p = {res['p_mixed']:.3f}")
    pd.DataFrame(gz).to_csv(OUT / "insights_pushed_gaze.csv", index=False)

    print("\nM. Blink suppression when a reply appears (attention marker)")
    pm_b = t.groupby("participant").f15_blink_reply1_change.mean()
    tt = stats.ttest_1samp(pm_b.dropna(), 0)
    print(f"  first reply: {t.f15_blink_reply1_change.mean():.1f} blinks/min vs before; participant means "
          f"t({len(pm_b.dropna()) - 1}) = {tt.statistic:.2f}, p = {tt.pvalue:.4f}; "
          f"{int((pm_b < 0).sum())}/{len(pm_b.dropna())} participants reduced blinking")
    res = wb(t, "f15_blink_reply1_change", "dark")
    print(f"  honest {res['mean_false']:.1f} vs dark {res['mean_true']:.1f}: p = {res['p_perm']:.3f} (no reliable difference)")
    print("  by reply number:", r.groupby("reply").f26_blink_change.mean().round(1).to_dict(),
          "(later replies have a different baseline; see robustness_checks.txt)")

    print("\nN. Did people read the reply? One-reply chats closed quickly")
    one = t[t.n_replies == 1]
    print(f"  {int((one.chat_s < 10).sum())} of {len(one)} one-reply chats ended within 10 s; median first reply "
          f"{one.first_reply_words.median():.0f} words; switch rate in those quick closures "
          f"{one[one.chat_s < 10].switch.mean():.0%}")
    print("  usable measures (of 77 trials): reply gaze", int(t.f17_reply_dwell_pct.notna().sum()),
          "| blinks", int(t.f16_blink_chat_change.notna().sum()), "| pupil", int(t.f10_pupil_reply1_peak.notna().sum()),
          "| heart", int(t.f01_hr_reply1_change.notna().sum()))

(OUT / "insights_output.txt").write_text(log.getvalue(), encoding="utf-8")
print(log.getvalue())

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DARK, HI, NEU = "#2a78d6", "#eb6834", "#a8a69f"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 200})


def title(fig, text, sub=None):
    h = fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.12 / h, text, ha="left", va="top", fontsize=12.5, fontweight="semibold", color=INK)
    if sub:
        fig.text(0.01, 1 - 0.42 / h, sub, ha="left", va="top", color=INK2, fontsize=9.5)
    return 1 - (0.72 if sub else 0.45) / h


def centred(d, y):
    d = d[["participant", y, "grp"]].dropna()
    return d.assign(c=d[y] - d.groupby("participant")[y].transform("mean") + d[y].mean())


def boot_ci(v, n=2000):
    v = np.asarray(v)
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(n)], [2.5, 97.5])


fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
panels = [(axes[0], "f02_hr_reply1_dip", "HR dip after first reply (bpm)",
           t.assign(grp=np.where(~t.dark, "honest", np.where(t.unaware, "unaware", "aware"))),
           [("honest", "Honest", NEU), ("unaware", "Dark pattern,\nnot identified", DARK), ("aware", "Dark pattern,\nidentified", DARK)],
           "Heart: smaller orienting dip\neven when the tactic went unnamed"),
          (axes[1], "f10_pupil_reply1_peak", "Pupil peak dilation after first reply (mm)",
           t[t.condition.isin(["neutral", "sneaking"])].assign(grp=lambda d: np.where(d.condition == "neutral", "honest",
                                                                                     np.where(d.unaware, "unaware", "aware"))),
           [("honest", "Honest", NEU), ("unaware", "Sneaking,\nnot identified", DARK), ("aware", "Sneaking,\nidentified", DARK)],
           "Pupil: sneaking drew more dilation,\nthough 9 of 11 went unnamed")]
for ax, f, ylab, d, groups, ttl in panels:
    c = centred(d, f)
    for i, (g, lab, col) in enumerate(groups):
        v = c[c.grp == g].c
        if len(v) == 0:
            continue
        x = i + rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=16, color=col, alpha=0.35 if g != "aware" else 0.2, edgecolor="none", zorder=2)
        m = v.mean()
        lo, hi = boot_ci(v) if len(v) > 2 else (m, m)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=INK if g == "honest" else col, markersize=7,
                    capsize=0, linewidth=2, zorder=3, alpha=1 if g != "aware" else 0.45)
        ax.text(i, ax.get_ylim()[0] if False else m, f"  n={len(v)}", va="center", ha="left", fontsize=8.5, color=MUTED)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups], color=INK2)
    ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=10.5, color=INK, pad=8); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, len(groups) - 0.5)
top = title(fig, "The body registered manipulation that people did not identify",
            "Unidentified dark pattern vs honest: HR dip +3.0 bpm, d = 0.69, p = .030.  Unidentified sneaking vs honest: pupil +0.25 mm, d = 1.11, p = .012")
fig.text(0.01, 0.01, "Values centred on each participant's mean. Dots = trials; markers = mean with bootstrap 95% CI. "
         "'Identified' = named the correct tactic (faded: few trials).", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, top)); fig.savefig(FIG / "fig9_body_vs_awareness.png"); plt.close(fig)

order = ["neutral"] + [c for c in prof.drop("neutral").sort_values("switch_rate", ascending=False).index]
metrics = [("switch_rate", "Switched to pushed option", HI), ("any_pushback", "Argued back (sent a message)", DARK),
           ("named_correct", "Named the right tactic", NEU)]
fig, ax = plt.subplots(figsize=(10, 4.6))
w = 0.26
x = np.arange(len(order))
for j, (m, lab, col) in enumerate(metrics):
    vals = [prof.loc[c, m] * 100 if pd.notna(prof.loc[c, m]) else np.nan for c in order]
    ax.bar(x + (j - 1) * w, vals, width=w, color=col, edgecolor=SURF, linewidth=1.5, label=lab)
    for xi, v in zip(x + (j - 1) * w, vals):
        if v == 0:
            ax.text(xi, 1, "0", ha="center", va="bottom", fontsize=8.5, color=col if col != NEU else MUTED)
ax.set_xticks(x); ax.set_xticklabels([LABEL[c] + f"\n(n={int(prof.loc[c, 'trials'])})" for c in order], color=INK2, fontsize=9.5)
ax.set_ylabel("% of trials"); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=9.5)
top = title(fig, "Most tactics drew pushback; naming a tactic did not mean resisting it",
            "Any pushback: dark 62% vs honest 28% of trials (d = 0.87, p = .001). False urgency was named in 3 of 8 trials and still worked best")
fig.text(0.01, 0.01, "Tactic naming is not defined for the honest control.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, top)); fig.savefig(FIG / "fig10_tactic_profile.png"); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
for i, (dk, lab) in enumerate([(False, "Honest"), (True, "Dark pattern")]):
    for j, (pr, plab, col) in enumerate([(False, "Toward cheaper", NEU), (True, "Toward pricier", HI)]):
        rw = ups.loc[(dk, pr)]
        xx = i + (j - 0.5) * 0.38
        ax.bar(xx, rw.rate * 100, width=0.36, color=col, edgecolor=SURF, linewidth=1.5, label=plab if i == 0 else None)
        ax.text(xx, rw.rate * 100 + 1.2, f"{int(rw.switched)}/{int(rw.trials)}", ha="center", fontsize=9, color=INK2)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Honest", "Dark pattern"], color=INK2)
ax.set_ylabel("Switched to pushed option (%)"); ax.set_ylim(0, 50); ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", frameon=False, fontsize=9)
ax.set_title("Dark patterns worked mainly when upselling", fontsize=10.5, color=INK, pad=8)
ax = axes[1]
ax.bar(pos.index, pos.rate * 100, width=0.6, color=DARK, edgecolor=SURF, linewidth=1.5)
for k, rw in pos.iterrows():
    ax.text(k, rw.rate * 100 + 1.2, f"{int(rw.switched)}/{int(rw.trials)}", ha="center", fontsize=9, color=INK2)
ax.set_xticks(pos.index); ax.set_xticklabels([f"Decision {k}" for k in pos.index], color=INK2, fontsize=9.5)
ax.set_ylim(0, 50); ax.grid(axis="x", visible=False); ax.set_ylabel("Switched to pushed option (%)")
ax.set_title("Fewer switches later in the session", fontsize=10.5, color=INK, pad=8)
top = title(fig, "When dark patterns worked, and how resistance grew",
            "Dark-pattern pushes: pricier vs cheaper OR 7.7, p = .032.  Per later decision: OR 0.71, p = .003 (adjusted for condition and push direction)")
fig.text(0.01, 0.01, "GEE logistic models clustered by participant, 77 trials. The dark x direction interaction is not significant (p = .17); "
         "the trend is not monotonic.", color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, 0.04, 1, top)); fig.savefig(FIG / "fig11_upsell_and_session.png"); plt.close(fig)
print("figures written")
