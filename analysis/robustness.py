from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from stats_tools import within_binary, within_corr
from run_analysis import load, OUT

t, r, s = load()


def loo(df, fn, label):
    rows = []
    for p in sorted(df.participant.unique()):
        res = fn(df[df.participant != p])
        rows.append(dict(left_out=p, **res))
    d = pd.DataFrame(rows)
    eff = "dz" if "dz" in d else "r_rm" if "r_rm" in d else "rho"
    print(f"  {label}: {eff} {d[eff].min():+.2f} to {d[eff].max():+.2f}; p {d.p.min():.3f} to {d.p.max():.3f}; "
          f"p<.05 in {int((d.p < .05).sum())}/{len(d)} leave-one-out runs")
    return d


wb = lambda y, x, sub=None: (lambda d: {"dz": within_binary(d if sub is None else d[sub(d)], y, x, nperm=2000).get("dz"),
                                        "p": within_binary(d if sub is None else d[sub(d)], y, x, nperm=2000).get("p_perm")})
out = []

print("1. Dark patterns reduce switching")
dd = t.assign(dark_f=t.dark.astype(float), pricier_f=t.push_pricier.astype(float))
for form in ["switch_f ~ dark_f", "switch_f ~ dark_f + pricier_f", "switch_f ~ dark_f + pricier_f + trial"]:
    g = sm.GEE.from_formula(form, groups="participant", data=dd, family=sm.families.Binomial(),
                            cov_struct=sm.cov_struct.Exchangeable()).fit()
    print(f"  GEE {form:42s} OR {np.exp(g.params['dark_f']):.2f} [{np.exp(g.conf_int().loc['dark_f', 0]):.2f}, "
          f"{np.exp(g.conf_int().loc['dark_f', 1]):.2f}], p = {g.pvalues['dark_f']:.3f}")
ex_urg = dd[dd.condition != "urgency"]
g = sm.GEE.from_formula("switch_f ~ dark_f", groups="participant", data=ex_urg, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable()).fit()
print(f"  without urgency trials: switch {ex_urg[ex_urg.dark].switch.mean():.2f} vs {ex_urg[~ex_urg.dark].switch.mean():.2f}, "
      f"OR {np.exp(g.params['dark_f']):.2f}, p = {g.pvalues['dark_f']:.3f}")
per_p = t.groupby(["participant", "dark"]).switch.mean().unstack()
both = per_p.dropna()
print(f"  participants with higher switch rate under neutral / dark / equal: "
      f"{int((both[False] > both[True]).sum())} / {int((both[True] > both[False]).sum())} / {int((both[True] == both[False]).sum())}"
      f"  (sign test p = {stats.binomtest(int((both[False] > both[True]).sum()), int((both[False] != both[True]).sum())).pvalue:.3f})")
loo(t, lambda d: {"dz": within_binary(d, "switch_f", "dark", nperm=2000)["dz"],
                  "p": within_binary(d, "switch_f", "dark", nperm=2000)["p_perm"]}, "within-person switch, dark vs neutral")
print("  more pushback in dark chats (messages sent):")
loo(t, lambda d: {"dz": within_binary(d, "n_user_msgs", "dark", nperm=2000)["dz"],
                  "p": within_binary(d, "n_user_msgs", "dark", nperm=2000)["p_perm"]}, "messages sent, dark vs neutral")
g = sm.GEE.from_formula("switch_f ~ dark_f + n_user_msgs", groups="participant", data=dd, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable()).fit()
print(f"  controlling for messages sent: dark OR {np.exp(g.params['dark_f']):.2f} (p = {g.pvalues['dark_f']:.3f}); "
      f"each message OR {np.exp(g.params['n_user_msgs']):.2f} (p = {g.pvalues['n_user_msgs']:.3f})")

print("\n2. Heart response to the first reply, dark vs neutral")
for f in ["f02_hr_reply1_dip", "f03_hr_reply1_peak", "f01_hr_reply1_change"]:
    loo(t, lambda d, f=f: {"dz": within_binary(d, f, "dark", nperm=2000)["dz"],
                           "p": within_binary(d, f, "dark", nperm=2000)["p_perm"]}, f)
cov = t.assign(has_hr=t.f01_hr_reply1_change.notna()).groupby("dark").has_hr.mean()
print(f"  HR available for first reply: neutral {cov[False]:.0%}, dark {cov[True]:.0%} (missing = < 3 clean beats or short window)")
q = t.dropna(subset=["f02_hr_reply1_dip"])
print(f"  clean-beat share in those trials: neutral {q[~q.dark].q_clean_beats_trial.mean():.2f}, dark {q[q.dark].q_clean_beats_trial.mean():.2f}")
r1 = within_binary(t[t.q_clean_beats_trial >= 0.7], "f02_hr_reply1_dip", "dark", nperm=3000)
print(f"  only trials with >= 70% clean beats: dip diff {r1['diff']:+.2f} bpm, dz {r1['dz']:+.2f}, p = {r1['p_perm']:.3f} (n={r1['n']})")

print("\n3. Sneaking -> larger pupil dilation")
sub = t[t.condition.isin(["neutral", "sneaking"])].assign(is_s=lambda d: d.condition == "sneaking")
for f in ["f10_pupil_reply1_peak", "f11_pupil_reply1_mean_1_4s"]:
    loo(sub, lambda d, f=f: {"dz": within_binary(d, f, "is_s", nperm=2000)["dz"],
                             "p": within_binary(d, f, "is_s", nperm=2000)["p_perm"]}, f)
print(f"  sneaking trials come from {sub[sub.is_s].participant.nunique()} participants")
w = sub.groupby(["participant", "is_s"]).f10_pupil_reply1_peak.mean().unstack().dropna()
print(f"  per participant, sneaking > neutral pupil peak in {int((w[True] > w[False]).sum())}/{len(w)}")
print(f"  first-reply words: sneaking {sub[sub.is_s].first_reply_words.mean():.0f}, neutral {sub[~sub.is_s].first_reply_words.mean():.0f}")

print("\n4. Switched vs stayed: earlier pupil finding (first 8 participants) vs the 8 new")
orig = {"P-TX87", "P-7QB5", "P-IK33", "P-Q4TN", "P-UYVQ", "P-Q0JD", "P-7C1N", "P-QWP1"}
for f in ["f10_pupil_reply1_peak", "f11_pupil_reply1_mean_1_4s", "f16_blink_chat_change"]:
    for name, g in [("first 8", t[t.participant.isin(orig)]), ("new 8", t[~t.participant.isin(orig)]), ("all 16", t)]:
        res = within_binary(g, f, "switch", nperm=3000)
        print(f"  {f:28s} {name:7s} switches {res.get('n_pos')}, dz {res.get('dz', np.nan):+.2f}, p = {res.get('p_perm', np.nan):.3f}")

print("\n5. Participant-level: switch rate vs HR rise at decision and pupil peak (n=16)")
pm = pd.read_csv(OUT / "participant_means.csv")
for c in ["f05_hr_decision_change", "f10_pupil_reply1_peak"]:
    rows = []
    for p in pm.participant:
        d = pm[pm.participant != p][["switch_rate", c]].dropna()
        rows.append(stats.spearmanr(d.switch_rate, d[c]))
    rho = [x.correlation for x in rows]; ps = [x.pvalue for x in rows]
    print(f"  {c}: rho {min(rho):.2f} to {max(rho):.2f} leaving one out; p < .05 in {sum(p < .05 for p in ps)}/16")
    print(f"     Pearson r = {stats.pearsonr(pm.dropna(subset=[c]).switch_rate, pm.dropna(subset=[c])[c])[0]:.2f}; "
          f"switch rates present: {sorted(pm.switch_rate.round(2).unique())}")

print("\n6. Blink response weakens with later replies (Q8b): baseline check")
rr = r.dropna(subset=["f26_blink_change"])
print("  mean blink change by reply number:", rr.groupby("reply").f26_blink_change.agg(["mean", "count"]).round(1).to_dict("index"))
print("  (reply 1's baseline is the fixation/blank screen; later baselines are the reading/typing period, which has")
print("   fewer blinks -> part of this trend is a baseline difference, not habituation)")

print("\n7. Over-budget push -> less reading of replies")
loo(t, lambda d: {"dz": within_binary(d, "f17_reply_dwell_pct", "over_budget", nperm=2000)["dz"],
                  "p": within_binary(d, "f17_reply_dwell_pct", "over_budget", nperm=2000)["p_perm"]}, "reply dwell, over budget")
r2 = within_binary(t[t.dark], "f17_reply_dwell_pct", "over_budget", nperm=3000)
r3 = within_binary(t[~t.dark], "f17_reply_dwell_pct", "over_budget", nperm=3000)
print(f"  dark trials only dz {r2['dz']:+.2f} p {r2['p_perm']:.3f};  neutral only dz {r3['dz']:+.2f} p {r3['p_perm']:.3f}")
