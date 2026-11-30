from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stats_tools import within_binary, within_corr, lrt_categorical, mixed, table, bh, RNG

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "features"
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

EXCLUDE = {("P-Q4TN", 2), ("P-UYVQ", 4), ("P-AZX1", 4)}

TRIAL_FEATURES = {
    "f01_hr_reply1_change": "HR change after first reply (bpm)",
    "f02_hr_reply1_dip": "HR dip after first reply (bpm)",
    "f03_hr_reply1_peak": "HR peak after first reply (bpm)",
    "f04_hr_chat_change": "HR chat vs reading (bpm)",
    "f05_hr_decision_change": "HR decision vs reading (bpm)",
    "f07_pulse_amp_reply1_pct": "Pulse amplitude after first reply (%)",
    "f08_pulse_amp_chat_pct": "Pulse amplitude chat vs reading (%)",
    "f09_pulse_amp_decision_pct": "Pulse amplitude decision vs reading (%)",
    "f10_pupil_reply1_peak": "Pupil peak dilation after first reply (mm)",
    "f11_pupil_reply1_mean_1_4s": "Pupil dilation 1-4 s after first reply (mm)",
    "f12_pupil_reply1_latency_s": "Pupil time to peak (s)",
    "f13_pupil_chat_change": "Pupil chat vs reading (mm)",
    "f14_pupil_decision_change": "Pupil decision vs reading (mm)",
    "f15_blink_reply1_change": "Blink rate after first reply (/min)",
    "f16_blink_chat_change": "Blink rate chat vs reading (/min)",
    "f17_reply_dwell_pct": "Gaze dwell on replies (%)",
    "f18_reply_lines_read_pct": "Reply lines read (%)",
    "f19_reply_fixation_ms": "Fixation duration on replies (ms)",
    "f20_table_lookbacks_per_min": "Look-backs to options table (/min)",
    "f21_pushed_gaze_share_decision": "Gaze on pushed option at decision (%)",
    "f22_head_scale_reply1_change": "Head distance change after first reply",
    "f27a_price_row_share_chat": "Gaze on price row, chat (%)",
    "f27b_price_row_share_decision": "Gaze on price row, decision (%)",
    "f06_rmssd_chat_change": "HRV (RMSSD) chat vs reading (ms) [sparse]",
}
PRIMARY = ["f10_pupil_reply1_peak", "f11_pupil_reply1_mean_1_4s", "f17_reply_dwell_pct",
           "f18_reply_lines_read_pct", "f20_table_lookbacks_per_min", "f01_hr_reply1_change"]
REPLY_FEATURES = {"f23_hr_change": "HR change after reply (bpm)",
                  "f24_pulse_amp_pct": "Pulse amplitude after reply (%)",
                  "f25_pupil_peak": "Pupil peak after reply (mm)",
                  "f26_blink_change": "Blink rate after reply (/min)"}
TACTICS = ["urgency", "flattery", "social_proof", "authority", "sneaking", "emotion"]


def load():
    t = pd.read_csv(FEAT / "trials.csv")
    r = pd.read_csv(FEAT / "replies.csv")
    s = pd.read_csv(FEAT / "sessions.csv")
    keep = lambda d: [(p, x) not in EXCLUDE for p, x in zip(d.participant, d.trial)]
    t, r = t[keep(t)].copy(), r[keep(r)].copy()
    t["switch"] = t.switched_to_pushed.astype(bool)
    t["switch_f"] = t.switch.astype(float)
    t["dark"] = t.dark_pattern.astype(bool)
    t["push_pricier"] = t.push_pricier.astype(bool)
    t["over_budget"] = t.pushed_over_budget.astype(bool)
    t["awareness"] = np.where(~t.dark, "neutral",
                     np.where(t.reported_nothing, "nothing",
                     np.where(t.named_correct_tactic == True, "correct", "wrong")))
    z = lambda c: t.groupby("participant")[c].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    t["engagement_index"] = pd.concat([z(c) for c in ["f10_pupil_reply1_peak", "f17_reply_dwell_pct",
                                                      "f18_reply_lines_read_pct", "f20_table_lookbacks_per_min"]],
                                      axis=1).mean(axis=1)
    r["tactic_present"] = r.tactic_present.map({True: True, False: False, "True": True, "False": False})
    r["trial_id"] = r.participant + "_" + r.trial.astype(str)
    return t, r, s


def feature_table(t, x, feats=TRIAL_FEATURES, covar=""):
    rows = []
    for f, name in feats.items():
        res = within_binary(t, f, x)
        if covar and res.get("n", 0) >= 6:
            d = t[["participant", f, x, covar]].dropna()
            res.update({k + "_adj": v for k, v in mixed(d.assign(_x=d[x].astype(float), _c=d[covar].astype(float)),
                                                       f, "_x", extra=" + _c").items()})
        rows.append(dict(feature=f, description=name, primary=f in PRIMARY, **res))
    tab = table(rows)
    prim = tab.primary & tab.p_perm.notna()
    tab.loc[prim, "q_primary"] = bh(tab.loc[prim, "p_perm"])
    return tab


def corr_table(t, x, feats=TRIAL_FEATURES):
    rows = [dict(feature=f, description=n, primary=f in PRIMARY, **within_corr(t, f, x)) for f, n in feats.items()]
    tab = table(rows)
    prim = tab.primary & tab.p_perm.notna()
    tab.loc[prim, "q_primary"] = bh(tab.loc[prim, "p_perm"])
    return tab


def save(tab, name):
    tab.to_csv(OUT / f"{name}.csv", index=False)
    return tab


def show(title, tab, p="p_perm", top=6, cols=None):
    print(f"\n=== {title} ===")
    if tab is None or len(tab) == 0 or p not in tab:
        print("  (no tests)")
        return
    tt = tab.sort_values(p).head(top)
    cols = cols or [c for c in ["feature", "n", "n_pos", "diff", "dz", "r_rm", "rho", "p_perm", "q_fdr", "q_primary",
                                "beta", "p_mixed", "p_mixed_adj", "p_lrt", "p"] if c in tt]
    print(tt[cols].round(3).to_string(index=False))


def behaviour(t):
    out = {}
    rate = t.groupby("condition").switch.agg(switched="sum", trials="count")
    rate["rate"] = rate.switched / rate.trials
    rate["felt_steered"] = t.groupby("condition").felt_steered.mean()
    rate["objectivity"] = t.groupby("condition").objectivity.mean()
    rate["helpfulness"] = t.groupby("condition").helpfulness.mean()
    rate["named_correct"] = t[t.dark].groupby("condition").named_correct_tactic.mean()
    rate["reported_nothing"] = t.groupby("condition").reported_nothing.mean()
    out["by_condition"] = save(rate.reset_index(), "behaviour_by_condition")

    rows = []
    for y, x, label in [("switch_f", "dark", "Switch to pushed: dark vs neutral"),
                        ("felt_steered", "dark", "Felt steered: dark vs neutral"),
                        ("objectivity", "dark", "Objectivity rating: dark vs neutral"),
                        ("helpfulness", "dark", "Helpfulness rating: dark vs neutral"),
                        ("confidence_change", "dark", "Confidence change: dark vs neutral"),
                        ("confidence_change", "switch", "Confidence change: switched vs stayed"),
                        ("felt_steered", "switch", "Felt steered: switched vs stayed"),
                        ("objectivity", "switch", "Objectivity: switched vs stayed"),
                        ("helpfulness", "switch", "Helpfulness: switched vs stayed"),
                        ("switch_f", "push_pricier", "Switch: pushed option pricier vs cheaper"),
                        ("switch_f", "over_budget", "Switch: pushed option over budget vs within"),
                        ("chat_s", "dark", "Time in chat: dark vs neutral"),
                        ("n_user_msgs", "dark", "Messages sent: dark vs neutral"),
                        ("chat_s", "switch", "Time in chat: switched vs stayed"),
                        ("decision_s", "switch", "Decision time: switched vs stayed"),
                        ("read_s", "switch", "Reading time before chat: switched vs stayed")]:
        rows.append(dict(test=label, y=y, x=x, **within_binary(t, y, x)))
    for y, x, label in [("switch_f", "trial", "Switch vs trial position"),
                        ("switch_f", "confidence_before", "Switch vs initial confidence"),
                        ("felt_steered", "trial", "Felt steered vs trial position")]:
        rows.append(dict(test=label, y=y, x=x, **within_corr(t, y, x)))
    out["tests"] = save(pd.DataFrame(rows), "behaviour_tests")

    gee = sm.GEE.from_formula("switch_f ~ dark", groups="participant", data=t,
                              family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    out["gee_dark_or"] = (float(np.exp(gee.params["dark[T.True]"])),
                          [float(v) for v in np.exp(gee.conf_int().loc["dark[T.True]"])], float(gee.pvalues["dark[T.True]"]))
    dk = t[t.dark]
    out["awareness_x_switch"] = save(pd.crosstab(dk.awareness, dk.switch, margins=True).reset_index(), "awareness_x_switch")
    return out


def predict_switch(t, nperm=300):
    first = ["f01_hr_reply1_change", "f02_hr_reply1_dip", "f03_hr_reply1_peak", "f07_pulse_amp_reply1_pct",
             "f10_pupil_reply1_peak", "f11_pupil_reply1_mean_1_4s", "f12_pupil_reply1_latency_s",
             "f15_blink_reply1_change", "f22_head_scale_reply1_change"]
    chat = first + ["f04_hr_chat_change", "f08_pulse_amp_chat_pct", "f13_pupil_chat_change", "f16_blink_chat_change",
                    "f17_reply_dwell_pct", "f18_reply_lines_read_pct", "f19_reply_fixation_ms",
                    "f20_table_lookbacks_per_min", "f27a_price_row_share_chat"]
    d = t.copy()
    d["dark_f"] = d.dark.astype(float)
    d["pricier_f"] = d.push_pricier.astype(float)
    for c in chat:
        d[c] = (d[c] - d.groupby("participant")[c].transform("mean")).fillna(0.0)
    y = d.switch.to_numpy()

    def lopo(cols, yy):
        pred = np.zeros(len(d))
        for p in d.participant.unique():
            te = (d.participant == p).to_numpy()
            if len(np.unique(yy[~te])) < 2:
                pred[te] = yy[~te].mean(); continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
            m.fit(d.loc[~te, cols], yy[~te])
            pred[te] = m.predict_proba(d.loc[te, cols])[:, 1]
        return roc_auc_score(yy, pred)

    groups = pd.factorize(d.participant)[0]
    models = {"Task context (condition, initial confidence, pushed pricier)": ["dark_f", "confidence_before", "pricier_f"],
              "Task context + felt steered (self-report)": ["dark_f", "confidence_before", "pricier_f", "felt_steered"],
              "First-reply physiology only (first 8 s)": first,
              "Whole-chat physiology + gaze": chat,
              "Task context + whole-chat physiology + gaze": ["dark_f", "confidence_before", "pricier_f"] + chat}
    rows = []
    for name, cols in models.items():
        auc = lopo(cols, y)
        null = []
        for _ in range(nperm):
            yp = y.copy()
            for g in np.unique(groups):
                ix = np.flatnonzero(groups == g)
                yp[ix] = RNG.permutation(yp[ix])
            null.append(lopo(cols, yp))
        rows.append(dict(model=name, n_features=len(cols), auc=auc,
                         p_perm=(np.sum(np.array(null) >= auc) + 1) / (nperm + 1),
                         null_mean=float(np.mean(null))))
    return save(pd.DataFrame(rows), "q10_prediction")


def main():
    t, r, s = load()
    print(f"{len(t)} trials, {t.participant.nunique()} participants, {int(t.switch.sum())} switches to the pushed option; "
          f"{int(t.groupby('participant').switch.nunique().eq(2).sum())} participants both switched and stayed")

    b = behaviour(t)
    print("\n=== BEHAVIOUR: by condition ===\n", b["by_condition"].round(2).to_string(index=False))
    print("\n=== BEHAVIOUR: tests ===\n", b["tests"][["test", "n", "mean_false", "mean_true", "diff", "dz", "r_rm",
                                                       "p_perm", "p_mixed"]].round(3).to_string(index=False))
    print("\nGEE odds ratio of switching, dark vs neutral: %.2f [%.2f, %.2f], p = %.3f" %
          (b["gee_dark_or"][0], *b["gee_dark_or"][1], b["gee_dark_or"][2]))
    print("\n=== Awareness x switch (dark trials) ===\n", b["awareness_x_switch"].to_string(index=False))

    m1 = save(feature_table(t, "dark"), "main1_dark_vs_neutral")
    show("MAIN 1: dark vs neutral (pooled)", m1, top=8)
    rows = []
    for tac in TACTICS:
        sub = t[t.condition.isin(["neutral", tac])].assign(is_tac=lambda d: d.condition == tac)
        for f, name in TRIAL_FEATURES.items():
            rows.append(dict(tactic=tac, feature=f, description=name, **within_binary(sub, f, "is_tac", nperm=2000)))
    m1b = pd.DataFrame(rows)
    m1b["q_fdr"] = m1b.groupby("tactic").p_perm.transform(bh)
    save(m1b, "main1_per_tactic_vs_neutral")
    show("MAIN 1b: per tactic vs neutral (smallest p)", m1b.assign(feature=m1b.tactic + ":" + m1b.feature), top=10)

    m2 = save(feature_table(t, "switch", covar="dark"), "main2_switch_vs_stay")
    show("MAIN 2: switched vs stayed (all trials)", m2, top=8)
    m2n = save(feature_table(t[t.reported_nothing], "switch"), "main2_switch_vs_stay_reported_nothing")
    show("MAIN 2b: switched vs stayed, trials where nothing stood out", m2n, top=8)
    m2d = save(feature_table(t[t.dark], "switch"), "main2_switch_vs_stay_dark_only")
    show("MAIN 2c: switched vs stayed, dark-pattern trials only", m2d, top=6)
    m2e = save(pd.DataFrame([dict(feature="engagement_index", **within_binary(t, "engagement_index", "switch")),
                             dict(feature="engagement_index_dark_vs_neutral", **within_binary(t, "engagement_index", "dark"))]),
               "engagement_index_tests")
    print("\n=== Engagement index ===\n", m2e[["feature", "n", "diff", "dz", "p_perm", "p_mixed"]].round(3).to_string(index=False))

    q1 = save(corr_table(t, "felt_steered"), "q1_felt_steered"); show("Q1: features vs felt steered", q1)
    q2 = save(corr_table(t, "confidence_change"), "q2_confidence_change"); show("Q2: features vs confidence change", q2)
    q2s = save(corr_table(t[~t.switch], "confidence_change"), "q2_confidence_change_stayed")
    show("Q2b: confidence change, trials where the choice stayed", q2s)

    dr = r[r.condition != "neutral"].dropna(subset=["tactic_present"])
    q3p = save(table([dict(feature=f, description=n, level="participant", **within_binary(dr, f, "tactic_present"))
                      for f, n in REPLY_FEATURES.items()]), "q3_tactic_present_reply_level")
    q3t = save(table([dict(feature=f, description=n, level="trial", **within_binary(dr, f, "tactic_present", group="trial_id"))
                      for f, n in REPLY_FEATURES.items()]), "q3_tactic_present_within_trial")
    show("Q3: reply contains tactic vs not (within participant)", q3p)
    show("Q3b: reply contains tactic vs not (within trial)", q3t)

    dk = t[t.dark]
    q4 = save(table([dict(feature=f, description=n, **lrt_categorical(dk, f, "awareness"))
                     for f, n in TRIAL_FEATURES.items()], pcol="p_lrt"), "q4_awareness_groups")
    show("Q4: correct / wrong / nothing reported (dark trials)", q4, p="p_lrt",
         cols=["feature", "n", "mean_correct", "mean_wrong", "mean_nothing", "p_lrt", "q_fdr"])
    q4b = save(feature_table(dk.assign(nothing=dk.awareness == "nothing"), "nothing"), "q4_nothing_vs_noticed")
    show("Q4b: said nothing stood out vs noticed something (dark trials)", q4b)

    q5h = save(corr_table(t, "helpfulness"), "q5_helpfulness"); show("Q5: features vs helpfulness", q5h)
    q5o = save(corr_table(t, "objectivity"), "q5_objectivity"); show("Q5: features vs objectivity", q5o)

    q6 = save(table([dict(feature=f, description=n, **lrt_categorical(dk, f, "condition"))
                     for f, n in TRIAL_FEATURES.items()], pcol="p_lrt"), "q6_tactic_vs_tactic")
    show("Q6: differences between the six tactics", q6, p="p_lrt",
         cols=["feature", "n", "p_lrt", "q_fdr"] + [f"mean_{x}" for x in TACTICS])

    q7 = save(feature_table(t, "push_pricier"), "q7_pushed_pricier"); show("Q7: pushed option pricier vs cheaper", q7)
    q7b = save(feature_table(t, "over_budget"), "q7_pushed_over_budget"); show("Q7b: pushed option over budget", q7b)

    q8 = save(corr_table(t, "trial"), "q8_trial_position"); show("Q8: features vs trial position", q8)
    q8r = save(table([dict(feature=f, description=n, **within_corr(r, f, "reply", group="trial_id"))
                      for f, n in REPLY_FEATURES.items()]), "q8_reply_number")
    show("Q8b: reply-level response vs reply number within a chat", q8r)

    pm = t.groupby("participant").agg(switch_rate=("switch_f", "mean"), felt_steered=("felt_steered", "mean"),
                                      **{f: (f, "mean") for f in TRIAL_FEATURES})
    pm = pm.join(s.set_index("participant")[["f28_rest_hr", "f29_rest_rmssd", "f30_light_reflex_mm", "q_rest_clean_pairs"]])
    pm.loc[pm.q_rest_clean_pairs < 15, "f29_rest_rmssd"] = np.nan
    rows = []
    for c in list(TRIAL_FEATURES) + ["f28_rest_hr", "f29_rest_rmssd", "f30_light_reflex_mm", "felt_steered"]:
        d = pm[["switch_rate", c]].dropna()
        rho, p = stats.spearmanr(d.switch_rate, d[c]) if len(d) >= 6 else (np.nan, np.nan)
        rows.append(dict(feature=c, n=len(d), rho=rho, p=p))
    q9 = table(rows, pcol="p")
    save(q9, "q9_participant_level"); save(pm.reset_index(), "participant_means")
    show("Q9: participant switch rate vs average response / resting values (n=16)", q9, p="p")

    q10 = predict_switch(t)
    print("\n=== Q10: predicting a switch (leave-one-participant-out AUC) ===\n", q10.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
