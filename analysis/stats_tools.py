import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(20261130)
NPERM = 5000


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def _within_perm_index(groups, nperm):
    n = len(groups)
    order = np.argsort(groups[None, :] * 2.0 + RNG.random((nperm, n)), axis=1)
    base = np.argsort(groups, kind="stable")
    idx = np.empty((nperm, n), dtype=int)
    idx[:, base] = order
    return idx


def within_binary(df, y, x, group="participant", nperm=NPERM):
    d = df[[group, y, x]].dropna()
    d = d[d[x].isin([True, False, 0, 1])]
    if len(d) < 6 or d[x].nunique() < 2:
        return dict(n=len(d))
    xv = d[x].astype(bool).to_numpy()
    yc = (d[y] - d.groupby(group)[y].transform("mean")).to_numpy()
    groups = pd.factorize(d[group])[0]
    informative = d.groupby(group)[x].nunique().eq(2).sum()
    obs = yc[xv].mean() - yc[~xv].mean()
    idx = _within_perm_index(groups, nperm)
    xp = xv[idx]
    null = (np.where(xp, yc, 0).sum(1) / xp.sum(1)) - (np.where(~xp, yc, 0).sum(1) / (~xp).sum(1))
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (nperm + 1)
    sd = yc.std(ddof=1)
    out = dict(n=len(d), n_pos=int(xv.sum()), groups_informative=int(informative),
               mean_false=float(d.loc[~xv, y].mean()), mean_true=float(d.loc[xv, y].mean()),
               diff=float(obs), dz=float(obs / sd) if sd > 0 else np.nan, p_perm=float(p))
    out.update(mixed(d.assign(_x=xv.astype(float)), y, "_x", group))
    return out


def mixed(d, y, x, group="participant", extra=""):
    try:
        m = smf.mixedlm(f"Q('{y}') ~ {x}{extra}", d, groups=d[group]).fit(reml=True)
        return dict(beta=float(m.params[x]), se=float(m.bse[x]), p_mixed=float(m.pvalues[x]))
    except Exception:
        return dict(beta=np.nan, se=np.nan, p_mixed=np.nan)


def within_corr(df, y, x, group="participant", nperm=NPERM):
    d = df[[group, y, x]].dropna()
    d = d[d.groupby(group)[x].transform("size") >= 2]
    if len(d) < 8:
        return dict(n=len(d))
    yc = (d[y] - d.groupby(group)[y].transform("mean")).to_numpy()
    xc = (d[x] - d.groupby(group)[x].transform("mean")).to_numpy()
    if np.std(xc) == 0 or np.std(yc) == 0:
        return dict(n=len(d))
    r = np.corrcoef(xc, yc)[0, 1]
    rho = stats.spearmanr(xc, yc).correlation
    groups = pd.factorize(d[group])[0]
    idx = _within_perm_index(groups, nperm)
    xp = xc[idx]
    xp = xp - xp.mean(1, keepdims=True)
    null = (xp * (yc - yc.mean())).sum(1) / (np.sqrt((xp ** 2).sum(1)) * np.sqrt(((yc - yc.mean()) ** 2).sum()))
    p = (np.sum(np.abs(null) >= abs(r) - 1e-12) + 1) / (nperm + 1)
    out = dict(n=len(d), r_rm=float(r), rho_within=float(rho), p_perm=float(p))
    out.update(mixed(d, y, x, group))
    return out


def lrt_categorical(df, y, cat, group="participant"):
    d = df[[group, y, cat]].dropna()
    if len(d) < 10 or d[cat].nunique() < 2:
        return dict(n=len(d))
    try:
        m1 = smf.mixedlm(f"Q('{y}') ~ C({cat})", d, groups=d[group]).fit(reml=False)
        m0 = smf.mixedlm(f"Q('{y}') ~ 1", d, groups=d[group]).fit(reml=False)
        lr = 2 * (m1.llf - m0.llf)
        k = d[cat].nunique() - 1
        return dict(n=len(d), levels=int(k + 1), lr=float(lr), df=int(k), p_lrt=float(stats.chi2.sf(lr, k)),
                    **{f"mean_{lvl}": float(v) for lvl, v in d.groupby(cat)[y].mean().items()})
    except Exception:
        return dict(n=len(d))


def table(rows, pcol="p_perm", qcol="q_fdr"):
    t = pd.DataFrame(rows)
    if pcol in t:
        t[qcol] = bh(t[pcol])
    return t
