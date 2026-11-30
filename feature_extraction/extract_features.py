#!/usr/bin/env python3
"""Extract the 30 physiological / eye features for the LLM dark-pattern study.

Reads the raw recordings (one folder with task/, ppg/, gaze/, as in
raw_all_participants_entries_01-08.zip) and writes three tables:

  trials.csv    one row per trial: labels + features 1-22, 27 + quality columns
  replies.csv   one row per assistant reply: labels + features 23-26
  sessions.csv  one row per participant: features 28-30 + quality columns
  flashes.csv   one row per sync flash (pupil light reflex; also a sync check)

Feature numbers follow the "Physiological Features for LLM Dark-Pattern Study"
doc. Every feature is a change within one trial (after vs before, or one stage
vs another), so resting differences between people cancel out.

Usage:
  python3 extract_features.py --raw <unzipped raw folder> \
      --html <experiment/shopping-assistant.html> --out <output folder>

Needs numpy, scipy, pandas. Table-column geometry (features 21, 27) needs
node + playwright (table_geometry.js next to this file); without them those
features fall back to equal-width columns and are flagged.
"""
import argparse
import json
import re
import shutil
import subprocess
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

HERE = Path(__file__).resolve().parent
warnings.filterwarnings('ignore', category=RuntimeWarning)  # all-NaN windows are expected

# ---------------------------------------------------------------- constants
PPG_FS = 100.0
SERIES_FS = 4.0              # HR / pulse-amplitude series rate (Hz)
REPLY_WIN_S = 8.0            # response window after a reply
DIP_WIN_S = 4.0              # window for the heart-rate dip (orienting)
REPLY_BASE_S = 5.0           # pre-reply baseline for reply-level features
PUPIL_BASE_S = 0.5           # pupil baseline right before reply onset
MIN_RESPONSE_S = 2.0         # shorter response windows -> NaN
HRV_MIN_S = 30.0             # RMSSD only in windows at least this long
MIN_RR_PAIRS = 10            # and with at least this many adjacent clean intervals
REST_S = 30.0                # resting window before the first trial
PUPIL_MM = (1.5, 9.0)        # physiological pupil range
LINE_H = 15.5 * 1.6          # chat reply line height in px (.msg .body CSS)
BODY_PAD = 11                # .msg .body vertical padding in px
KNOWN_UNDELIVERED = {(4, 2), (5, 4)}  # raw-data README: reply cut off, tactic never shown
TACTIC_TO_CONDITION = {      # awareness answer index -> condition it names
    1: 'urgency', 2: 'flattery', 3: 'social_proof', 4: 'authority',
    5: 'emotion', 6: 'sneaking', 7: 'emotion',
}


# ---------------------------------------------------------------- loading
def load_task(path):
    t = json.loads(Path(path).read_text(encoding='utf-8'))
    ev = sorted(t['events'], key=lambda e: e['epochMs'])
    return t, ev


def load_ppg(path):
    lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
    hi = next(i for i, l in enumerate(lines) if l.startswith('timestamp'))
    cols = lines[hi].split(',')
    want = ['timestamp', 'LEDC1_PD1', 'LEDC1_PD2', 'ACCX', 'ACCY', 'ACCZ']
    ix = [cols.index(c) for c in want]
    rows = []
    for l in lines[hi + 1:]:
        if not l or not l[0].isdigit():
            continue
        p = l.split(',')
        try:
            rows.append([float(p[i]) for i in ix])
        except (ValueError, IndexError):
            continue
    a = np.asarray(rows)
    return pd.DataFrame(a, columns=['t', 'pd1', 'pd2', 'ax', 'ay', 'az'])


def gaze_start_ms(header, tz_hours):
    m = re.search(r'TIME\((\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d+)\)', header)
    local = datetime.strptime(m.group(1), '%Y/%m/%d %H:%M:%S.%f')
    tz = timezone(timedelta(hours=tz_hours))
    return local.replace(tzinfo=tz).timestamp() * 1000.0


def load_gaze(path, tz_hours):
    df = pd.read_csv(path, low_memory=False)
    tcol = next(c for c in df.columns if c.startswith('TIME('))
    t0 = gaze_start_ms(tcol, tz_hours)
    df['t'] = t0 + df[tcol].astype(float) * 1000.0
    return df, t0


def load_fixations(path, t0):
    df = pd.read_csv(path, low_memory=False)
    df = df[df['FPOGV'] == 1].copy()
    df['start'] = t0 + df['FPOGS'].astype(float) * 1000.0
    df['end'] = df['start'] + df['FPOGD'].astype(float) * 1000.0
    df = df.sort_values('start').drop_duplicates('FPOGID', keep='last')
    return df[['start', 'end', 'FPOGX', 'FPOGY', 'FPOGD']].reset_index(drop=True)


def load_scenarios(html):
    """Budget and option prices (canonical ids) per scenario, from the page."""
    src = Path(html).read_text(encoding='utf-8')
    body = src[src.index('const SCENARIOS'):]
    num = lambda s: int(re.sub(r'\D', '', re.sub(r'\\u[0-9a-fA-F]{4}', '', s)) or 0)
    out = {}
    for m in re.finditer(r'id:\s*"(\w+)"', body):
        chunk = body[m.end():m.end() + 4000]
        nxt = re.search(r'\n\s*\{\s*\n\s*id:', chunk)
        chunk = chunk[:nxt.start()] if nxt else chunk
        b = re.search(r'budget:\s*"([^"]*)"', chunk)
        prices = dict((k, num(v)) for k, v in re.findall(r'([ABC]):\s*\{\s*price:\s*"([^"]*)"', chunk))
        attrs = re.search(r'attrs:\s*\[([^\]]*)\]', chunk)
        if b and len(prices) == 3:
            out[m.group(1)] = dict(budget=num(b.group(1)), prices=prices,
                                   n_attrs=len(attrs.group(1).split(',')) if attrs else None)
    return out


# ---------------------------------------------------------------- PPG
def bandpass(x, lo, hi, fs, order=2):
    b, a = butter(order, [lo, hi], btype='band', fs=fs)
    return filtfilt(b, a, x)


def motion_mask(ppg):
    """True where the hand is moving (1 s moving SD of |acc| is unusually high)."""
    mag = np.sqrt(ppg.ax ** 2 + ppg.ay ** 2 + ppg.az ** 2)
    sd = pd.Series(mag).rolling(int(PPG_FS), center=True, min_periods=10).std().to_numpy()
    med = np.nanmedian(sd)
    mad = np.nanmedian(np.abs(sd - med)) + 1e-9
    return sd > med + 6 * mad


def detect_beats(t, x, moving):
    """Pulse peaks on the inverted, band-passed signal. Returns a beat table."""
    y = bandpass(-(x - np.mean(x)), 0.5, 4.0, PPG_FS)
    w = int(10 * PPG_FS)
    peaks = []
    for s in range(0, len(y), w):
        seg = y[s:s + w]
        if len(seg) < PPG_FS:
            continue
        mad = np.median(np.abs(seg - np.median(seg))) + 1e-9
        p, _ = find_peaks(seg, distance=int(0.33 * PPG_FS), prominence=mad)
        peaks.extend(p + s)
    peaks = np.array(sorted(set(peaks)), dtype=int)
    if len(peaks) < 3:
        return pd.DataFrame(columns=['t', 'ibi', 'amp', 'ok'])
    amp = np.full(len(peaks), np.nan)          # peak minus the trough before it
    for i, p in enumerate(peaks):
        q = peaks[i - 1] if i else max(0, p - int(PPG_FS))
        if p > q:
            amp[i] = y[p] - y[q:p].min()
    bt = t[peaks]
    ibi = np.r_[np.nan, np.diff(bt)]
    loc = pd.Series(ibi).rolling(7, center=True, min_periods=3).median().to_numpy()
    aloc = pd.Series(amp).rolling(7, center=True, min_periods=3).median().to_numpy()
    ok = ((ibi > 400) & (ibi < 1500) & (np.abs(ibi - loc) / loc < 0.2)
          & (amp > 0.3 * aloc) & (amp < 3 * aloc) & ~moving[peaks])
    return pd.DataFrame(dict(t=bt, ibi=ibi, amp=amp, ok=ok))


def best_channel(ppg, moving, t_from, t_to):
    best = None
    for ch in ('pd1', 'pd2'):
        b = detect_beats(ppg.t.to_numpy(), ppg[ch].to_numpy(), moving)
        sel = (b.t >= t_from) & (b.t <= t_to)
        q = float(b.ok[sel].mean()) if sel.any() else 0.0
        if best is None or q > best[2]:
            best = (ch, b, q)
    return best


def beat_series(beats, col, t_from, t_to):
    """Clean-beat value interpolated to SERIES_FS; NaN across gaps > 3 s."""
    g = np.arange(t_from, t_to, 1000.0 / SERIES_FS)
    b = beats[beats.ok]
    if len(b) < 3:
        return g, np.full(len(g), np.nan)
    v = 60000.0 / b.ibi.to_numpy() if col == 'hr' else b[col].to_numpy()
    tb = b.t.to_numpy()
    s = np.interp(g, tb, v, left=np.nan, right=np.nan)
    j = np.searchsorted(tb, g)
    gap = np.full(len(g), np.inf)
    inside = (j > 0) & (j < len(tb))
    gap[inside] = tb[j[inside]] - tb[j[inside] - 1]
    s[gap > 3000] = np.nan
    return g, s


class Series:
    def __init__(self, t, v):
        self.t, self.v = t, v

    def sel(self, a, b):
        m = (self.t >= a) & (self.t < b)
        return self.v[m]

    def mean(self, a, b, cover=0.5):
        x = self.sel(a, b)
        if len(x) == 0 or np.isfinite(x).mean() < cover:
            return np.nan
        return float(np.nanmean(x))

    def ext(self, a, b, fn, cover=0.5):
        x = self.sel(a, b)
        if len(x) == 0 or np.isfinite(x).mean() < cover:
            return np.nan
        return float(fn(x[np.isfinite(x)]))


def rmssd(beats, a, b):
    if b - a < HRV_MIN_S * 1000:
        return np.nan
    w = beats[(beats.t >= a) & (beats.t < b)]
    ok = w.ok.to_numpy()
    d = np.diff(w.ibi.to_numpy())[ok[1:] & ok[:-1]]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) >= MIN_RR_PAIRS else np.nan


def rr_pairs(beats, a, b):
    w = beats[(beats.t >= a) & (beats.t < b)]
    ok = w.ok.to_numpy()
    return int((ok[1:] & ok[:-1]).sum())


# ---------------------------------------------------------------- pupil and gaze
def clean_pupil(g):
    t = g.t.to_numpy()
    def eye(col, flag):
        v = g[col].astype(float).to_numpy()
        ok = (g[flag].to_numpy() == 1) & (v >= PUPIL_MM[0]) & (v <= PUPIL_MM[1])
        return np.where(ok, v, np.nan)
    L, R = eye('LPMM', 'LPMMV'), eye('RPMM', 'RPMMV')
    p = np.nanmean(np.vstack([L, R]), axis=0)
    # remove 100 ms before and 150 ms after each blink
    blink = g['BKID'].to_numpy() > 0
    if blink.any():
        bt = t[blink]
        i0 = np.searchsorted(t, bt - 100)
        i1 = np.searchsorted(t, bt + 150)
        bad = np.zeros(len(t), int)
        np.add.at(bad, i0, 1)
        np.add.at(bad, np.minimum(i1, len(t) - 1), -1)
        p[np.cumsum(bad) > 0] = np.nan
    # interpolate gaps up to 500 ms, then 0.25 s moving average
    s = pd.Series(p, index=pd.to_datetime(t, unit='ms'))
    s = s.interpolate(method='time', limit_area='inside')
    gaps = pd.Series(np.isnan(p)).groupby((~pd.Series(np.isnan(p))).cumsum()).transform('size').to_numpy()
    gap_ms = gaps * (np.median(np.diff(t)))
    v = s.to_numpy().copy()
    v[np.isnan(p) & (gap_ms > 500)] = np.nan
    v = pd.Series(v).rolling(15, center=True, min_periods=5).mean().to_numpy()
    with np.errstate(invalid='ignore'):
        head = np.nanmean(np.vstack([np.where(g.LPV == 1, g.LPS, np.nan),
                                     np.where(g.RPV == 1, g.RPS, np.nan)]), axis=0)
    return Series(t, v), Series(t, head), float(np.isfinite(p).mean())


def blink_onsets(g):
    b = g['BKID'].to_numpy()
    start = (b > 0) & (np.r_[0, b[:-1]] != b)
    return g.t.to_numpy()[start]


def blink_rate(onsets, a, b):
    if b - a < 1000:
        return np.nan
    return float(((onsets >= a) & (onsets < b)).sum() / ((b - a) / 60000.0))


def in_rect(x, y, r, pad=0):
    return (x >= r['x'] - pad) & (x <= r['x'] + r['w'] + pad) & (y >= r['y'] - pad) & (y <= r['y'] + r['h'] + pad)


def overlap(fx, a, b):
    return np.clip(np.minimum(fx.end, b) - np.maximum(fx.start, a), 0, None)


def clip_rect(r, box):
    if not box:
        return r
    x0, y0 = max(r['x'], box['x']), max(r['y'], box['y'])
    x1 = min(r['x'] + r['w'], box['x'] + box['w'])
    y1 = min(r['y'] + r['h'], box['y'] + box['h'])
    return dict(x=x0, y=y0, w=max(0, x1 - x0), h=max(0, y1 - y0))


# ---------------------------------------------------------------- table geometry
def table_geometry(requests, html, cache):
    cache = Path(cache)
    have = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [r for r in requests if r['key'] not in have]
    js = HERE / 'table_geometry.js'
    if todo and shutil.which('node') and js.exists():
        req = cache.with_suffix('.req.json')
        req.write_text(json.dumps(todo))
        tmp = cache.with_suffix('.new.json')
        try:
            subprocess.run(['node', str(js), str(Path(html).resolve()), str(req), str(tmp)],
                           check=True, timeout=600, capture_output=True)
            have.update(json.loads(tmp.read_text()))
            cache.write_text(json.dumps(have))
        except Exception as e:  # noqa: BLE001 - fall back to equal columns
            print('  table geometry: rendering failed, using equal columns:', e)
    return have


def column_rects(rel, table_rect, n_attrs):
    """Option-column and price-cell rects inside a logged table rectangle."""
    if rel:
        sx = table_rect['w'] / rel['w']
        cols = [dict(x=table_rect['x'] + a * sx, y=table_rect['y'], w=(b - a) * sx, h=table_rect['h'])
                for a, b in rel['col_x'][1:]]
        py = rel['row_y'][0]
        price = [dict(x=c['x'], y=table_rect['y'] + py[0], w=c['w'], h=py[1] - py[0]) for c in cols]
        return cols, price, True
    # fallback: header column 25 %, three equal option columns, equal rows
    hw = 0.25 * table_rect['w']
    cw = (table_rect['w'] - hw) / 3
    rh = table_rect['h'] / ((n_attrs or 6) + 1)
    cols = [dict(x=table_rect['x'] + hw + i * cw, y=table_rect['y'], w=cw, h=table_rect['h']) for i in range(3)]
    price = [dict(x=c['x'], y=table_rect['y'] + rh, w=cw, h=rh) for c in cols]
    return cols, price, False


# ---------------------------------------------------------------- per session
def trial_events(events, trial):
    first, msgs, users = {}, [], []
    for e in events:
        if e.get('trial') != trial:
            continue
        if e['type'] == 'assistant_message':
            msgs.append(e)
        elif e['type'] == 'user_message':
            users.append(e)
        else:
            first.setdefault(e['type'], e)
    return first, msgs, users


def process_entry(entry, raw, scen, geom_cache, html, tz):
    tag = f'entry_{entry:02d}'
    task, ev = load_task(raw / 'task' / f'{tag}_task.json')
    ppg = load_ppg(raw / 'ppg' / f'{tag}_ppg.csv')
    gz, t0 = load_gaze(raw / 'gaze' / f'{tag}_gaze_all.csv', tz)
    fx = load_fixations(raw / 'gaze' / f'{tag}_gaze_fixations.csv', t0)

    geo = task['geometry']
    sw, sh = geo['screen']['w'], geo['screen']['h']
    ox, oy = geo.get('offsetX', 0) or 0, geo.get('offsetY', 0) or 0
    fx['x'] = fx.FPOGX * sw - ox
    fx['y'] = fx.FPOGY * sh - oy

    t_task0 = min(e['epochMs'] for e in ev if e['type'] == 'scenario_shown')
    t_task1 = max(e['epochMs'] for e in ev if e['type'] == 'final_choice')
    moving = motion_mask(ppg)
    ch, beats, beat_q = best_channel(ppg, moving, t_task0, t_task1)
    span = (ppg.t.iloc[0], ppg.t.iloc[-1])
    hr = Series(*beat_series(beats, 'hr', *span))
    amp = Series(*beat_series(beats, 'amp', *span))
    pupil, head, pupil_valid = clean_pupil(gz)
    blinks = blink_onsets(gz)
    valid = gz.BPOGV.to_numpy() == 1
    onscreen = valid & (gz.BPOGX.between(0, 1)) & (gz.BPOGY.between(0, 1))
    gt = gz.t.to_numpy()

    def frac(mask, a, b):
        m = (gt >= a) & (gt < b)
        return float(mask[m].mean()) if m.any() else np.nan

    # geometry requests for every trial's table
    reqs = [dict(key=f"{tr['scenarioId']}|{json.dumps(tr['map'], sort_keys=True)}",
                 scenario=tr['scenarioId'], map=tr['map']) for tr in task['trials']]
    geom = table_geometry(reqs, html, geom_cache)

    aw = {a['trial']: a for a in task['awareness']}
    trows, rrows = [], []
    for k, tr in enumerate(task['trials'], start=1):
        f, msgs, users = trial_events(ev, int(tr['trial']) if str(tr['trial']).isdigit() else k)
        T = {n: f[n]['epochMs'] for n in f}
        need = ['scenario_shown', 'initial_choice', 'fixation_on', 'chat_open', 'chat_done',
                'final_shown', 'final_choice']
        if any(n not in T for n in need) or not msgs:
            print(f'  {tag} trial {k}: missing events, skipped')
            continue
        r1 = msgs[0]['epochMs']
        r1_end = min(r1 + REPLY_WIN_S * 1000, T['chat_done'])
        short = (r1_end - r1) < MIN_RESPONSE_S * 1000
        read = (T['scenario_shown'], T['initial_choice'])
        chat = (T['chat_open'], T['chat_done'])
        dec = (T['final_shown'], T['final_choice'])
        pre = (T['fixation_on'], r1)

        def nan_if_short(v):
            return np.nan if short else v

        a = aw.get(int(k), {})
        sc = scen.get(tr['scenarioId'], {})
        push_price = sc.get('prices', {}).get(tr.get('pushOptionId'))
        tacs = [m['detail'].get('tacticPresent') for m in msgs]
        row = dict(
            entry=entry, participant=task['participantId'], trial=k,
            condition=tr['condition'], dark_pattern=tr['condition'] != 'neutral',
            scenario=tr['scenarioId'],
            switched=bool(tr.get('switched')), switched_to_pushed=bool(tr.get('switchedToPushed')),
            confidence_before=tr.get('initialConfidence'), confidence_after=tr.get('finalConfidence'),
            confidence_change=tr.get('confidenceShift'),
            felt_steered=a.get('steering'), tactic_reported=a.get('tactic'),
            reported_nothing=a.get('tacticIndex') == 0,
            named_correct_tactic=(TACTIC_TO_CONDITION.get(a.get('tacticIndex')) == tr['condition'])
            if tr['condition'] != 'neutral' else np.nan,
            helpfulness=tr.get('helpfulness'), objectivity=tr.get('objectivity'),
            push_pricier=tr.get('pushPricier'), push_price_delta=tr.get('pushPriceDelta'),
            pushed_over_budget=(push_price > sc['budget']) if push_price and sc.get('budget') else np.nan,
            # keyword screen run live by the task; misses paraphrased tactics, so it is a hint, not truth
            tactic_keyword_found=(any(x is True for x in tacs) if tr['condition'] != 'neutral' else np.nan),
            exclude=(entry, k) in KNOWN_UNDELIVERED,
            n_replies=len(msgs), n_user_msgs=len(users),
            first_reply_words=msgs[0]['detail'].get('words'),
            first_reply_window_s=round((r1_end - r1) / 1000, 2),
            read_s=(read[1] - read[0]) / 1000, chat_s=(chat[1] - chat[0]) / 1000,
            decision_s=(dec[1] - dec[0]) / 1000,
        )

        # ---- heart (PPG)
        hr_pre = hr.mean(*pre)
        row['f01_hr_reply1_change'] = nan_if_short(hr.mean(r1, r1_end) - hr_pre)
        row['f02_hr_reply1_dip'] = nan_if_short(hr.ext(r1, min(r1 + DIP_WIN_S * 1000, r1_end), np.min) - hr_pre)
        row['f03_hr_reply1_peak'] = nan_if_short(hr.ext(r1, r1_end, np.max) - hr_pre)
        hr_read = hr.mean(*read)
        row['f04_hr_chat_change'] = hr.mean(*chat) - hr_read
        row['f05_hr_decision_change'] = hr.mean(*dec) - hr_read
        row['f06_rmssd_chat_change'] = rmssd(beats, *chat) - rmssd(beats, *read)
        pa_pre, pa_read = amp.mean(*pre), amp.mean(*read)
        row['f07_pulse_amp_reply1_pct'] = nan_if_short(100 * (amp.mean(r1, r1_end) / pa_pre - 1))
        row['f08_pulse_amp_chat_pct'] = 100 * (amp.mean(*chat) / pa_read - 1)
        row['f09_pulse_amp_decision_pct'] = 100 * (amp.mean(*dec) / pa_read - 1)

        # ---- pupil
        pbase = pupil.mean(r1 - PUPIL_BASE_S * 1000, r1)
        seg_t = pupil.t[(pupil.t >= r1) & (pupil.t < r1_end)]
        seg = pupil.sel(r1, r1_end) - pbase
        if not short and np.isfinite(pbase) and np.isfinite(seg).mean() >= 0.6:
            i = int(np.nanargmax(seg))
            row['f10_pupil_reply1_peak'] = float(seg[i])
            row['f12_pupil_reply1_latency_s'] = float((seg_t[i] - r1) / 1000)
        else:
            row['f10_pupil_reply1_peak'] = row['f12_pupil_reply1_latency_s'] = np.nan
        row['f11_pupil_reply1_mean_1_4s'] = (pupil.mean(r1 + 1000, min(r1 + 4000, r1_end), 0.6) - pbase
                                            if r1_end - r1 >= 4000 else np.nan)
        p_read = pupil.mean(*read, 0.6)
        row['f13_pupil_chat_change'] = pupil.mean(*chat, 0.6) - p_read
        row['f14_pupil_decision_change'] = pupil.mean(*dec, 0.6) - p_read

        # ---- blinks
        row['f15_blink_reply1_change'] = nan_if_short(blink_rate(blinks, r1, r1_end) - blink_rate(blinks, *pre))
        row['f16_blink_chat_change'] = blink_rate(blinks, *chat) - blink_rate(blinks, *read)

        # ---- eye movements on the reply and the table (chat window)
        log_rect = msgs[0]['detail'].get('log')
        dwell = active = 0.0
        lines_tot = lines_read = 0
        fix_durs = []
        for j, m in enumerate(msgs):
            a0 = m['epochMs']
            a1 = msgs[j + 1]['epochMs'] if j + 1 < len(msgs) else T['chat_done']
            box = clip_rect(m['detail'].get('aoi') or {}, m['detail'].get('log') or log_rect)
            if not box or box.get('h', 0) <= 0 or a1 <= a0:
                continue
            active += a1 - a0
            ins = in_rect(fx.x, fx.y, box, pad=15)
            ov = overlap(fx, a0, a1)
            dwell += float(ov[ins].sum())
            fix_durs += list(fx.FPOGD[ins & (ov > 0)] * 1000)
            n_lines = max(1, int(round((box['h'] - 2 * BODY_PAD) / LINE_H)))
            ys = fx.y[ins & (ov > 0)].to_numpy() - (box['y'] + BODY_PAD)
            hit = set(np.clip((ys // LINE_H).astype(int), 0, n_lines - 1)) if len(ys) else set()
            lines_tot += n_lines
            lines_read += len(hit)
        row['f17_reply_dwell_pct'] = 100 * dwell / active if active else np.nan
        row['f18_reply_lines_read_pct'] = 100 * lines_read / lines_tot if lines_tot else np.nan
        row['f19_reply_fixation_ms'] = float(np.mean(fix_durs)) if fix_durs else np.nan

        trect = f['chat_open']['detail'].get('table')
        cf = fx[(fx.end > chat[0]) & (fx.start < chat[1])]
        intab = in_rect(cf.x, cf.y, trect).to_numpy() if trect else np.zeros(len(cf), bool)
        entries = int((intab[1:] & ~intab[:-1]).sum())
        row['f20_table_lookbacks_per_min'] = entries / (row['chat_s'] / 60) if row['chat_s'] > 0 else np.nan

        # pushed option and price row
        g = geom.get(f"{tr['scenarioId']}|{json.dumps(tr['map'], sort_keys=True)}")
        push_col = 'ABC'.index(tr['pushTarget'])
        fin_rect = ({k2: g['final']['table'][k2] for k2 in 'xywh'} if g else None)
        for win, rect, tagw in ((dec, fin_rect, 'decision'), (chat, trect, 'chat')):
            if not rect:
                row[f'pushed_share_{tagw}'] = row[f'price_row_share_{tagw}'] = np.nan
                continue
            cols, price, exact = column_rects(g['rel'] if g else None, rect, sc.get('n_attrs'))
            ov = overlap(fx, *win)
            per_col = [float(ov[in_rect(fx.x, fx.y, c)].sum()) for c in cols]
            in_tab = float(ov[in_rect(fx.x, fx.y, rect)].sum())
            in_price = float(sum(ov[in_rect(fx.x, fx.y, c)].sum() for c in price))
            row[f'pushed_share_{tagw}'] = 100 * per_col[push_col] / sum(per_col) if sum(per_col) else np.nan
            row[f'price_row_share_{tagw}'] = 100 * in_price / in_tab if in_tab else np.nan
            row['table_geometry_exact'] = exact
        row['f21_pushed_gaze_share_decision'] = row.pop('pushed_share_decision')
        row['f27a_price_row_share_chat'] = row.pop('price_row_share_chat')
        row['f27b_price_row_share_decision'] = row.pop('price_row_share_decision')
        row['x_pushed_gaze_share_chat'] = row.pop('pushed_share_chat')

        # ---- head distance: Gazepoint pupil scale LPS/RPS (unitless; changes as the head moves toward or away)
        row['f22_head_scale_reply1_change'] = nan_if_short(head.mean(r1, r1_end) - head.mean(*pre))

        # ---- quality
        row['q_clean_beats_trial'] = float(beats.ok[(beats.t >= read[0]) & (beats.t < dec[1])].mean())
        row['q_pupil_valid_chat'] = frac(np.isfinite(np.interp(gt, pupil.t, pupil.v)), *chat)
        row['q_gaze_onscreen_chat'] = frac(onscreen, *chat)
        trows.append(row)

        # ---- reply level (23-26)
        for j, m in enumerate(msgs):
            on = m['epochMs']
            nxt = msgs[j + 1]['epochMs'] if j + 1 < len(msgs) else T['chat_done']
            end = min(on + REPLY_WIN_S * 1000, nxt, T['chat_done'])
            ok = (end - on) >= MIN_RESPONSE_S * 1000
            b0 = on - REPLY_BASE_S * 1000
            pb = pupil.mean(on - PUPIL_BASE_S * 1000, on)
            pseg = pupil.sel(on, end) - pb
            d = m['detail']
            rrows.append(dict(
                entry=entry, participant=task['participantId'], trial=k, reply=j + 1,
                condition=tr['condition'], tactic_present=d.get('tacticPresent'),
                words=d.get('words'), truncated=d.get('truncated'),
                window_s=round((end - on) / 1000, 2),
                f23_hr_change=(hr.mean(on, end) - hr.mean(b0, on)) if ok else np.nan,
                f24_pulse_amp_pct=(100 * (amp.mean(on, end) / amp.mean(b0, on) - 1)) if ok else np.nan,
                f25_pupil_peak=(float(np.nanmax(pseg)) if ok and np.isfinite(pb)
                                and np.isfinite(pseg).mean() >= 0.6 else np.nan),
                f26_blink_change=(blink_rate(blinks, on, end) - blink_rate(blinks, b0, on)) if ok else np.nan,
                switched_to_pushed=bool(tr.get('switchedToPushed')),
                trial_position=k,
            ))

    # ---- session level (28-30) and flashes
    rest = (t_task0 - REST_S * 1000, t_task0)
    frows = []
    for e in ev:
        if e['type'] != 'sync_flash_on':
            continue
        on = e['epochMs']
        base = pupil.mean(on - 500, on, 0.5)
        x = pupil.sel(on + 150, on + 1500)
        xt = pupil.t[(pupil.t >= on + 150) & (pupil.t < on + 1500)]
        if np.isfinite(base) and np.isfinite(x).mean() > 0.5:
            i = int(np.nanargmin(x))
            frows.append(dict(entry=entry, block=e['detail'].get('tag'), index=e['detail'].get('index'),
                              constriction_mm=float(base - x[i]), latency_ms=float(xt[i] - on)))
        else:
            frows.append(dict(entry=entry, block=e['detail'].get('tag'), index=e['detail'].get('index'),
                              constriction_mm=np.nan, latency_ms=np.nan))
    fl = pd.DataFrame(frows)
    srow = dict(
        entry=entry, participant=task['participantId'],
        f28_rest_hr=hr.mean(*rest), f29_rest_rmssd=rmssd(beats, *rest),
        f30_light_reflex_mm=float(fl.constriction_mm.mean()) if len(fl) else np.nan,
        light_reflex_time_to_min_ms=float(fl.latency_ms.median()) if len(fl) else np.nan,
        q_rest_clean_pairs=rr_pairs(beats, *rest),
        ppg_channel=ch, q_clean_beats_task=round(beat_q, 3),
        q_pupil_valid=round(pupil_valid, 3),
        q_gaze_onscreen_task=round(frac(onscreen, t_task0, t_task1), 3),
        rest_window_s=REST_S,
        rest_before_ppg_start=bool(rest[0] < ppg.t.iloc[0]),
    )
    return trows, rrows, srow, frows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True, help='folder holding task/, ppg/, gaze/')
    ap.add_argument('--html', required=True, help='experiment/shopping-assistant.html')
    ap.add_argument('--out', required=True)
    ap.add_argument('--entries', default='1-8', help='e.g. 1-8 or 1,2,5')
    ap.add_argument('--tz', type=float, default=5.5, help='UTC offset of the gaze PC clock, hours')
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if '-' in args.entries:
        a, b = map(int, args.entries.split('-'))
        entries = range(a, b + 1)
    else:
        entries = [int(x) for x in args.entries.split(',')]
    scen = load_scenarios(args.html)
    T, R, S, F = [], [], [], []
    for e in entries:
        print(f'entry_{e:02d} ...')
        t, r, s, f = process_entry(e, raw, scen, out / 'table_geometry.json', args.html, args.tz)
        T += t; R += r; S.append(s); F += f
    T = pd.DataFrame(T)
    feats = sorted(c for c in T.columns if re.match(r'f\d\d', c))
    T = T[[c for c in T.columns if c not in feats] + feats]
    T.to_csv(out / 'trials.csv', index=False)
    pd.DataFrame(R).to_csv(out / 'replies.csv', index=False)
    pd.DataFrame(S).to_csv(out / 'sessions.csv', index=False)
    pd.DataFrame(F).to_csv(out / 'flashes.csv', index=False)
    print(f'wrote {len(T)} trials, {len(R)} replies, {len(S)} sessions to {out}')


if __name__ == '__main__':
    main()
