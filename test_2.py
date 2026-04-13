
import fastf1
import warnings
import time
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
from scipy.optimize import differential_evolution
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
track=input("Enter track name (e.g. Silverstone): ").strip()
session=fastf1.get_session(2025, track, 'R')
session.load()
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.max_open_warning'] = 0

print("=" * 80)
print("  INTELLIGENT F1 STRATEGY OPTIMIZATION SYSTEM v5.0")
print("  Weather-Aware | Dual LSTM | Primary + Alternative Strategy")
print("=" * 80)

# ═══════════════════════════════════════════════════════════════════════════════
# USER INPUT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  RACE CONFIGURATION")
print("=" * 80)

while True:
    try:
        starting_position = int(input("\n Starting grid position (1-20): "))
        if 1 <= starting_position <= 20:
            break
        print("   Enter 1-20.")
    except ValueError:
        print("   Invalid.")

while True:
    track_input = input(" Track condition — Dry or Wet? (D/W): ").strip().upper()
    if track_input in ('D', 'W', 'DRY', 'WET'):
        is_wet = track_input in ('W', 'WET')
        break
    print("   Enter D or W.")

while True:
    try:
        initial_track_temp = float(input("  Initial track temperature (°C, e.g. 35): "))
        if 5 <= initial_track_temp <= 70:
            break
        print("   Enter 5-70.")
    except ValueError:
        print("   Invalid.")

while True:
    try:
        initial_humidity = float(input(" Initial humidity (%, e.g. 45): "))
        if 0 <= initial_humidity <= 100:
            break
        print("   Enter 0-100.")
    except ValueError:
        print("   Invalid.")

track_condition_str = "WET " if is_wet else "DRY "

# ═══════════════════════════════════════════════════════════════════════════════
# MANDATORY PIT STOP RULES
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  PIT STOP REGULATIONS")
print("=" * 80)
print("\n  Examples:")
print("  • Sprint Race:     0 mandatory stops")
print("  • Normal Race:     1 mandatory stop (different compound)")
print("  • Special Rules:   2 mandatory stops (e.g., wet to dry)")
print("  • Custom Event:    3+ mandatory stops")

while True:
    try:
        mandatory_stops = int(input("\n  Mandatory pit stops? (0-3, typically 1): "))
        if 0 <= mandatory_stops <= 3:
            break
        print("   Enter 0-3.")
    except ValueError:
        print("   Invalid.")

# Compound rules for mandatory stops
must_use_two_compounds = False
if mandatory_stops >= 1:
    while True:
        compound_rule = input(" Must use two different compounds? (Y/N): ").strip().upper()
        if compound_rule in ('Y', 'N', 'YES', 'NO'):
            must_use_two_compounds = compound_rule in ('Y', 'YES')
            break
        print("   Enter Y or N.")

print(f"\n  {'═'*70}")
print(f"   Pit Stop Rules:")
print(f"     Mandatory Stops:   {mandatory_stops}")
if mandatory_stops >= 1:
    print(f"     Compound Rule:     {'Must use 2+ compounds' if must_use_two_compounds else 'Any compounds allowed'}")
if mandatory_stops == 0:
    print(f"     Race Type:         SPRINT (No pit stops required)")
print(f"  {'═'*70}")

print(f"\n  {'═'*50}")
print(f"   Grid Position:    P{starting_position}")
print(f"   Track Condition:  {track_condition_str}")
print(f"   Track Temp:       {initial_track_temp}°C")
print(f"   Humidity:         {initial_humidity}%")
print(f"   Mandatory Stops:  {mandatory_stops}")
if mandatory_stops >= 1:
    print(f"   Compound Rule:    {'2+ compounds required' if must_use_two_compounds else 'Any compounds'}")
print(f"  {'═'*50}")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
YEARS         = [2019, 2020, 2021, 2022, 2023, 2024]
TRACK         = track
DRIVER        = 'VER'
PREDICT_LAPS  = session.total_laps
SEQUENCE_LEN  = 5
EPOCHS        = 1000
PATIENCE      = 1000
PIT_LOSS_SEC  = 25.0 if not is_wet else 30.0

if is_wet:
    WET_LAPTIME_PENALTY  = 5.0
    WET_GRIP_FACTOR      = 0.70
    WET_DEGRADATION_MULT = 0.5
    WET_VARIANCE         = 0.35
else:
    WET_LAPTIME_PENALTY  = 0.0
    WET_GRIP_FACTOR      = 1.0
    WET_DEGRADATION_MULT = 1.0
    WET_VARIANCE         = 0.08

COLORS = {
    'soft': '#B8001E', 'medium': '#C8A800', 'hard': '#9E9E9E',
    'intermediate': '#2E7D32', 'wet': '#0D47A1',
    'pit_line': '#D32F2F', 'train': '#2196F3', 'val': '#FF9800',
    'temp': '#FF5722', 'humidity': '#00BCD4',
    'good': '#4CAF50', 'score': '#1976D2',
    'primary': '#1565C0', 'alternative': '#E65100',
}

TYRE_MODEL = {
    'SOFT':         {'warmup': 1, 'warmup_pen': 0.50, 'peak_end': 13, 'deg_rate': 0.08},
    'MEDIUM':       {'warmup': 2, 'warmup_pen': 0.30, 'peak_end': 22, 'deg_rate': 0.01},
    'HARD':         {'warmup': 3, 'warmup_pen': 0.20, 'peak_end': 38, 'deg_rate': 0.001},
    'INTERMEDIATE': {'warmup': 1, 'warmup_pen': 0.35, 'peak_end': 28, 'deg_rate': 0.015},
    'WET':          {'warmup': 1, 'warmup_pen': 0.40, 'peak_end': 35, 'deg_rate': 0.008},
}

COMPOUND_COLORS = {
    'SOFT': COLORS['soft'], 'MEDIUM': COLORS['medium'], 'HARD': COLORS['hard'],
    'INTERMEDIATE': COLORS['intermediate'], 'WET': COLORS['wet']
}


# ═══════════════════════════════════════════════════════════════════════════════
# TYRE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def tyre_delta(tyre_age, compound, track_temp=35.0):
    p = TYRE_MODEL[compound]
    temp_factor = 1.0 + max(0, (track_temp - 30)) * 0.008
    if tyre_age <= p['warmup']:
        delta = p['warmup_pen'] * (1 - tyre_age / (p['warmup'] + 1))
    elif tyre_age <= p['peak_end']:
        delta = 0.0
    else:
        over = tyre_age - p['peak_end']
        delta = p['deg_rate'] * over ** 1.5 * WET_DEGRADATION_MULT * temp_factor
    return delta


def grip_index(tyre_age, compound, humidity=50.0):
    p = TYRE_MODEL[compound]
    if compound in ('SOFT', 'MEDIUM', 'HARD'):
        humidity_factor = 1.0 - max(0, humidity - 50) * 0.001
    else:
        humidity_factor = 1.0 + max(0, humidity - 50) * 0.0005
    if tyre_age <= p['warmup']:
        g = 0.85 + 0.15 * (tyre_age / (p['warmup'] + 1))
    elif tyre_age <= p['peak_end']:
        g = 1.0
    else:
        over = tyre_age - p['peak_end']
        g = max(0.5, 1.0 - p['deg_rate'] * over * 0.5)
    return g * WET_GRIP_FACTOR * humidity_factor


# ═══════════════════════════════════════════════════════════════════════════════
# FASTF1
# ═══════════════════════════════════════════════════════════════════════════════
try:
    
    fastf1.Cache.enable_cache('f1_cache')
    HAS_FASTF1 = True
except ImportError:
    HAS_FASTF1 = False
    print("    fastf1 not installed — using synthetic data")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: HISTORICAL PIT WINDOWS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  STEP 1: ANALYZING HISTORICAL PIT WINDOWS")
print("=" * 80)

detailed_list = {}
historical_stop_counts = {'1-STOP': 0, '2-STOP': 0, '3-STOP': 0}

for year in YEARS:
    try:
        if not HAS_FASTF1:
            raise RuntimeError("no fastf1")
        session = fastf1.get_session(year, TRACK, 'R')
        session.load()
        laps = session.laps
        detailed_list[year] = {}
        for drv in laps['Driver'].unique():
            dl = laps.pick_driver(drv)
            stints = dl[['Stint', 'Compound']].drop_duplicates().sort_values('Stint')
            compounds = tuple(stints['Compound'].str.upper().tolist())
            if compounds:
                pit_laps_raw = []
                for stint_num in range(2, stints['Stint'].max() + 1):
                    sl = dl[dl['Stint'] == stint_num]
                    if not sl.empty:
                        pit_laps_raw.append(int(sl['LapNumber'].min()))
                detailed_list[year][drv] = {'compounds': compounds, 'pit_laps': pit_laps_raw}
                n_stops = len(compounds) - 1
                if n_stops == 1:
                    historical_stop_counts['1-STOP'] += 1
                elif n_stops == 2:
                    historical_stop_counts['2-STOP'] += 1
                elif n_stops >= 3:
                    historical_stop_counts['3-STOP'] += 1
        print(f"   {year}: {len(detailed_list[year])} drivers")
    except Exception as e:
        print(f"    {year}: {e}")

print(f"\n  Historical Stop Distribution:")
for k, v in historical_stop_counts.items():
    print(f"    {k}: {v} occurrences")

HAS_1STOP = historical_stop_counts['1-STOP'] > 0
HAS_2STOP = historical_stop_counts['2-STOP'] > 0
HAS_3STOP = historical_stop_counts['3-STOP'] > 0

unique_strategies = set()
for year in detailed_list:
    for driver in detailed_list[year]:
        unique_strategies.add(detailed_list[year][driver]['compounds'])

stoppers = {'ONE STOP': [], 'TWO STOP': [], 'THREE STOP': []}
for strategy in unique_strategies:
    stops = len(strategy) - 1
    if 1 <= stops <= 3:
        key = ['', 'ONE STOP', 'TWO STOP', 'THREE STOP'][stops]
        stoppers[key].append(strategy)

pit_windows_by_category = {}
for category, strategies in stoppers.items():
    pit_windows_by_category[category] = {}
    for strategy_key in strategies:
        all_pit_laps = {i: [] for i in range(1, len(strategy_key))}
        for year in detailed_list:
            for driver in detailed_list[year]:
                if detailed_list[year][driver]['compounds'] == strategy_key:
                    pits = detailed_list[year][driver]['pit_laps']
                    for idx, plap in enumerate(pits):
                        if (idx + 1) in all_pit_laps:
                            all_pit_laps[idx + 1].append(plap)
        name = ' → '.join(strategy_key)
        windows = {}
        for stop_num, laps_list in all_pit_laps.items():
            if laps_list:
                windows[f'pit_{stop_num}'] = {
                    'min': max(2, int(np.min(laps_list)) - 3),
                    'max': min(PREDICT_LAPS - 5, int(np.max(laps_list)) + 3),
                    'median': int(np.median(laps_list))
                }
            else:
                # No historical data for this stop — leave empty,
                # _get_window will compute a dynamic model-driven range
                pass
        if windows:
            pit_windows_by_category[category][name] = windows

# NOTE: No hardcoded default pit windows — the LSTM model explores
# the full race range dynamically so strategy is purely model-driven.

print("\n  HISTORICAL PIT WINDOWS:")
if any(pit_windows_by_category.get(cat) for cat in ['ONE STOP', 'TWO STOP', 'THREE STOP']):
    for category, strategies in pit_windows_by_category.items():
        print(f"\n  {category}:")
        for sname, windows in strategies.items():
            parts = [f"{k}: L{w['min']}-L{w['max']}" for k, w in windows.items()]
            print(f"    {sname}: {', '.join(parts)}")
else:
    print("    No historical pit windows found — LSTM model will explore")
    print("     the full race range to find optimal pit laps dynamically.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: DATA COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  STEP 2: COLLECTING TRAINING DATA (with weather)")
print("=" * 80)

all_data = []
weather_data = []

for year in YEARS:
    try:
        if not HAS_FASTF1:
            raise RuntimeError("no fastf1")
        session = fastf1.get_session(year, TRACK, 'R')
        session.load()
        laps = session.laps.pick_quicklaps(1.1)
        total_laps = session.total_laps if hasattr(session, 'total_laps') else 57
        weather = session.weather_data if hasattr(session, 'weather_data') else None
        has_weather = weather is not None and len(weather) > 0
        if has_weather:
            weather = weather.copy()
            weather['SessionTime_s'] = weather['Time'].dt.total_seconds()
        count = 0
        for _, lap in laps.iterrows():
            lt = lap['LapTime']
            if pd.isna(lt):
                continue
            lt_sec = lt.total_seconds()
            if lt_sec < 60 or lt_sec > 150:
                continue
            compound = str(lap['Compound']).upper()
            if compound not in TYRE_MODEL:
                continue
            tyre_age = int(lap['TyreLife']) if not pd.isna(lap['TyreLife']) else 1
            lap_num = int(lap['LapNumber'])
            fuel = max(0, 110 - lap_num * (110 / total_laps))
            t_temp, t_humidity = 35.0, 50.0
            if has_weather and not pd.isna(lap.get('Time', pd.NaT)):
                try:
                    lap_time_s = lap['Time'].total_seconds() if hasattr(lap['Time'], 'total_seconds') else 0
                    ci = (weather['SessionTime_s'] - lap_time_s).abs().idxmin()
                    wr = weather.loc[ci]
                    if 'TrackTemp' in wr and not pd.isna(wr['TrackTemp']):
                        t_temp = float(wr['TrackTemp'])
                    if 'Humidity' in wr and not pd.isna(wr['Humidity']):
                        t_humidity = float(wr['Humidity'])
                except Exception:
                    pass
            gi = grip_index(tyre_age, compound, t_humidity)
            all_data.append({
                'Year': year, 'Driver': lap['Driver'], 'Lap': lap_num,
                'LapTime': lt_sec, 'TyreAge': tyre_age, 'GripIndex': gi,
                'FuelLoad': fuel, 'TrackEvolution': lap_num / total_laps,
                'Compound': compound, 'IsTarget': 1 if lap['Driver'] == DRIVER else 0,
                'IsWet': 0, 'TrackTemp': t_temp, 'Humidity': t_humidity,
            })
            weather_data.append({
                'Year': year, 'Lap': lap_num,
                'TrackTemp': t_temp, 'Humidity': t_humidity,
                'LapFraction': lap_num / total_laps,
            })
            count += 1
        print(f"   {year}: {count} laps")
    except Exception as e:
        print(f"    {year}: {e}")

if not all_data:
    print("\n    No real data — generating synthetic...")
    np.random.seed(42)
    for year in YEARS:
        base_temp = np.random.uniform(28, 50)
        base_hum = np.random.uniform(30, 70)
        for drv_i in range(20):
            drv = f"D{drv_i:02d}"
            base = 88.0 + drv_i * 0.08 + np.random.normal(0, 0.3)
            compound = 'SOFT'
            tyre_age = 0
            for lap_num in range(1, 58):
                if lap_num == 18:
                    compound = 'HARD'
                    tyre_age = 0
                tyre_age += 1
                t_temp = base_temp + lap_num * 0.1 + np.random.normal(0, 0.3)
                t_hum = np.clip(base_hum - lap_num * 0.05 + np.random.normal(0, 0.5), 10, 95)
                fuel = max(0, 110 - lap_num * (110 / 57))
                gi = grip_index(tyre_age, compound, t_hum)
                td = tyre_delta(tyre_age, compound, t_temp)
                lt = base + td + fuel * 0.03 + max(0, (t_temp - 35)) * 0.02 + np.random.normal(0, 0.2)
                all_data.append({
                    'Year': year, 'Driver': drv, 'Lap': lap_num,
                    'LapTime': lt, 'TyreAge': tyre_age, 'GripIndex': gi,
                    'FuelLoad': fuel, 'TrackEvolution': lap_num / 57,
                    'Compound': compound, 'IsTarget': 1 if drv_i == 0 else 0,
                    'IsWet': 0, 'TrackTemp': t_temp, 'Humidity': t_hum,
                })
                weather_data.append({
                    'Year': year, 'Lap': lap_num,
                    'TrackTemp': t_temp, 'Humidity': t_hum,
                    'LapFraction': lap_num / 57,
                })
    print(f"   Generated {len(all_data)} synthetic laps")

df = pd.DataFrame(all_data)
wdf = pd.DataFrame(weather_data)
print(f"\n   Total: {len(df)} laps | {df['Driver'].nunique()} drivers")


# ═══════════════════════════════════════════════════════════════════════════════
# WEATHER PREDICTION MODEL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  STEP 2B: TRAINING WEATHER PREDICTION MODEL")
print("=" * 80)

WEATHER_SEQ_LEN = 3
WEATHER_EPOCHS  = 500


class WeatherLSTM(nn.Module):
    def __init__(self, input_size=3, hidden=32, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


weather_features = ['LapFraction', 'TrackTemp', 'Humidity']
w_seqs, w_targets = [], []
for year in wdf['Year'].unique():
    wy = wdf[wdf['Year'] == year].drop_duplicates(subset='Lap').sort_values('Lap')
    if len(wy) < WEATHER_SEQ_LEN + 1:
        continue
    feats = wy[weather_features].values
    tgts = wy[['TrackTemp', 'Humidity']].values
    for i in range(len(feats) - WEATHER_SEQ_LEN):
        w_seqs.append(feats[i:i + WEATHER_SEQ_LEN])
        w_targets.append(tgts[i + WEATHER_SEQ_LEN])

w_seqs = np.array(w_seqs)
w_targets = np.array(w_targets)
WEATHER_MODEL_READY = False

if len(w_seqs) > 10:
    wX_tr, wX_va, wy_tr, wy_va = train_test_split(w_seqs, w_targets, test_size=0.2, random_state=42)
    w_scaler = StandardScaler()
    ns, sl, nf_w = wX_tr.shape
    wX_tr_s = w_scaler.fit_transform(wX_tr.reshape(-1, nf_w)).reshape(ns, sl, nf_w)
    wX_va_s = w_scaler.transform(wX_va.reshape(-1, nf_w)).reshape(-1, sl, nf_w)
    w_target_scaler = StandardScaler()
    wy_tr_s = w_target_scaler.fit_transform(wy_tr)
    wy_va_s = w_target_scaler.transform(wy_va)
    wXtr = torch.FloatTensor(wX_tr_s)
    wytr = torch.FloatTensor(wy_tr_s)
    wXva = torch.FloatTensor(wX_va_s)
    wyva = torch.FloatTensor(wy_va_s)
    weather_model = WeatherLSTM(input_size=nf_w)
    w_opt = torch.optim.Adam(weather_model.parameters(), lr=0.005)
    for ep in range(WEATHER_EPOCHS):
        weather_model.train()
        w_opt.zero_grad()
        wl = nn.MSELoss()(weather_model(wXtr), wytr)
        wl.backward()
        w_opt.step()
    weather_model.eval()
    with torch.no_grad():
        wp = weather_model(wXva).numpy()
        w_mae = np.mean(np.abs(w_target_scaler.inverse_transform(wp) -
                                w_target_scaler.inverse_transform(wy_va_s)), axis=0)
    print(f"  Weather Model — Temp MAE: {w_mae[0]:.2f}°C | Humidity MAE: {w_mae[1]:.2f}%")
    WEATHER_MODEL_READY = True
else:
    print("  ⚠️  Not enough weather data — using linear extrapolation")


def predict_weather_for_race(init_temp, init_hum, n_laps):
    temps, hums = [], []
    if WEATHER_MODEL_READY:
        seq = [[i / n_laps, init_temp + i * 0.1, init_hum - i * 0.05]
               for i in range(WEATHER_SEQ_LEN)]
        for lap in range(1, n_laps + 1):
            frac = lap / n_laps
            s = np.array(seq[-WEATHER_SEQ_LEN:])
            s_sc = w_scaler.transform(s).reshape(1, WEATHER_SEQ_LEN, -1)
            with torch.no_grad():
                pred = w_target_scaler.inverse_transform(
                    weather_model(torch.FloatTensor(s_sc)).numpy())[0]
            t = np.clip(pred[0], init_temp - 10, init_temp + 15)
            h = np.clip(pred[1], max(5, init_hum - 30), min(95, init_hum + 30))
            temps.append(float(t))
            hums.append(float(h))
            seq.append([frac, t, h])
    else:
        for lap in range(1, n_laps + 1):
            t = init_temp + lap * 0.15 + np.random.normal(0, 0.2)
            h = init_hum - lap * 0.05 + np.random.normal(0, 0.3)
            temps.append(np.clip(t, 10, 65))
            hums.append(np.clip(h, 10, 95))
    return temps, hums


predicted_temps, predicted_hums = predict_weather_for_race(
    initial_track_temp, initial_humidity, PREDICT_LAPS)
print(f"\n  Weather: {predicted_temps[0]:.1f}°C→{predicted_temps[-1]:.1f}°C | "
      f"{predicted_hums[0]:.1f}%→{predicted_hums[-1]:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════
df = pd.get_dummies(df, columns=['Compound'], drop_first=False)
for c in ['Compound_SOFT', 'Compound_MEDIUM', 'Compound_HARD',
          'Compound_INTERMEDIATE', 'Compound_WET']:
    if c not in df.columns:
        df[c] = 0

df['TyreAge_Sq']       = df['TyreAge'] ** 2
df['TyreAge_Cu']       = df['TyreAge'] ** 3
df['Grip_x_Age']       = df['GripIndex'] * df['TyreAge']
df['Fuel_x_Lap']       = df['FuelLoad'] * df['Lap']
df['Temp_x_Age']       = df['TrackTemp'] * df['TyreAge']
df['Humidity_x_Grip']  = df['Humidity'] * df['GripIndex']

FEATURE_COLS = [c for c in df.columns if c not in ['LapTime', 'Lap', 'Driver', 'Year']]
n_feat = len(FEATURE_COLS)
print(f"\n  Features ({n_feat}): {FEATURE_COLS}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# SEQUENCES
# ═══════════════════════════════════════════════════════════════════════════════
def create_sequences(data, seq_len):
    seqs, targets = [], []
    for (yr, drv), grp in data.groupby(['Year', 'Driver']):
        grp = grp.sort_values('Lap')
        feat = grp[FEATURE_COLS].values
        tgt = grp['LapTime'].values
        for i in range(len(feat) - seq_len):
            seqs.append(feat[i:i + seq_len])
            targets.append(tgt[i + seq_len])
    return np.array(seqs), np.array(targets)


X_seq, y_seq = create_sequences(df, SEQUENCE_LEN)
print(f"  Sequences: {X_seq.shape}")
if len(X_seq) < 10:
    print("  ❌ Not enough sequences.")
    exit()

X_tr, X_va, y_tr, y_va = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)
scaler = StandardScaler()
n_samp = X_tr.shape[0]
X_tr_s = scaler.fit_transform(X_tr.reshape(-1, n_feat)).reshape(n_samp, SEQUENCE_LEN, n_feat)
X_va_s = scaler.transform(X_va.reshape(-1, n_feat)).reshape(-1, SEQUENCE_LEN, n_feat)
Xtr = torch.FloatTensor(X_tr_s)
ytr = torch.FloatTensor(y_tr)
Xva = torch.FloatTensor(X_va_s)
yva = torch.FloatTensor(y_va)


# ═══════════════════════════════════════════════════════════════════════════════
# LAP TIME MODEL
# ═══════════════════════════════════════════════════════════════════════════════
class HybridF1Model(nn.Module):
    def __init__(self, input_size, hidden=100, layers=2, drop=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers,
                            batch_first=True, dropout=drop if layers > 1 else 0)
        self.dropout = nn.Dropout(drop)
        self.fc1 = nn.Linear(hidden, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc2(self.relu(self.fc1(out)))


model = HybridF1Model(n_feat)
criterion = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=50, factor=0.5)

print("\n" + "=" * 80)
print(f"  STEP 3: TRAINING LAP TIME MODEL ({EPOCHS} epochs, full run)")
print("=" * 80)

tr_losses, va_losses = [], []
best_val = float('inf')
best_epoch = 0
best_state = None
t0 = time.time()

for ep in range(EPOCHS):
    model.train()
    opt.zero_grad()
    loss = criterion(model(Xtr).squeeze(), ytr)
    loss.backward()
    opt.step()
    model.eval()
    with torch.no_grad():
        vloss = criterion(model(Xva).squeeze(), yva).item()
    sched.step(vloss)
    tr_losses.append(loss.item())
    va_losses.append(vloss)
    if vloss < best_val:
        best_val = vloss
        best_epoch = ep
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if (ep + 1) % 100 == 0:
        lr_now = opt.param_groups[0]['lr']
        print(f"    Epoch {ep+1:4d}/{EPOCHS} | Train: {loss.item():.4f} | "
              f"Val: {vloss:.4f} | Best: {best_val:.4f} (ep {best_epoch+1}) | "
              f"LR: {lr_now:.6f} | {time.time()-t0:.0f}s")

model.load_state_dict(best_state)
print(f"\n     Done in {time.time()-t0:.1f}s | Best epoch: {best_epoch+1}")

model.eval()
with torch.no_grad():
    vp = model(Xva).squeeze().numpy()
    va_arr = yva.numpy()
    mae = np.mean(np.abs(vp - va_arr))
    rmse = np.sqrt(np.mean((vp - va_arr) ** 2))
print(f"    MAE = {mae:.3f}s | RMSE = {rmse:.3f}s")


# ═══════════════════════════════════════════════════════════════════════════════
# RACE SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
class RaceSimulator:
    def __init__(self, lstm_model, scaler_obj, feature_cols, temps, hums):
        self.model = lstm_model
        self.scaler = scaler_obj
        self.feature_cols = feature_cols
        self.temps = temps
        self.hums = hums

    def simulate_race(self, pit_schedule, starting_compound=None, n_laps=PREDICT_LAPS):
        pit_dict = {p[0]: p[1] for p in pit_schedule}
        if starting_compound:
            current_compound = starting_compound
        elif is_wet:
            current_compound = 'INTERMEDIATE'
        else:
            current_compound = 'SOFT'

        tyre_age = 0
        template = {c: 0 for c in self.feature_cols}
        template['IsTarget'] = 1
        if 'IsWet' in self.feature_cols:
            template['IsWet'] = 1 if is_wet else 0

        sequence = []
        for i in range(1, SEQUENCE_LEN + 1):
            t_temp = self.temps[min(i - 1, len(self.temps) - 1)]
            t_hum = self.hums[min(i - 1, len(self.hums) - 1)]
            gi = grip_index(i, current_compound, t_hum)
            f = template.copy()
            f.update({
                'TyreAge': i, 'TyreAge_Sq': i**2, 'TyreAge_Cu': i**3,
                'GripIndex': gi, 'Grip_x_Age': gi * i,
                'FuelLoad': 110 - i * 1.5, 'Fuel_x_Lap': (110 - i * 1.5) * i,
                'TrackEvolution': i / n_laps,
                'TrackTemp': t_temp, 'Humidity': t_hum,
                'Temp_x_Age': t_temp * i, 'Humidity_x_Grip': t_hum * gi,
                'Compound_SOFT': 1 if current_compound == 'SOFT' else 0,
                'Compound_MEDIUM': 1 if current_compound == 'MEDIUM' else 0,
                'Compound_HARD': 1 if current_compound == 'HARD' else 0,
                'Compound_INTERMEDIATE': 1 if current_compound == 'INTERMEDIATE' else 0,
                'Compound_WET': 1 if current_compound == 'WET' else 0,
            })
            sequence.append([f.get(c, 0) for c in self.feature_cols])
            tyre_age = i

        race_log = []
        cumulative = 0.0

        for lap in range(1, n_laps + 1):
            t_temp = self.temps[min(lap - 1, len(self.temps) - 1)]
            t_hum = self.hums[min(lap - 1, len(self.hums) - 1)]
            pitted = lap in pit_dict
            if pitted:
                current_compound = pit_dict[lap]
                tyre_age = 0
            tyre_age += 1
            tyre_age = min(tyre_age, 50)
            gi = grip_index(tyre_age, current_compound, t_hum)
            tdelta = tyre_delta(tyre_age, current_compound, t_temp)

            f = template.copy()
            f.update({
                'TyreAge': tyre_age, 'TyreAge_Sq': tyre_age**2,
                'TyreAge_Cu': tyre_age**3,
                'GripIndex': gi, 'Grip_x_Age': gi * tyre_age,
                'FuelLoad': max(0, 110 - lap * 1.5),
                'Fuel_x_Lap': max(0, 110 - lap * 1.5) * lap,
                'TrackEvolution': lap / n_laps,
                'TrackTemp': t_temp, 'Humidity': t_hum,
                'Temp_x_Age': t_temp * tyre_age,
                'Humidity_x_Grip': t_hum * gi,
                'Compound_SOFT': 1 if current_compound == 'SOFT' else 0,
                'Compound_MEDIUM': 1 if current_compound == 'MEDIUM' else 0,
                'Compound_HARD': 1 if current_compound == 'HARD' else 0,
                'Compound_INTERMEDIATE': 1 if current_compound == 'INTERMEDIATE' else 0,
                'Compound_WET': 1 if current_compound == 'WET' else 0,
            })

            seq = np.array(sequence[-SEQUENCE_LEN:])
            seq_s = self.scaler.transform(seq).reshape(1, SEQUENCE_LEN, n_feat)
            with torch.no_grad():
                base = self.model(torch.FloatTensor(seq_s)).item()

            temp_eff = max(0, (t_temp - 35)) * 0.02
            hum_eff = max(0, (t_hum - 50)) * 0.01
            laptime = base + tdelta + WET_LAPTIME_PENALTY + temp_eff + hum_eff
            if pitted:
                laptime += PIT_LOSS_SEC
            cumulative += laptime

            race_log.append({
                'Lap': lap, 'Time': laptime, 'Cumulative': cumulative,
                'TyreAge': tyre_age, 'Compound': current_compound,
                'TrackTemp': t_temp, 'Humidity': t_hum, 'Pitted': pitted,
            })
            sequence.append([f.get(c, 0) for c in self.feature_cols])

        return pd.DataFrame(race_log)


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY EVALUATOR
# ═══════════════════════════════════════════════════════════════════════════════
class StrategyEvaluator:
    def evaluate(self, race_log, pit_laps):
        total_time = race_log['Time'].sum()
        clean = race_log[~race_log['Lap'].isin(pit_laps)]
        clean_mean = clean['Time'].mean() if len(clean) > 0 else 100
        clean_std = clean['Time'].std() if len(clean) > 1 else 5
        clean_max = clean['Time'].max() if len(clean) > 0 else 120

        first5 = clean.head(5)['Time'].mean() if len(clean) >= 5 else clean_mean
        last5 = clean.tail(5)['Time'].mean() if len(clean) >= 5 else clean_mean
        deg_penalty = max(0, last5 - first5)
        n_stops = len(pit_laps)

        score = (-total_time * 1.0 - clean_std * 10.0
                 - deg_penalty * 5.0 - clean_max * 0.5)

        return {
            'score': score, 'total_race_time': total_time,
            'avg_lap_time': clean_mean, 'lap_time_std': clean_std,
            'worst_lap': clean_max, 'deg_penalty': deg_penalty,
            'n_stops': n_stops,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY OPTIMIZER — Dual Output (Primary + Alternative)
# ═══════════════════════════════════════════════════════════════════════════════
class DualStrategyOptimizer:
    """Model-driven strategy optimizer.

    * Compound combinations are **auto-generated** from the available
      compound pool using itertools — no hardcoded lists.
    * Optimal pit laps are found via **Differential Evolution** (scipy),
      a gradient-free global optimizer that treats the LSTM race
      simulator as a black-box objective function.
    """

    MIN_STINT_LAPS = 5   # every stint must be at least this many laps
    DE_MAXITER     = 40  # DE generations (higher = more thorough)
    DE_POPSIZE     = 15  # DE population size
    DE_TOL         = 0.5 # stop early if improvement < this (seconds)

    def __init__(self, simulator, evaluator, pit_windows,
                 has_1stop, has_2stop, has_3stop,
                 mandatory_stops=1, must_use_two_compounds=False):
        self.simulator = simulator
        self.evaluator = evaluator
        self.pit_windows = pit_windows
        self.has_1stop = has_1stop
        self.has_2stop = has_2stop
        self.has_3stop = has_3stop
        self.mandatory_stops = mandatory_stops
        self.must_use_two_compounds = must_use_two_compounds

    # ─── Auto-generate compound combinations ───────────────────────────────
    @staticmethod
    def _generate_compound_combos(pool, n_stints, must_diverse=False):
        """Generate all compound sequences of length n_stints from pool.
        If must_diverse is True, every consecutive stint must use a
        DIFFERENT compound (no repeats like SOFT→SOFT allowed)."""
        combos = list(itertools.product(pool, repeat=n_stints))
        if must_diverse:
            filtered = []
            for c in combos:
                # Reject any combo with the same compound in consecutive stints
                has_repeat = any(c[i] == c[i + 1] for i in range(len(c) - 1))
                if not has_repeat:
                    filtered.append(c)
            combos = filtered
        return list(dict.fromkeys(combos))

    # ─── Build search bounds for DE ────────────────────────────────────────
    def _build_bounds(self, n_stops):
        """Return a list of (lo, hi) for each pit stop lap.
        Bounds span the full usable race range so the DE decides."""
        mn = self.MIN_STINT_LAPS
        last_viable = PREDICT_LAPS - mn
        bounds = []
        for s in range(1, n_stops + 1):
            lo = mn * s                 # each prior stint needs >= mn laps
            hi = last_viable - mn * (n_stops - s)  # leave room for later stints
            bounds.append((float(lo), float(hi)))
        return bounds

    # ─── Objective function for DE (minimise total race time) ──────────────
    def _objective(self, x, compounds):
        """x = array of continuous pit lap values; returns total race time."""
        pit_laps = sorted([int(round(v)) for v in x])
        # Enforce minimum gap between consecutive stops
        for i in range(1, len(pit_laps)):
            if pit_laps[i] <= pit_laps[i - 1] + self.MIN_STINT_LAPS - 1:
                return 1e9  # infeasible — penalise
        schedule = [(pit_laps[i], compounds[i + 1]) for i in range(len(pit_laps))]
        log = self.simulator.simulate_race(schedule, starting_compound=compounds[0])
        result = self.evaluator.evaluate(log, pit_laps)
        return result['total_race_time']

    # ─── Optimise a single compound combo via DE ──────────────────────────
    def _optimise_combo(self, compounds):
        """Use Differential Evolution to find optimal pit laps for a
        given compound sequence.  Returns the best result dict."""
        n_stops = len(compounds) - 1
        name = ' → '.join(compounds)
        type_label = f'{n_stops}-STOP'

        if n_stops == 0:
            # 0-stop sprint — no pit laps to optimise
            log = self.simulator.simulate_race([], starting_compound=compounds[0])
            result = self.evaluator.evaluate(log, [])
            result.update({
                'name': f'{compounds[0]} (NO STOP)', 'type': '0-STOP',
                'pit_laps': [], 'pit_lap_str': 'NONE', 'schedule': [],
                'starting_compound': compounds[0]
            })
            return result

        bounds = self._build_bounds(n_stops)
        # Check feasibility
        if any(lo >= hi for lo, hi in bounds):
            return None

        de_result = differential_evolution(
            self._objective, bounds, args=(compounds,),
            maxiter=self.DE_MAXITER, popsize=self.DE_POPSIZE,
            tol=self.DE_TOL, seed=42, polish=False,
            integrality=[True] * n_stops           # treat as integer variables
        )

        pit_laps = sorted([int(round(v)) for v in de_result.x])
        schedule = [(pit_laps[i], compounds[i + 1]) for i in range(n_stops)]
        log = self.simulator.simulate_race(schedule, starting_compound=compounds[0])
        result = self.evaluator.evaluate(log, pit_laps)
        pit_str = ', '.join(f'L{p}' for p in pit_laps)
        result.update({
            'name': name, 'type': type_label, 'pit_laps': pit_laps,
            'pit_lap_str': pit_str, 'schedule': schedule,
            'starting_compound': compounds[0]
        })
        return result

    # ─── Main entry point ─────────────────────────────────────────────────
    def optimize(self):
        print(f"\n{'='*80}")
        print(f"  STEP 4: MODEL-DRIVEN STRATEGY SEARCH  ({('WET' if is_wet else 'DRY')})")
        print(f"  Differential Evolution + auto-generated compound combos")
        print(f"  Mandatory Stops: {self.mandatory_stops} | "
              f"Two Compounds Required: {'YES' if self.must_use_two_compounds else 'NO'}")
        print(f"{'='*80}")

        # Choose the compound pool based on conditions
        if is_wet:
            pool = ['INTERMEDIATE', 'WET']
        else:
            pool = ['SOFT', 'MEDIUM', 'HARD']

        # Determine which stop counts to explore
        stop_range_lo = self.mandatory_stops
        stop_range_hi = 3  # max stops we consider

        print(f"\n  Compound pool:  {pool}")
        print(f"  Stop range:     {stop_range_lo} – {stop_range_hi}")
        print(f"  Historical: {'' if self.has_1stop else ''} 1-stop | "
              f"{'' if self.has_2stop else ''} 2-stop | "
              f"{'' if self.has_3stop else ''} 3-stop")

        # ── Generate & evaluate all combos per stop-count tier ──
        tier_results = {}  # {n_stops: [results]}

        for n_stops in range(stop_range_lo, stop_range_hi + 1):
            n_stints = n_stops + 1   # stints = stops + 1
            combos = self._generate_compound_combos(
                pool, n_stints, must_diverse=self.must_use_two_compounds)

            label = f'{n_stops}-STOP' if n_stops > 0 else '0-STOP (Sprint)'
            print(f"\n  {'─'*60}")
            print(f"  Searching {label}: {len(combos)} compound combos")
            print(f"  Optimiser: Differential Evolution "
                  f"(pop={self.DE_POPSIZE}, gen={self.DE_MAXITER})")
            print(f"  {'─'*60}")

            results = []
            for comps in combos:
                t0 = time.time()
                r = self._optimise_combo(comps)
                elapsed = time.time() - t0
                if r:
                    results.append(r)
                    cname = r['name']
                    print(f"     {cname:<35} Pits={r['pit_lap_str']:<18} "
                          f"Total={r['total_race_time']:>8.1f}s "
                          f"Avg={r['avg_lap_time']:.2f}s ({elapsed:.1f}s)")
            results.sort(key=lambda x: x['total_race_time'])
            tier_results[n_stops] = results

        # ── Selection logic ──────────────────────────────────────────────
        primary = None
        alternative = None

        # Collect non-empty tiers in ascending stop order
        eligible_tiers = [(n, tier_results[n]) for n in sorted(tier_results)
                          if tier_results[n]]

        if eligible_tiers:
            tier_name = lambda n: f"{n}-stop"
            # Primary = best from lowest eligible tier
            pn, pt = eligible_tiers[0]
            primary = pt[0]
            primary['selection_reason'] = (f"Best {tier_name(pn)} "
                                           f"(mandatory={self.mandatory_stops})")
            # Alternative = best from next tier, or 2nd best same tier
            if len(eligible_tiers) > 1:
                an, at = eligible_tiers[1]
                alternative = at[0]
                alternative['selection_reason'] = f"Best {tier_name(an)} alternative"
            elif len(pt) > 1:
                alternative = pt[1]
                alternative['selection_reason'] = f"2nd best {tier_name(pn)}"

        # Make sure alternative is truly different
        if (alternative and primary and
                alternative['name'] == primary['name'] and
                alternative['pit_lap_str'] == primary['pit_lap_str']):
            alternative = None
            all_remaining = [r for tier in tier_results.values() for r in tier]
            for r in all_remaining:
                if (r['name'] != primary['name'] or
                        r['pit_lap_str'] != primary['pit_lap_str']):
                    alternative = r
                    alternative['selection_reason'] = "Next best different strategy"
                    break

        # ── Full rankings ────────────────────────────────────────────────
        all_results = [r for tier in tier_results.values() for r in tier]
        all_results.sort(key=lambda x: x['total_race_time'])

        print(f"\n{'='*80}")
        print(f"  FULL STRATEGY RANKING (by Total Race Time)")
        print(f"{'='*80}")
        print(f"  {'#':>3}  {'Strategy':<35} {'Type':<7} {'Pits':<18} "
              f"{'Total':>9} {'Avg Lap':>9} {'Std':>7}")
        print(f"  {'─'*92}")

        for i, r in enumerate(all_results, 1):
            tag = ""
            if primary and r['name'] == primary['name'] and r['pit_lap_str'] == primary['pit_lap_str']:
                tag = " ← PRIMARY"
            elif alternative and r['name'] == alternative['name'] and r['pit_lap_str'] == alternative['pit_lap_str']:
                tag = " ← ALT"
            print(f"  {i:>3}  {r['name']:<35} {r['type']:<7} {r['pit_lap_str']:<18} "
                  f"{r['total_race_time']:>8.1f}s {r['avg_lap_time']:>8.2f}s "
                  f"±{r['lap_time_std']:.2f}{tag}")

        return primary, alternative


# ═══════════════════════════════════════════════════════════════════════════════
# RUN OPTIMIZATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print(f"  INITIALIZING | {TRACK} | {track_condition_str} | P{starting_position}")
print(f"  {initial_track_temp}°C | {initial_humidity}%")
print("=" * 80)

simulator = RaceSimulator(model, scaler, FEATURE_COLS, predicted_temps, predicted_hums)
evaluator = StrategyEvaluator()
optimizer = DualStrategyOptimizer(
    simulator, evaluator, pit_windows_by_category,
    HAS_1STOP, HAS_2STOP, HAS_3STOP,
    mandatory_stops=mandatory_stops,
    must_use_two_compounds=must_use_two_compounds
)

primary_strategy, alt_strategy = optimizer.optimize()


# ═══════════════════════════════════════════════════════════════════════════════
# FINAL OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════
def run_final_sim(strategy):
    if strategy is None:
        return None, None
    log = simulator.simulate_race(strategy['schedule'],
                                  starting_compound=strategy['starting_compound'])
    result = evaluator.evaluate(log, strategy['pit_laps'])
    strategy.update(result)
    return strategy, log


def print_strategy_card(label, emoji, strategy):
    if strategy is None:
        print(f"\n  {emoji} {label}: No viable strategy found")
        return
    print(f"\n  {emoji} {label}")
    print(f"  {'─'*50}")
    print(f"  Strategy:      {strategy['name']}")
    print(f"  Type:          {strategy['type']}")
    print(f"  Pit Stop(s):   {strategy['pit_lap_str']}")
    print(f"  Reason:        {strategy.get('selection_reason', 'N/A')}")
    print(f"  Total Time:    {strategy['total_race_time']:.1f}s "
          f"({strategy['total_race_time']/60:.1f} min)")
    print(f"  Avg Lap:       {strategy['avg_lap_time']:.2f}s")
    print(f"  Consistency:   ±{strategy['lap_time_std']:.2f}s")
    print(f"  Worst Lap:     {strategy['worst_lap']:.2f}s")
    print(f"  Deg Penalty:   {strategy['deg_penalty']:.2f}s")


primary_strategy, primary_log = run_final_sim(primary_strategy)
alt_strategy, alt_log = run_final_sim(alt_strategy)

print(f"\n{'='*80}")
print(f"  🏁 RACE STRATEGY RECOMMENDATION")
print(f"  {TRACK} Grand Prix | {track_condition_str} | P{starting_position}")
print(f"  {initial_track_temp}°C | {initial_humidity}% humidity")
print(f"{'='*80}")

print_strategy_card("PRIMARY STRATEGY", "🥇", primary_strategy)
print_strategy_card("ALTERNATIVE STRATEGY", "🥈", alt_strategy)

if primary_strategy and alt_strategy:
    time_diff = alt_strategy['total_race_time'] - primary_strategy['total_race_time']
    print(f"\n    Primary is {abs(time_diff):.1f}s "
          f"{'faster' if time_diff > 0 else 'slower'} than alternative")

print(f"{'='*80}")


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION — Side-by-side Primary vs Alternative
# ═══════════════════════════════════════════════════════════════════════════════
print("\n  Generating visualization...")

has_alt = alt_strategy is not None and alt_log is not None
n_strat = 2 if has_alt else 1

fig = plt.figure(figsize=(24, 34 if has_alt else 24))
fig.patch.set_facecolor('#FAFAFA')

if has_alt:
    gs = gridspec.GridSpec(5, 2, hspace=0.45, wspace=0.30,
                           left=0.07, right=0.95, top=0.94, bottom=0.03)
else:
    gs = gridspec.GridSpec(4, 2, hspace=0.45, wspace=0.30,
                           left=0.07, right=0.95, top=0.94, bottom=0.03)

title_parts = [f"F1 Strategy — {TRACK} GP | {track_condition_str} | P{starting_position} | "
               f"{initial_track_temp}°C / {initial_humidity}%"]
if primary_strategy:
    title_parts.append(f"Primary: {primary_strategy['name']} ({primary_strategy['pit_lap_str']}) — "
                       f"{primary_strategy['total_race_time']:.1f}s")
if alt_strategy:
    title_parts.append(f"Alt: {alt_strategy['name']} ({alt_strategy['pit_lap_str']}) — "
                       f"{alt_strategy['total_race_time']:.1f}s")

fig.suptitle('\n'.join(title_parts), fontsize=11, fontweight='bold', y=0.99,
             linespacing=1.6)


# ── 1. Training Loss ──
ax1 = fig.add_subplot(gs[0, 0])
ep_range = range(1, len(tr_losses) + 1)
ax1.plot(ep_range, tr_losses, color=COLORS['train'], alpha=0.7, lw=1.2, label='Train')
ax1.plot(ep_range, va_losses, color=COLORS['val'], alpha=0.7, lw=1.2, label='Val')
ax1.axvline(best_epoch + 1, color='green', ls='--', alpha=0.4,
            label=f'Best ep {best_epoch+1}')
ax1.set_xlabel('Epoch', fontsize=9)
ax1.set_ylabel('Loss (MSE)', fontsize=9)
ax1.set_title('Model Training', fontsize=11, pad=8)
ax1.legend(fontsize=7, loc='upper right')
ax1.set_yscale('log')

# ── 2. Predictions vs Actual ──
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(va_arr, vp, alpha=0.3, s=6, c=COLORS['train'])
lims = [min(va_arr.min(), vp.min()) - 1, max(va_arr.max(), vp.max()) + 1]
ax2.plot(lims, lims, 'r--', alpha=0.5, lw=1)
ax2.set_xlabel('Actual (s)', fontsize=9)
ax2.set_ylabel('Predicted (s)', fontsize=9)
ax2.set_title(f'Prediction (MAE={mae:.2f}s, RMSE={rmse:.2f}s)', fontsize=11, pad=8)
ax2.set_xlim(lims)
ax2.set_ylim(lims)

# ── 3. Weather Forecast ──
ax_w = fig.add_subplot(gs[1, 0])
laps_x = range(1, PREDICT_LAPS + 1)
ln1 = ax_w.plot(laps_x, predicted_temps, color=COLORS['temp'], lw=2, label='Track Temp (°C)')
ax_w.set_xlabel('Lap', fontsize=9)
ax_w.set_ylabel('Temperature (°C)', fontsize=9, color=COLORS['temp'])
ax_w.tick_params(axis='y', labelcolor=COLORS['temp'])
if primary_strategy:
    for plap in primary_strategy['pit_laps']:
        ax_w.axvline(plap, color=COLORS['primary'], ls='--', alpha=0.4, lw=1)
if alt_strategy:
    for plap in alt_strategy['pit_laps']:
        ax_w.axvline(plap, color=COLORS['alternative'], ls=':', alpha=0.4, lw=1)
ax_w2 = ax_w.twinx()
ln2 = ax_w2.plot(laps_x, predicted_hums, color=COLORS['humidity'], lw=2, ls='--',
                 label='Humidity (%)')
ax_w2.set_ylabel('Humidity (%)', fontsize=9, color=COLORS['humidity'])
ax_w2.tick_params(axis='y', labelcolor=COLORS['humidity'])
lns = ln1 + ln2
ax_w.legend(lns, [l.get_label() for l in lns], fontsize=7, loc='upper right')
ax_w.set_title('Weather Forecast (dashed=Primary pits, dotted=Alt pits)',
               fontsize=10, pad=8)

# ── 4. Tyre Age Comparison ──
ax_ta = fig.add_subplot(gs[1, 1])
if primary_log is not None:
    for comp in primary_log['Compound'].unique():
        mask = primary_log['Compound'] == comp
        color = COMPOUND_COLORS.get(comp, '#888')
        ax_ta.plot(primary_log.loc[mask, 'Lap'], primary_log.loc[mask, 'TyreAge'],
                   color=color, lw=2.5, label=f'{comp.title()} (P)')
if alt_log is not None:
    for comp in alt_log['Compound'].unique():
        mask = alt_log['Compound'] == comp
        color = COMPOUND_COLORS.get(comp, '#888')
        ax_ta.plot(alt_log.loc[mask, 'Lap'], alt_log.loc[mask, 'TyreAge'],
                   color=color, lw=1.5, ls='--', alpha=0.7,
                   label=f'{comp.title()} (A)')
if primary_strategy:
    for plap in primary_strategy['pit_laps']:
        ax_ta.axvline(plap, color=COLORS['primary'], ls='--', alpha=0.4, lw=1)
ax_ta.set_xlabel('Lap', fontsize=9)
ax_ta.set_ylabel('Tyre Age', fontsize=9)
ax_ta.set_title('Tyre Age (P=Primary, A=Alt)', fontsize=10, pad=8)
ax_ta.legend(fontsize=7, loc='upper left', ncol=2)


# ── Helper: F1-style tyre life strategy chart ──
def plot_strategy_chart(ax, race_log, strategy, label):
    """
    Draws an F1-game-style tyre life chart:
    - Y axis = Tyre Life % (100% = fresh, decreasing)
    - Each stint is a colored degradation line
    - Vertical dashed lines at pit stops with cumulative time labels
    - Right-side axis shows lap times at stint boundaries
    """
    ax.set_facecolor('#1A1A2E')

    n_laps = race_log['Lap'].max()
    pit_laps = strategy['pit_laps']

    # Build stint info
    stints = []
    stint_start = 1
    compounds_used = []

    for i, plap in enumerate(pit_laps):
        stint_laps = race_log[(race_log['Lap'] >= stint_start) & (race_log['Lap'] < plap)]
        if len(stint_laps) > 0:
            comp = stint_laps['Compound'].iloc[0]
            stints.append({
                'start': stint_start, 'end': plap - 1,
                'compound': comp, 'laps': stint_laps,
                'n_laps': plap - stint_start
            })
            compounds_used.append(comp)
        stint_start = plap

    # Last stint
    last_laps = race_log[race_log['Lap'] >= stint_start]
    if len(last_laps) > 0:
        comp = last_laps['Compound'].iloc[0]
        stints.append({
            'start': stint_start, 'end': n_laps,
            'compound': comp, 'laps': last_laps,
            'n_laps': n_laps - stint_start + 1
        })
        compounds_used.append(comp)

    # Draw each stint as a tyre life degradation line
    for stint in stints:
        comp = stint['compound']
        color = COMPOUND_COLORS.get(comp, '#888888')
        s_start = stint['start']
        s_end = stint['end']
        n = stint['n_laps']
        laps_in_stint = stint['laps']

        # Calculate tyre life % based on grip index
        x_vals = []
        y_vals = []
        for _, row in laps_in_stint.iterrows():
            lap = row['Lap']
            age = row['TyreAge']
            gi = grip_index(age, comp, row.get('Humidity', 50))
            life_pct = gi * 100.0  # grip index as percentage
            x_vals.append(lap)
            y_vals.append(life_pct)

        if not x_vals:
            continue

        # Draw the degradation line (thick, colored)
        ax.plot(x_vals, y_vals, color=color, lw=3.5, solid_capstyle='round', zorder=5)

        # Fill area under the line with transparent color
        ax.fill_between(x_vals, 0, y_vals, color=color, alpha=0.12, zorder=2)

        # Stint label (compound name + number of laps) in the middle of the stint
        mid_lap = (s_start + s_end) / 2
        mid_idx = len(y_vals) // 2
        mid_y = y_vals[mid_idx] if mid_idx < len(y_vals) else 50

        # Background box for stint label
        ax.text(mid_lap, mid_y * 0.5, f'{n}',
                fontsize=14, fontweight='bold', ha='center', va='center',
                color='white', alpha=0.9,
                bbox=dict(boxstyle='round,pad=0.3', fc=color, ec='none', alpha=0.7),
                zorder=8)

    # Draw pit stop vertical lines with time labels
    for i, plap in enumerate(pit_laps):
        ax.axvline(plap, color='white', ls='--', lw=1.5, alpha=0.7, zorder=6)

        # Calculate cumulative time at pit lap
        pit_data = race_log[race_log['Lap'] == plap]
        if len(pit_data) > 0:
            cum_time = pit_data['Cumulative'].values[0]
            mins = int(cum_time // 60)
            secs = cum_time % 60
            time_str = f'{mins}:{secs:06.3f}'

            ax.text(plap, 103, time_str,
                    fontsize=8, fontweight='bold', ha='center', va='bottom',
                    color='white',
                    bbox=dict(boxstyle='round,pad=0.2', fc='#333333',
                              ec='white', alpha=0.9, lw=0.5),
                    zorder=10)

    # Horizontal reference lines
    for pct in [25, 50, 75]:
        ax.axhline(pct, color='white', ls=':', lw=0.5, alpha=0.25, zorder=1)
    ax.axhline(50, color='white', ls='--', lw=0.7, alpha=0.35, zorder=1,
               label='50% life')

    # Right-side axis: lap times at stint boundaries
    ax_r = ax.twinx()
    boundary_laps = [1] + pit_laps + [n_laps]
    for blap in boundary_laps:
        row = race_log[race_log['Lap'] == blap]
        if len(row) > 0:
            lt = row['Time'].values[0]
            # Skip pit laps (inflated time) for right axis
            if not row['Pitted'].values[0]:
                ax_r.plot(blap, lt, 'o', color='white', ms=3, alpha=0.6, zorder=4)

    # Set right axis range from clean lap times
    clean = race_log[~race_log['Pitted']]
    if len(clean) > 0:
        lt_min = clean['Time'].min() - 1
        lt_max = clean['Time'].max() + 1
        ax_r.set_ylim(lt_min, lt_max)
        ax_r.set_ylabel('LAP\nTIME', fontsize=7, color='#AAAAAA', rotation=0,
                        labelpad=15, va='center')
        # Show a few lap time ticks
        tick_vals = np.linspace(lt_min, lt_max, 5)
        ax_r.set_yticks(tick_vals)
        ax_r.set_yticklabels([f'{v:.0f}s' if v < 200 else '' for v in tick_vals],
                             fontsize=7, color='#AAAAAA')
    ax_r.tick_params(axis='y', colors='#AAAAAA', length=3)
    ax_r.spines['right'].set_color('#444444')

    # Y axis styling
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'],
                       fontsize=8, color='#CCCCCC')
    ax.set_ylabel('TYRE LIFE', fontsize=9, color='#CCCCCC', fontweight='bold')

    # X axis styling
    ax.set_xlim(0, n_laps + 1)
    ax.set_xlabel('', fontsize=0)  # Hide, we'll add PIT LAP label
    ax.tick_params(axis='x', colors='#CCCCCC', labelsize=8)

    # Bottom label
    ax.text(0.5, -0.08, 'PIT LAP', transform=ax.transAxes,
            fontsize=8, color='#CCCCCC', ha='center', fontweight='bold')

    # Legend — compound colors
    legend_handles = []
    seen = set()
    for stint in stints:
        c = stint['compound']
        if c not in seen:
            seen.add(c)
            legend_handles.append(
                plt.Line2D([0], [0], color=COMPOUND_COLORS.get(c, '#888'),
                           lw=4, label=c.title()))
    ax.legend(handles=legend_handles, fontsize=7, loc='upper right',
              facecolor='#1A1A2E', edgecolor='#444444', labelcolor='white',
              framealpha=0.9)

    # Title
    ax.set_title(label, fontsize=10, pad=10, color='white', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.4', fc='#1A1A2E',
                           ec='#444444', alpha=0.95))

    # Border styling
    for spine in ax.spines.values():
        spine.set_color('#444444')
        spine.set_linewidth(0.8)


# ── 5. PRIMARY Strategy Chart ──
if primary_strategy and primary_log is not None:
    ax_p = fig.add_subplot(gs[2, :])
    plot_strategy_chart(ax_p, primary_log, primary_strategy,
                        f'PRIMARY ({primary_strategy["type"]}): '
                        f'{primary_strategy["name"]} ({primary_strategy["pit_lap_str"]})')

# ── 6. ALTERNATIVE Strategy Chart ──
if has_alt:
    ax_a = fig.add_subplot(gs[3, :])
    plot_strategy_chart(ax_a, alt_log, alt_strategy,
                        f'ALTERNATIVE ({alt_strategy["type"]}): '
                        f'{alt_strategy["name"]} ({alt_strategy["pit_lap_str"]})')

# ── 7. Summary Box ──
summary_row = 4 if has_alt else 3
ax_s = fig.add_subplot(gs[summary_row, :])
ax_s.axis('off')

# Primary summary
if primary_strategy:
    pri_text = (
        f"PRIMARY STRATEGY\n"
        f"{'─'*34}\n"
        f"Strategy:    {primary_strategy['name']}\n"
        f"Type:        {primary_strategy['type']}\n"
        f"Pit Stop(s): {primary_strategy['pit_lap_str']}\n"
        f"Reason:      {primary_strategy.get('selection_reason', 'N/A')}\n"
        f"\n"
        f"Total Time:  {primary_strategy['total_race_time']:.1f}s "
        f"({primary_strategy['total_race_time']/60:.1f}m)\n"
        f"Avg Lap:     {primary_strategy['avg_lap_time']:.2f}s\n"
        f"Consistency: +/-{primary_strategy['lap_time_std']:.2f}s\n"
        f"Worst Lap:   {primary_strategy['worst_lap']:.2f}s\n"
        f"Deg Penalty: {primary_strategy['deg_penalty']:.2f}s"
    )
    ax_s.text(0.02, 0.92, pri_text, transform=ax_s.transAxes,
              fontsize=8.5, verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#E3F2FD',
                        edgecolor=COLORS['primary'], alpha=0.9, lw=2))

# Alternative summary
if alt_strategy:
    # Truncate long strategy names for display
    alt_name_display = alt_strategy['name']
    if len(alt_name_display) > 30:
        alt_name_display = alt_name_display[:28] + '..'

    alt_text = (
        f"ALTERNATIVE STRATEGY\n"
        f"{'─'*34}\n"
        f"Strategy:    {alt_name_display}\n"
        f"Type:        {alt_strategy['type']}\n"
        f"Pit Stop(s): {alt_strategy['pit_lap_str']}\n"
        f"Reason:      {alt_strategy.get('selection_reason', 'N/A')}\n"
        f"\n"
        f"Total Time:  {alt_strategy['total_race_time']:.1f}s "
        f"({alt_strategy['total_race_time']/60:.1f}m)\n"
        f"Avg Lap:     {alt_strategy['avg_lap_time']:.2f}s\n"
        f"Consistency: +/-{alt_strategy['lap_time_std']:.2f}s\n"
        f"Worst Lap:   {alt_strategy['worst_lap']:.2f}s\n"
        f"Deg Penalty: {alt_strategy['deg_penalty']:.2f}s"
    )
    ax_s.text(0.55, 0.92, alt_text, transform=ax_s.transAxes,
              fontsize=8.5, verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF3E0',
                        edgecolor=COLORS['alternative'], alpha=0.9, lw=2))

# Time difference note
if primary_strategy and alt_strategy:
    td = alt_strategy['total_race_time'] - primary_strategy['total_race_time']
    note = (f"Primary is {abs(td):.1f}s {'faster' if td > 0 else 'slower'} "
            f"than Alternative  |  Model MAE: {mae:.3f}s")
    ax_s.text(0.5, -0.05, note, transform=ax_s.transAxes,
              fontsize=10, fontweight='bold', ha='center',
              color=COLORS['good'] if td > 0 else COLORS['val'],
              bbox=dict(boxstyle='round,pad=0.3', fc='white',
                        ec=COLORS['good'] if td > 0 else COLORS['val'], alpha=0.9))

plt.savefig('f1_strategy_optimization.png', dpi=200, bbox_inches='tight',
            facecolor='#FAFAFA')
plt.show()
print("\n   Saved: f1_strategy_optimization.png")

print(f"\n{'='*80}")
print("   COMPLETE")

print(f"{'='*80}")

