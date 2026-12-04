import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from util import (
    nasa_loss, local_feature_importance, create_windows,
    mc_dropout_predict, scale_interval, trajectory_stability,
    calculate_predictive_maintenance_cost, calculate_fixed_interval_maintenance_cost,
    calculate_perfect_maintenance_cost, aircraft_replacement_recommendation
)
import itertools
import json
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import plotly.graph_objects as go

feature_cols = [2, 3, 4, 6, 7, 8, 11, 12, 13, 15, 16, 17, 18, 19, 21, 24, 25]
feature_cols = [str(index) for index in feature_cols]

MODEL_FILE = 'best_config_model.keras'  # calibration.json must come from this model
RUL_CAP = 125
Z_99 =  2.326  # one-sided 99% safety buffer on the prediction

# (minimum cycles until replacement, status, color), checked top to bottom.
# Cycles until replacement = predicted RUL minus the safety buffer ('Replace In').
STATUS_LEVELS = [
    # Replace In tops out near RUL_CAP minus the ~35-cycle buffer (about 90), so levels fit in 25-90
    (70, 'Healthy', '#2e7d32'),    # green
    (55, 'Watch', '#7cb342'),      # light green
    (40, 'Plan', '#f9a825'),       # yellow
    (25, 'Worn', '#ef6c00'),       # orange
    (0, 'Critical', '#c62828'),    # red
]
STATUS_COLORS = {status: color for _, status, color in STATUS_LEVELS}
CRITICAL_THRESHOLD = STATUS_LEVELS[-2][0]  # below this many cycles to replacement = Critical


def health_status(replace_in):
    for threshold, status, _ in STATUS_LEVELS:
        if replace_in >= threshold:
            return status
    return 'Critical'


# Stability = std (in cycles) of the recent predictions around a steady 1-per-cycle decline
STABILITY_LEVELS = [
    (5, 'Stable', '#2e7d32'),
    (10, 'Somewhat jumpy', '#f9a825'),
    (float('inf'), 'Unstable', '#c62828'),
]


def stability_label(score):
    for limit, label, color in STABILITY_LEVELS:
        if score <= limit:
            return label, color


@st.cache_resource
def load_model():

    # return tf.keras.models.load_model(
    #     'single_lstm_64.keras',
    #     custom_objects={'nasa_loss': nasa_loss}
    # )
    return tf.keras.models.load_model(
        MODEL_FILE,
        custom_objects={'nasa_loss': nasa_loss}
    )


@st.cache_data
def load_data():

    test = pd.read_csv('test.csv')
    rul = pd.read_csv('rul.csv')
    # rul.csv has one row per test engine, in engine order (engine 1 first)
    true_rul = rul['0'].to_numpy()
    return test, true_rul


@st.cache_data
def load_calibration():
    """Band scale factor from the calibration step in preprocess.ipynb, or None if missing."""
    try:
        with open('calibration.json') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


@st.cache_data
def build_fleet_table(_model, test, true_rul, interval_scale):
    """Predict every engine in one batch and compute its maintenance metrics."""

    # Predict on every sliding window for every engine...
    windows, _, window_index = create_windows(test, feature_cols)
    window_index['predicted_rul'] = _model.predict(windows, batch_size=1024, verbose=0).flatten()

    # ...but only report each engine's latest window (rows stay in engine order)
    latest = window_index.groupby('engine').tail(1).index.to_numpy()
    raw_predictions = window_index.loc[latest, 'predicted_rul'].to_numpy()

    # MC dropout uncertainty on each engine's latest window
    uncertainty = scale_interval(mc_dropout_predict(_model, windows[latest]), interval_scale)

    rmse = root_mean_squared_error(np.clip(true_rul, 0, RUL_CAP), raw_predictions)
    nasa = nasa_loss(np.clip(true_rul, 0, RUL_CAP), raw_predictions)
    mae = mean_absolute_error(np.clip(true_rul, 0, RUL_CAP), raw_predictions)
    margin = Z_99 * rmse

    age = test.groupby('engine').size()
    predicted_rul = np.maximum(0, np.floor(raw_predictions)).astype(int)
    replace_in = np.maximum(0, np.floor(predicted_rul - margin)).astype(int)

    engine_ids = age.index.to_numpy()

    fleet = pd.DataFrame({
        # Arbitrary pairing: engines 1-2 go on aircraft 1, engines 3-4 on aircraft 2, etc.
        'Aircraft': [f'AC-{(e - 1) // 2 + 1:03d}' for e in engine_ids],
        'Engine': engine_ids,
        'Age (cycles)': age.to_numpy(),
        'Predicted RUL': predicted_rul,
        'RUL Low (90%)': np.maximum(0, np.floor(uncertainty['mc_lower'])).astype(int),
        'RUL High (90%)': np.maximum(0, np.floor(uncertainty['mc_upper'])).astype(int),
        'Wear (%)': 100 * age.to_numpy() / (age.to_numpy() + predicted_rul),
        'Status': [health_status(r) for r in replace_in],
        'Replace In (cycles)': replace_in,
        'Replace By Cycle': age.to_numpy() + replace_in,
        # 'Actual RUL': true_rul,
    })

    fleet = fleet.sort_values(['Replace In (cycles)', 'Engine']).reset_index(drop=True)
    return fleet, rmse, margin, window_index, mae

# @st.cache_data
# def calculate_missed_cycles(_model, test, true_rul, interval_scale):
#     windows, _, window_index = create_windows(test, feature_cols)
#     window_index['predicted_rul'] = _model.preict(windows, batch_size=1024, verbose=0).flatten()
#     latest = window_index.groupby('engine').tail(1).index.to_numpy()
#     raw_preds = window_index.loc[latest, 'predicted_rul'].to_numpy()



@st.cache_data
def engine_uncertainty(_model, _test, engine_id, interval_scale):
    """Calibrated MC dropout band for every window of one engine (cached per engine)."""
    engine_data = _test[_test['engine'] == engine_id]
    windows, _, window_index = create_windows(engine_data, feature_cols)
    band = scale_interval(mc_dropout_predict(_model, windows), interval_scale)
    return pd.concat([window_index, band], axis=1)


model = load_model()
test, true_rul = load_data()
calibration = load_calibration()
interval_scale = calibration['interval_scale'] if calibration else 1.0
fleet, rmse, margin, index, mae = build_fleet_table(model, test, true_rul, interval_scale)


st.title('Engine Degradation Predictor')

# ---------------------------------------------------------------- Fleet overview
st.header('Fleet Overview')

col1, col2, col3, col4 = st.columns(4)
col1.metric('Engines', len(fleet))
col2.metric('Replace Now', int((fleet['Replace In (cycles)'] == 0).sum()))
col3.metric('Critical', int((fleet['Status'] == 'Critical').sum()))
col4.metric('Safety Buffer', f'{margin:.0f} cycles')

st.caption(
    f'Replacement dates subtract a {margin:.0f}-cycle safety buffer '
    f'(2.326 × model RMSE of {rmse:.1f}) from the predicted RUL. '
    'Actual RUL is shown for hindsight comparison only.'
)
if calibration and calibration.get('model') != MODEL_FILE:
    st.warning(
        f'calibration.json was not made from {MODEL_FILE}, so the uncertainty bands may be wrong. '
        'Run the calibration cell in preprocess.ipynb.'
    )

status_filter = st.multiselect(
    'Show statuses:',
    options=list(STATUS_COLORS),
    default=list(STATUS_COLORS),
)
shown = fleet[fleet['Status'].isin(status_filter)]
shown = shown.drop(columns=['RUL Low (90%)', 'RUL High (90%)'])

styled = shown.style.map(
    lambda s: f'color: {STATUS_COLORS[s]}; font-weight: 600',
    subset=['Status'],
)



st.dataframe(
    styled,
    hide_index=True,
    use_container_width=True,
    # Short labels + 'small' widths so all columns fit without horizontal scrolling;
    # the full meaning is in each column's hover tooltip.
    column_config={
        'Aircraft': st.column_config.TextColumn('Aircraft', width='small'),
        'Engine': st.column_config.NumberColumn('Engine', width='small'),
        'Age (cycles)': st.column_config.NumberColumn(
            'Age', width='small', help='Age (cycles)'
        ),
        'Predicted RUL': st.column_config.NumberColumn(
            'Pred. RUL', width='small', help='Predicted remaining useful life (cycles)'
        ),
        'Wear (%)': st.column_config.ProgressColumn(
            'Wear', format='%.0f%%', min_value=0, max_value=100, width='small',
            help='Age as a share of estimated total life'
        ),
        'Status': st.column_config.TextColumn('Status', width='small'),
        'Replace In (cycles)': st.column_config.NumberColumn(
            'Replace In', width='small', help='Cycles until replacement (predicted RUL minus safety buffer)'
        ),
        'Replace By Cycle': st.column_config.NumberColumn(
            'Replace By', width='small', help='Engine age (cycles) at which to replace'
        ),
    },
)

st.divider()

st.header('Fleet Maintenance Cost Calculator')

col1, col2, col3 = st.columns(3)
labor_cost = col1.number_input('Labor Cost ($/hr)', value=231)
fix_time = col2.number_input('Time to Fix (hrs)', value=5.5)
aircraft_ev = col3.number_input('Aircraft Economic Value ($/hr)', value=4800)
col1, col2, col3 = st.columns(3)
engine_cost = col1.number_input(
    'Engine Cost ($)',
    help='Cost spread over the engine\'s life to price wasted cycles. If engines are '
         'overhauled rather than scrapped, use the overhaul (shop visit) cost instead.',

    value=5700000
)
fixed_interval = col2.number_input(
    'Fixed Interval (cycles)',
    min_value=1,
    value=125,
    step=5,
    help='Replace every engine after this many cycles, whatever its condition.',
)
failure_premium = col3.number_input(
    'Failure Premium ($/failure)',
    value=20_000_000,
    help='Extra cost when an engine fails before its predictive replacement: secondary damage, '
         'unplanned downtime, cancellations, etc.',
)

# Each engine's actual total life (current age + true RUL), used to price costs in hindsight
true_rul_by_engine = pd.Series(true_rul, index=np.arange(1, len(true_rul) + 1))
fleet_true_rul = true_rul_by_engine.loc[fleet['Engine']].to_numpy()
engine_life = fleet['Age (cycles)'].to_numpy() + fleet_true_rul
# Life wasted per engine: true failure cycle minus recommended replacement cycle.
# Both are measured from the same age, so this is true RUL minus 'Replace In'.
# 0 or less means the engine fails before its recommended replacement.
missed_cycles = fleet_true_rul - fleet['Replace In (cycles)'].to_numpy()
predictive_failures = int((missed_cycles <= 0).sum())

predictive_cost = calculate_predictive_maintenance_cost(
    labor_cost,
    fix_time,
    aircraft_ev,
    engine_cost,
    engine_life,
    missed_cycles,
    failure_premium,
)

perfect_cost = calculate_perfect_maintenance_cost(
    labor_cost,
    fix_time,
    aircraft_ev,
    engine_cost,
    engine_life,
)

fixed_interval_cost = calculate_fixed_interval_maintenance_cost(
    labor_cost,
    fix_time,
    aircraft_ev,
    engine_cost,
    engine_life,
    fixed_interval,
)
early_failures = int((engine_life <= fixed_interval).sum())


def format_dollars(amount):
    sign = '-' if amount < 0 else ''
    amount = abs(amount)
    if amount >= 1e6:
        return f'{sign}${amount / 1e6:.2f}M'
    return f'{sign}${amount / 1e3:.2f}k'





col1, col2, col3 = st.columns(3)
col1.metric(
    'Fixed-Interval Cost',
    format_dollars(fixed_interval_cost),
    help='Cost over each engine\'s actual life of replacing it at the fixed interval.',
)
col2.metric(
    'Predictive Maint. Cost',
    format_dollars(predictive_cost),
    help=f'Replaces each engine {margin:.0f} cycles (the safety buffer) before its predicted failure. '
         'Wasted life uses each engine\'s true failure cycle; engines that fail first are '
         'charged the failure premium.',
)
col3.metric(
    'Perfect Foresight Cost',
    format_dollars(perfect_cost),
    help='Best case: every engine is replaced exactly one cycle before it fails.',
)

savings = fixed_interval_cost - predictive_cost
# Shown as the change in cost (negative = cheaper), so a saving gets a down arrow;
# 'inverse' colors that down arrow green and a cost increase red.
delta = f'{-100 * savings / fixed_interval_cost:.2f}%' if fixed_interval_cost > 0 else None

possible_savings = fixed_interval_cost - perfect_cost
if possible_savings > 0:
    captured = f'{100 * savings / possible_savings:.1f}%'
else:
    captured = 'N/A'  # perfect foresight saves nothing over the fixed interval

col1, col2, _ = st.columns(3)
col1.metric(
    'Predictive Savings vs. Fixed',
    format_dollars(savings),
    delta=delta,
    delta_color='inverse',
)
col2.metric(
    'Savings Captured vs. Fixed',
    captured,
    help='Predictive savings as a share of the savings perfect foresight would give over '
         'fixed-interval maintenance. 100% matches perfect foresight; negative means '
         'predictive costs more than fixed-interval.',
)

st.caption(
    f'Predictive maintenance wastes {missed_cycles[missed_cycles > 0].sum():,} cycles of engine life in total '
    f'(average {missed_cycles[missed_cycles > 0].mean():.1f} per engine replaced in time), and '
    f'{predictive_failures} of {len(fleet)} engines fail before their recommended replacement.'
)

if early_failures > 0:
    st.warning(
        f'At a {fixed_interval}-cycle interval, {early_failures} of {len(fleet)} engines '
        'to fail before their scheduled replacement. Fixed-interval failure costs are not modeled, so the '
        'fixed-interval cost is understated. Use a shorter interval for a fair comparison.'
    )
else:
    st.caption(
        f'At a {fixed_interval}-cycle interval, no engines fail before their '
        'scheduled replacement.'
    )

# ------------------------------------------------------- 3D savings explorer
st.subheader('Savings Explorer')

# Label -> (current input, value to build the axis around if the input is 0)
COST_INPUTS = {
    'Labor Cost ($/hr)': (labor_cost, 231),
    'Time to Fix (hrs)': (fix_time, 5.5),
    'Aircraft Economic Value ($/hr)': (aircraft_ev, 4800),
    'Engine Cost ($)': (engine_cost, 5_700_000),
    'Fixed Interval (cycles)': (fixed_interval, 125),
    'Failure Premium ($/failure)': (failure_premium, 20_000_000),
}
GRID_STEPS = 8  # points per axis

# Single-hue ramp for magnitude; blue/red around a gray zero if any savings are negative
SEQUENTIAL_SCALE = ['#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0f4a96']
DIVERGING_SCALE = ['#dc3c3d', '#b0b0b0', '#2370cd']


@st.cache_data
def savings_grid(axis_values, held_values, engine_life, missed_cycles):
    """
    Predictive savings and savings captured vs. fixed, at every combination of axis values.

    axis_values: {input label: list of values} for the three axes.
    held_values: {input label: value} for the inputs that aren't on an axis.
    """
    rows = []
    for combo in itertools.product(*axis_values.values()):
        point = dict(zip(axis_values, combo))
        values = {**held_values, **point}
        labor = values['Labor Cost ($/hr)']
        fix = values['Time to Fix (hrs)']
        ev = values['Aircraft Economic Value ($/hr)']
        engine = values['Engine Cost ($)']

        fixed = calculate_fixed_interval_maintenance_cost(
            labor, fix, ev, engine, engine_life, values['Fixed Interval (cycles)']
        )
        predictive = calculate_predictive_maintenance_cost(
            labor, fix, ev, engine, engine_life, missed_cycles, values['Failure Premium ($/failure)']
        )
        perfect = calculate_perfect_maintenance_cost(labor, fix, ev, engine, engine_life)

        point['savings'] = fixed - predictive
        point['captured'] = 100 * (fixed - predictive) / (fixed - perfect) if fixed > perfect else np.nan
        rows.append(point)
    return pd.DataFrame(rows)


def axis_range(label):
    """Values from 50% to 150% of the current input."""
    current, fallback = COST_INPUTS[label]
    center = current if current > 0 else fallback
    low, high = 0.5 * center, 1.5 * center
    if label == 'Fixed Interval (cycles)':
        # Stay below the shortest engine life: fixed-interval failures aren't priced, so longer
        # intervals would look cheaper than they are
        longest_safe = max(2, int(np.ceil(engine_life.min())) - 1)
        high = min(high, longest_safe)
        low = max(1, min(low, 0.5 * longest_safe))
    return np.linspace(low, high, GRID_STEPS).tolist()


labels = list(COST_INPUTS)
col1, col2, col3, col4 = st.columns(4)
x_label = col1.selectbox('X axis', labels, index=labels.index('Time to Fix (hrs)'))
y_options = [l for l in labels if l != x_label]
y_label = col2.selectbox(
    'Y axis', y_options,
    index=y_options.index('Engine Cost ($)') if 'Engine Cost ($)' in y_options else 0,
)
z_options = [l for l in y_options if l != y_label]
z_label = col3.selectbox(
    'Z axis', z_options,
    index=z_options.index('Fixed Interval (cycles)') if 'Fixed Interval (cycles)' in z_options else 0,
)
color_label = col4.selectbox('Color', ['Predictive Savings vs. Fixed', 'Savings Captured vs. Fixed'])

axes = [x_label, y_label, z_label]
held = {label: COST_INPUTS[label][0] for label in labels if label not in axes}
grid = savings_grid({label: axis_range(label) for label in axes}, held, engine_life, missed_cycles)

if color_label == 'Predictive Savings vs. Fixed':
    color_column, colorbar_title, tick_format = 'savings_m', 'Savings ($M)', '$,.4~r'
    grid['savings_m'] = grid['savings'] / 1e6
    grid['color_text'] = grid['savings'].map(format_dollars)
else:
    color_column, colorbar_title, tick_format = 'captured', 'Captured (%)', '.1f'
    grid = grid.dropna(subset=['captured'])
    grid['color_text'] = grid['captured'].map('{:.1f}%'.format)

if grid.empty:
    st.info('Perfect foresight saves nothing over the fixed interval here, so there is nothing to plot.')
else:
    has_negative = grid[color_column].min() < 0
    marker = dict(
        size=6,
        color=grid[color_column],
        colorscale=DIVERGING_SCALE if has_negative else SEQUENTIAL_SCALE,
        colorbar=dict(title=colorbar_title, tickformat=tick_format),
    )
    if has_negative:
        marker['cmid'] = 0

    explorer = go.Figure(go.Scatter3d(
        x=grid[x_label], y=grid[y_label], z=grid[z_label],
        mode='markers',
        marker=marker,
        customdata=grid[['color_text']],
        hovertemplate=(
            f'{x_label}: %{{x:,.5~r}}<br>{y_label}: %{{y:,.5~r}}<br>{z_label}: %{{z:,.5~r}}<br>'
            f'{color_label}: %{{customdata[0]}}<extra></extra>'
        ),
    ))
    explorer.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis_title=x_label, yaxis_title=y_label, zaxis_title=z_label,
            # Off-diagonal, so rows of points don't line up behind each other
            camera=dict(eye=dict(x=2.1, y=1.3, z=0.9)),
        ),
    )
    st.plotly_chart(explorer, use_container_width=True)
    st.caption(
        'Each axis runs from 50% to 150% of your input above (fixed interval stops before the first '
        'engine failure). Held at your inputs: '
        + ', '.join(f'{label} = {value:,}' for label, value in held.items()).replace('$', '\\$') + '.'
    )

st.divider()



# ------------------------------------------------- Aircraft replacement advice
st.header('Aircraft Replacement Recommendation')

aircraft_id = st.selectbox('Choose an aircraft:', sorted(fleet['Aircraft'].unique()))
aircraft_engines = fleet[fleet['Aircraft'] == aircraft_id].sort_values('Engine')

advice = aircraft_replacement_recommendation(
    [
        {'status': e['Status'], 'age': e['Age (cycles)'], 'predicted_rul': e['Predicted RUL']}
        for _, e in aircraft_engines.iterrows()
    ],
    engine_cost,
    labor_cost,
    fix_time,
    aircraft_ev,
)

if advice['any_critical']:
    st.caption(
        f"A critical engine grounds the aircraft now; replacing another engine in the same downtime "
        f"avoids a future downtime event worth {format_dollars(advice['downtime_cost'])}."
    )
else:
    st.caption(
        f"No critical engines. Replacing now needs its own downtime event "
        f"({format_dollars(advice['downtime_cost'])}), so both engines are evaluated together: "
        f"combined remaining life is worth {format_dollars(advice['combined_rul_value'])}."
    )

for col, (_, eng), rec in zip(st.columns(len(aircraft_engines)), aircraft_engines.iterrows(), advice['engines']):
    with col:
        st.markdown(
            f"**Engine {eng['Engine']}** · "
            f"<span style='color: {STATUS_COLORS[eng['Status']]}; font-weight: 600'>{eng['Status']}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Predicted RUL: {eng['Predicted RUL']} cycles")
        st.write(f"Value of remaining life: {format_dollars(rec['rul_value'])}")
        if rec['replace']:
            st.error(f"Replace now. {rec['reason']}")
        else:
            st.success(f"Keep flying. {rec['reason']}")

# Cycles until the sooner of the two engines turns Critical
check_back = aircraft_engines['Replace In (cycles)'].min() - CRITICAL_THRESHOLD


if True in [engine['replace'] for engine in advice['engines']]:
    st.error(f'GROUND {aircraft_id} NOW', title='Action Recommendation')
else:
    st.success(f'No action necessary, reevaluate in {check_back} cycles', title='Action Recommendation')

# ---------------------------------------------------------------- Engine detail
st.divider()
st.header('Engine Detail')

engine_input = st.number_input(
    f'Choose an engine (1-{len(fleet)}):',
    min_value=1,
    max_value=len(fleet),
    value='min'
)

engine = fleet[fleet['Engine'] == engine_input].iloc[0]
data = test[test['engine'] == engine_input]

# st.markdown(f'#### Current Engine Age: {engine["Age (cycles)"]} cycles')
# st.markdown(
#     f'#### Predicted Remaining Useful Life: {engine["Predicted RUL"]} cycles '
#     f'(90% range: {engine["RUL Low (90%)"]}–{engine["RUL High (90%)"]})'
# )
# st.markdown(f'#### Estimated Percent Wear: {engine["Wear (%)"]:.1f}%')
# st.progress(engine['Wear (%)'] / 100)

# st.markdown(
#     f'#### Engine Health: <span style="color:{STATUS_COLORS[engine["Status"]]}">'
#     f'{engine["Status"]}</span>',
#     unsafe_allow_html=True,
# )

# if engine['Replace In (cycles)'] > 0:
#     st.markdown(
#         f'#### Replace in {engine["Replace In (cycles)"]} cycles '
#         f'(cycle {engine["Replace By Cycle"]})'
#     )
# else:
#     st.markdown(
#         f'### <span style="color:{STATUS_COLORS["Critical"]}">'
#         'REPLACE ENGINE NOW, DO NOT USE</span>',
#         unsafe_allow_html=True,
#     )

col1, col2, col3 = st.columns(3)
col1.metric('Current Engine Age', f'{engine["Age (cycles)"]} cycles')
col2.metric('Estimated RUL', f'{engine["Predicted RUL"]} cycles')
col3.metric('90% RUL Range', f'{engine["RUL Low (90%)"]}–{engine["RUL High (90%)"]} cycles')



col1, col2, col3 = st.columns(3)
col1.metric('Engine Health', f'{engine["Status"]}')
col2.metric('Replace In', f'{engine["Replace In (cycles)"]} cycles')
col3.metric('Replacement Cycle', f'Cycle {engine["Replace By Cycle"]}' if engine["Replace In (cycles)"] > 0
            else "REPLACE NOW")

st.markdown(f'#### Estimated Percent Wear: {engine["Wear (%)"]:.1f}%')
st.progress(engine['Wear (%)'] / 100)

st.divider()
predictions = index[index['engine'] == engine_input].reset_index(drop=True)
band = engine_uncertainty(model, test, engine_input, interval_scale)

st.subheader('Cycles Until Replacement Over Time')

stability = trajectory_stability(predictions['cycle'], predictions['predicted_rul'])
if stability is None:
    st.markdown('#### Prediction Stability: not yet degrading (predictions near the 125-cycle cap)')
else:
    label, color = stability_label(stability)
    st.markdown(
        f'#### Prediction Stability: <span style="color:{color}">{label}</span> '
        f'(±{stability:.1f} cycles over the last 30 predictions)',
        unsafe_allow_html=True,
    )

# Plot cycles until replacement (predicted RUL minus the safety buffer, floored at 0),
# the same quantity the status levels use, so the Critical line sits at CRITICAL_THRESHOLD
def to_replace_in(rul):
    return np.maximum(0, rul - margin)


replace_in_upper = to_replace_in(band['mc_upper'])
replace_in_line = to_replace_in(predictions['predicted_rul'])

fig = go.Figure([
    go.Scatter(
        x=band['cycle'], y=replace_in_upper,
        mode='lines', line=dict(width=0), hoverinfo='skip', showlegend=False,
    ),
    go.Scatter(
        x=band['cycle'], y=to_replace_in(band['mc_lower']),
        mode='lines', line=dict(width=0), fill='tonexty',
        fillcolor='rgba(31, 119, 180, 0.2)', name='90% range (MC dropout)',
    ),
    go.Scatter(
        x=predictions['cycle'], y=replace_in_line,
        mode='lines', line=dict(color='#1f77b4'), name='Cycles until replacement',
    ),
])

fig.update_layout(
    xaxis_title='Cycle', yaxis_title='Cycles Until Replacement', hovermode='x unified'
)
fig.update_yaxes(range=[0, max(replace_in_upper.max(), replace_in_line.max()) + 5])

fig.add_hline(
    y=CRITICAL_THRESHOLD,
    line_color='red',
    annotation_text=f'Critical Point ({CRITICAL_THRESHOLD} cycles to replacement)',
    annotation_position='top left'
)

st.plotly_chart(fig, use_container_width=True)

if calibration:
    st.caption(
        f'Line and band are predicted RUL minus the {margin:.0f}-cycle safety buffer. '
        f'Shaded band: MC dropout range widened {interval_scale:.2f}× so that '
        f'{calibration["interval"]:.0%} of validation engines\' true RUL falls inside it '
        f'(uncalibrated, only {calibration["raw_coverage"]:.0%} did).'
    )
else:
    st.warning(
        'calibration.json not found: the shaded band is uncalibrated and too narrow. '
        'Run the calibration cell in preprocess.ipynb.'
    )

# st.subheader(f'Actual Remaining Useful Life: {engine["Actual RUL"]} cycles')
