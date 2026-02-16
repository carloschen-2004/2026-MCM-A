import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from time_to_empty_prediction import TTEPredictor

def figure_comprehensive_tte_prediction():
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], 
                          hspace=0.25, wspace=0.2)

    predictor = TTEPredictor()
    results = predictor.predict_all_scenarios()
    scenarios = list(results.keys())

    ax_main = fig.add_subplot(gs[0, :])

    tte_nominal = []
    ci_low = []
    ci_high = []
    colors = []
    tte_errors = []

    for scenario in scenarios:
        TTE, _ = predictor.analytical_tte(scenario)
        uncertainty = predictor.monte_carlo_uncertainty(scenario)
        ci_low.append(uncertainty['ci_95_low'])
        ci_high.append(uncertainty['ci_95_high'])
        ci_half_width = (uncertainty['ci_95_high'] - 
                         uncertainty['ci_95_low']) / 2
        tte_nominal.append(TTE)
        tte_errors.append(ci_half_width)
        colors.append(predictor.scenarios[scenario]['color'])

    y_pos = np.arange(len(scenarios))

    for i, (bar, color) in enumerate(zip(bars, colors)):
        ax_main.barh(y_pos[i] + 0.05, tte_nominal[i], height=0.55,
                    color=color, alpha=0.3, edgecolor='none')

    for i, (scenario, tte, err, color) in enumerate(zip(
        scenarios, tte_nominal, tte_errors, colors)):
        P_total = results[scenario]['Power']['Total'] * 1000  

    for spine in ax_main.spines.values():
        spine.set_linewidth(2)

    ax_soc = fig.add_subplot(gs[1, 0])

    for name, s in predictor.scenarios.items():
        TTE, P = predictor.analytical_tte(name)
        color = s['color']

        t = np.linspace(0, TTE * 1.05, 250)
        I = P['Total'] / predictor.V_nom
        SOC = 1.0 - (I / predictor.Q_nom) * t
        SOC = np.clip(SOC, 0, 1.0)

        ax_soc.plot(t, SOC, linewidth=2.8, label=name, 
                    color=color, alpha=0.9)
        ax_soc.fill_between(t, 0, SOC, alpha=0.12, color=color)
        ax_soc.plot(TTE, 0, 'o', markersize=8, color=color,
                markeredgecolor='white', markeredgewidth=1.5)

    for spine in ax_soc.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    ax_power = fig.add_subplot(gs[1, 1])

    components = ['CPU', 'Screen', 'Network', 'GPS']

    x = np.arange(len(scenarios))
    bottom = np.zeros(len(scenarios))

    for comp, color in zip(components, component_colors):
        values = []
        for s in scenarios:
            P = predictor.scenario_power(s) if hasattr(predictor, 
                'scenario_power') else results[s]['Power']
            values.append(P[comp] * 1000)  # mW
        bottom += values

    for i, s in enumerate(scenarios):
        P = results[s]['Power']
        color = predictor.scenarios[s]['color']

    for spine in ax_power.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    plt.savefig('tte_prediction_comprehensive.png', dpi=300)
    plt.close()
