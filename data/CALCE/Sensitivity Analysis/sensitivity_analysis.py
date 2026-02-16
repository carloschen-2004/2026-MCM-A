"""
====================================================
Sensitivity Analysis for Time-to-Empty Prediction
====================================================

敏感性分析：量化模型对输入变化的响应
- Parameter Sensitivity: 模型参数的局部敏感性
- Model Assumption Sensitivity: 模型假设的鲁棒性测试
- Usage Pattern Sensitivity: 使用模式变化的影响
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 基础模型类（复用）
# ============================================================

class SystemPowerModel:
    """系统功耗模型"""

    def __init__(self):
        self.C_eff = 1.2e-9
        self.V_cpu = 1.0
        self.f_cpu = 2e9
        self.P_cpu_idle = 0.1
        self.P_screen_max = 0.8
        self.gamma = 1.3
        self.P_4G_tx = 2.0
        self.P_4G_idle = 0.05
        self.P_wifi_tx = 1.0
        self.P_wifi_idle = 0.02
        self.P_gps = 0.5

    def cpu_power(self, load):
        P_dynamic = self.C_eff * self.V_cpu**2 * self.f_cpu * load
        return P_dynamic + self.P_cpu_idle

    def screen_power(self, brightness):
        return self.P_screen_max * (brightness ** self.gamma)

    def network_power(self, net_type, signal):
        snr = max(0.1, min(1, signal))
        if net_type == '4G':
            return self.P_4G_tx / (snr ** 0.5)
        elif net_type == 'WiFi':
            return self.P_wifi_tx
        else:
            return 0

    def gps_power(self, on):
        return self.P_gps if on else 0

    def total_power(self, cpu_load, brightness, net_type, signal, gps_on):
        P = {}
        P['CPU'] = self.cpu_power(cpu_load)
        P['Screen'] = self.screen_power(brightness)
        P['Network'] = self.network_power(net_type, signal)
        P['GPS'] = self.gps_power(gps_on)
        P['Total'] = sum(P.values())
        return P


class TTEPredictor:
    """Time-to-Empty预测器"""

    def __init__(self):
        self.Q_nom = 4.0  # Ah
        self.V_nom = 3.7  # V
        self.SOC_0 = 1.0
        self.SoH_0 = 1.0
        self.power_model = SystemPowerModel()

        # 基准场景
        self.base_scenario = {
            'cpu': 0.30, 'screen': 0.6, 'net': 'WiFi',
            'signal': 0.8, 'gps': False
        }

    def calculate_tte(self, cpu_load, brightness, net_type, signal, gps_on,
                     Q_nom=None, SoH=None, gamma=None):
        """计算TTE"""
        if Q_nom is None:
            Q_nom = self.Q_nom
        if SoH is None:
            SoH = self.SoH_0

        # 使用可变gamma值
        original_gamma = self.power_model.gamma
        if gamma is not None:
            self.power_model.gamma = gamma

        P = self.power_model.total_power(cpu_load, brightness, net_type, signal, gps_on)
        I = P['Total'] / self.V_nom
        TTE = (self.SOC_0 * Q_nom * SoH) / I

        # 恢复原始gamma
        self.power_model.gamma = original_gamma

        return TTE, P

    def base_tte(self):
        """基准TTE"""
        return self.calculate_tte(
            self.base_scenario['cpu'],
            self.base_scenario['screen'],
            self.base_scenario['net'],
            self.base_scenario['signal'],
            self.base_scenario['gps']
        )


# ============================================================
# Part 1: Parameter Sensitivity Analysis
# ============================================================

def parameter_sensitivity_analysis():
    """
    1. Parameter Sensitivity: 局部敏感性分析
    使用Morris方法的一维变体：逐一扰动参数
    """
    predictor = TTEPredictor()
    base_tte, _ = predictor.base_tte()

    # 定义参数及其变化范围
    parameters = {
        'Battery Capacity (Q)': {
            'base': 4.0, 'range': np.linspace(2.0, 6.0, 50),
            'param_key': 'Q_nom', 'color': '#1976D2'
        },
        'Screen Exponent (γ)': {
            'base': 1.3, 'range': np.linspace(1.0, 1.8, 50),
            'param_key': 'gamma', 'color': '#E65100'
        },
        'CPU Efficiency (C_eff)': {
            'base': 1.2e-9, 'range': np.linspace(0.8e-9, 2.0e-9, 50),
            'param_key': 'C_eff', 'color': '#43A047'
        },
        'Network Power (P_4G)': {
            'base': 2.0, 'range': np.linspace(1.0, 4.0, 50),
            'param_key': 'P_4G_tx', 'color': '#7B1FA2'
        },
        'State of Health (SoH)': {
            'base': 1.0, 'range': np.linspace(0.6, 1.0, 50),
            'param_key': 'SoH', 'color': '#C62828'
        },
    }

    results = {}
    sensitivities = {}

    for param_name, param_info in parameters.items():
        tte_values = []
        param_values = param_info['range']

        for val in param_values:
            # 创建参数字典
            kwargs = {param_info['param_key']: val}

            if param_info['param_key'] == 'Q_nom':
                tte, _ = predictor.calculate_tte(
                    predictor.base_scenario['cpu'],
                    predictor.base_scenario['screen'],
                    predictor.base_scenario['net'],
                    predictor.base_scenario['signal'],
                    predictor.base_scenario['gps'],
                    Q_nom=val
                )
            elif param_info['param_key'] == 'gamma':
                tte, _ = predictor.calculate_tte(
                    predictor.base_scenario['cpu'],
                    predictor.base_scenario['screen'],
                    predictor.base_scenario['net'],
                    predictor.base_scenario['signal'],
                    predictor.base_scenario['gps'],
                    gamma=val
                )
            elif param_info['param_key'] == 'C_eff':
                predictor.power_model.C_eff = val
                tte, _ = predictor.base_tte()
                predictor.power_model.C_eff = 1.2e-9  # 恢复
            elif param_info['param_key'] == 'P_4G_tx':
                predictor.power_model.P_4G_tx = val
                tte, _ = predictor.base_tte()
                predictor.power_model.P_4G_tx = 2.0  # 恢复
            elif param_info['param_key'] == 'SoH':
                tte, _ = predictor.calculate_tte(
                    predictor.base_scenario['cpu'],
                    predictor.base_scenario['screen'],
                    predictor.base_scenario['net'],
                    predictor.base_scenario['signal'],
                    predictor.base_scenario['gps'],
                    SoH=val
                )

            tte_values.append(tte)

        results[param_name] = {
            'values': param_values,
            'tte': np.array(tte_values),
            'color': param_info['color']
        }

        # 计算归一化敏感性（TTE变化率/参数变化率）
        tte_range = np.max(tte_values) - np.min(tte_values)
        param_range = np.max(param_values) - np.min(param_values)
        normalized_sensitivity = (tte_range / base_tte) / (param_range / np.mean(param_values))
        sensitivities[param_name] = normalized_sensitivity

    return results, sensitivities, base_tte


# ============================================================
# Part 2: Model Assumption Sensitivity
# ============================================================

def model_assumption_sensitivity():
    """
    2. Model Assumption Sensitivity: 测试模型假设的鲁棒性
    """
    predictor = TTEPredictor()
    base_tte, base_P = predictor.base_tte()

    results = {}

    # Assumption 1: Constant current vs Variable current
    print("  Testing: Constant current assumption...")
    variable_current_factors = np.linspace(0.8, 1.2, 50)
    tte_variable_current = []

    for factor in variable_current_factors:
        # 模拟电流波动：base * (1 + 0.2*sin(t))
        avg_current = base_P['Total'] / predictor.V_nom
        effective_current = avg_current * factor
        tte_var = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / effective_current
        tte_variable_current.append(tte_var)

    results['Current Variation'] = {
        'values': variable_current_factors,
        'tte': np.array(tte_variable_current),
        'color': '#1976D2',
        'description': 'Current fluctuation (±20%)'
    }

    # Assumption 2: Linear voltage vs Nonlinear voltage
    print("  Testing: Linear voltage assumption...")
    voltage_drops = np.linspace(0.1, 0.5, 50)
    tte_voltage_model = []

    for v_drop in voltage_drops:
        # 非线性电压模型：V(t) = V_nom - v_drop * (1 - SOC)
        V_avg = predictor.V_nom - v_drop / 2
        I_avg = base_P['Total'] / V_avg
        tte = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / I_avg
        tte_voltage_model.append(tte)

    results['Voltage Model'] = {
        'values': voltage_drops,
        'tte': np.array(tte_voltage_model),
        'color': '#E65100',
        'description': 'Voltage drop model (0.1-0.5V)'
    }

    # Assumption 3: Arrhenius temperature dependence
    print("  Testing: Temperature dependence model...")
    temperatures = np.linspace(0, 45, 50)
    tte_temperature = []

    for T in temperatures:
        # Arrhenius: k = A * exp(-Ea/RT)
        # 电池容量随温度变化
        T_ref = 25  # 参考温度
        # 简化的温度模型：容量在低温下降
        if T < T_ref:
            Q_eff = predictor.Q_nom * (0.8 + 0.2 * (T / T_ref))
        else:
            Q_eff = predictor.Q_nom * (1.0 - 0.001 * (T - T_ref))

        tte = (predictor.SOC_0 * Q_eff * predictor.SoH_0) / (base_P['Total'] / predictor.V_nom)
        tte_temperature.append(tte)

    results['Temperature Effect'] = {
        'values': temperatures,
        'tte': np.array(tte_temperature),
        'color': '#43A047',
        'description': 'Temperature (0-45°C)'
    }

    # Assumption 4: Power linearity vs Saturation
    print("  Testing: Power linearity assumption...")
    saturation_levels = np.linspace(0, 0.3, 50)
    tte_saturation = []

    for saturation in saturation_levels:
        # 高负载时功率饱和
        cpu_load = predictor.base_scenario['cpu']
        if cpu_load > 0.7:
            effective_load = 0.7 + (cpu_load - 0.7) * (1 - saturation)
        else:
            effective_load = cpu_load

        P_sat = predictor.power_model.cpu_power(effective_load)
        P_total = base_P['Total'] - predictor.power_model.cpu_power(cpu_load) + P_sat
        tte = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / (P_total / predictor.V_nom)
        tte_saturation.append(tte)

    results['Power Saturation'] = {
        'values': saturation_levels,
        'tte': np.array(tte_saturation),
        'color': '#7B1FA2',
        'description': 'CPU power saturation (0-30%)'
    }

    return results, base_tte


# ============================================================
# Part 3: Usage Pattern Sensitivity
# ============================================================

def usage_pattern_sensitivity():
    """
    3. Usage Pattern Sensitivity: 不同使用模式的影响
    """
    predictor = TTEPredictor()
    base_tte, base_P = predictor.base_tte()

    results = {}

    # Usage 1: Screen brightness variation
    print("  Testing: Screen brightness patterns...")
    brightness_patterns = {
        'Auto (adaptive)': np.array([0.3, 0.5, 0.8, 0.6, 0.4]),
        'Fixed Low': np.array([0.3] * 5),
        'Fixed Mid': np.array([0.6] * 5),
        'Fixed High': np.array([1.0] * 5),
    }

    tte_brightness = {}
    for pattern_name, brightness_seq in brightness_patterns.items():
        avg_brightness = np.mean(brightness_seq)
        tte, _ = predictor.calculate_tte(
            predictor.base_scenario['cpu'],
            avg_brightness,
            predictor.base_scenario['net'],
            predictor.base_scenario['signal'],
            predictor.base_scenario['gps']
        )
        tte_brightness[pattern_name] = tte

    results['Brightness Pattern'] = tte_brightness

    # Usage 2: Network type switching
    print("  Testing: Network switching patterns...")
    network_patterns = {
        'WiFi Only': ['WiFi'] * 5,
        '4G Only': ['4G'] * 5,
        'Mixed (WiFi→4G)': ['WiFi', 'WiFi', '4G', '4G', '4G'],
        'Adaptive': ['WiFi', '4G', 'WiFi', '4G', 'WiFi'],
    }

    tte_network = {}
    for pattern_name, net_seq in network_patterns.items():
        # 计算平均功耗
        total_power = 0
        for net_type in net_seq:
            if net_type == 'WiFi':
                P = predictor.power_model.network_power('WiFi', 0.8)
            else:
                P = predictor.power_model.network_power('4G', 0.8)
            total_power += P

        avg_P_net = total_power / len(net_seq)
        P_total = (base_P['Total'] - predictor.power_model.network_power(
            predictor.base_scenario['net'], predictor.base_scenario['signal']) + avg_P_net)

        tte = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / (P_total / predictor.V_nom)
        tte_network[pattern_name] = tte

    results['Network Pattern'] = tte_network

    # Usage 3: CPU load patterns (burst vs sustained)
    print("  Testing: CPU load patterns...")
    cpu_patterns = {
        'Bursty (high variance)': np.array([0.1, 0.8, 0.1, 0.9, 0.1]),
        'Sustained Mid': np.array([0.4] * 5),
        'Sustained High': np.array([0.7] * 5),
        'Gradual increase': np.array([0.2, 0.3, 0.5, 0.7, 0.9]),
    }

    tte_cpu = {}
    for pattern_name, cpu_seq in cpu_patterns.items():
        # CPU功耗非线性（DVFS）
        total_P_cpu = 0
        for load in cpu_seq:
            P_cpu = predictor.power_model.cpu_power(load)
            total_P_cpu += P_cpu

        avg_P_cpu = total_P_cpu / len(cpu_seq)
        P_total = (base_P['Total'] - predictor.power_model.cpu_power(
            predictor.base_scenario['cpu']) + avg_P_cpu)

        tte = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / (P_total / predictor.V_nom)
        tte_cpu[pattern_name] = tte

    results['CPU Load Pattern'] = tte_cpu

    # Usage 4: Signal strength variation
    print("  Testing: Signal strength variation...")
    signal_levels = np.linspace(0.3, 1.0, 50)
    tte_signal = []

    for signal in signal_levels:
        tte, _ = predictor.calculate_tte(
            predictor.base_scenario['cpu'],
            predictor.base_scenario['screen'],
            '4G',
            signal,
            predictor.base_scenario['gps']
        )
        tte_signal.append(tte)

    results['Signal Strength'] = {
        'values': signal_levels,
        'tte': np.array(tte_signal),
        'color': '#1976D2',
        'description': '4G Signal strength (30-100%)'
    }

    # Usage 5: GPS usage patterns
    print("  Testing: GPS usage patterns...")
    gps_duty_cycles = np.linspace(0, 1, 50)  # 0 = never, 1 = always on
    tte_gps = []

    for duty_cycle in gps_duty_cycles:
        P_gps = predictor.power_model.gps_power(True) * duty_cycle
        P_total = base_P['Total'] + P_gps
        tte = (predictor.SOC_0 * predictor.Q_nom * predictor.SoH_0) / (P_total / predictor.V_nom)
        tte_gps.append(tte)

    results['GPS Duty Cycle'] = {
        'values': gps_duty_cycles * 100,
        'tte': np.array(tte_gps),
        'color': '#E65100',
        'description': 'GPS duty cycle (0-100%)'
    }

    return results, base_tte


# ============================================================
# 综合敏感性分析图
# ============================================================

def figure_comprehensive_sensitivity_analysis():
    """综合敏感性分析图（单图浓缩版）"""
    fig = plt.figure(figsize=(22, 16))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.30, top=0.94, bottom=0.08)

    # 获取所有分析结果
    print("\n" + "="*70)
    print("Sensitivity Analysis")
    print("="*70)

    print("\n[1/3] Parameter Sensitivity Analysis...")
    param_results, param_sensitivities, base_tte = parameter_sensitivity_analysis()

    print("\n[2/3] Model Assumption Sensitivity...")
    model_results, _ = model_assumption_sensitivity()

    print("\n[3/3] Usage Pattern Sensitivity...")
    usage_results, _ = usage_pattern_sensitivity()

    # ========================================
    # Part 1: Parameter Sensitivity (Top Row)
    # ========================================

    # 1a: Parameter Sensitivity Curves
    ax1a = fig.add_subplot(gs[0, 0:2])

    for param_name, data in param_results.items():
        values = data['values']
        tte = data['tte']
        color = data['color']

        # 归一化参数值
        values_norm = (values - np.min(values)) / (np.max(values) - np.min(values))
        ax1a.plot(values_norm, tte, linewidth=2.5, label=param_name, color=color, alpha=0.85)

    # 基准线
    ax1a.axhline(y=base_tte, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='Baseline')
    ax1a.axvline(x=0.5, color='red', linestyle=':', linewidth=1, alpha=0.5)

    ax1a.set_xlabel('Normalized Parameter Value', fontsize=10, fontweight='bold')
    ax1a.set_ylabel('Time-to-Empty (hours)', fontsize=10, fontweight='bold')
    ax1a.set_title('(1a) Parameter Sensitivity Curves', fontsize=12, fontweight='bold')
    ax1a.legend(fontsize=8, loc='upper left', ncol=1, framealpha=0.95)
    ax1a.grid(True, alpha=0.25, linestyle='--', linewidth=1)

    for spine in ax1a.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # 1b: Tornado Diagram (Parameter Sensitivity Ranking)
    ax1b = fig.add_subplot(gs[0, 2])

    # 按敏感性排序
    sorted_params = sorted(param_sensitivities.items(), key=lambda x: x[1], reverse=True)
    param_names = [p[0] for p in sorted_params]
    sens_values = [p[1] for p in sorted_params]
    colors = [param_results[p[0]]['color'] for p in sorted_params]

    y_pos = np.arange(len(param_names))
    bars = ax1b.barh(y_pos, sens_values, color=colors, alpha=0.85,
                     edgecolor='black', linewidth=1.5)

    # 添加数值标注
    for bar, sens, color in zip(bars, sens_values, colors):
        ax1b.annotate(f'{sens:.2f}',
                     xy=(sens, bar.get_y() + bar.get_height()/2),
                     xytext=(sens + 0.05, 0),
                     textcoords='offset points', va='center',
                     fontsize=9, fontweight='bold', color=color)

    ax1b.set_yticks(y_pos)
    ax1b.set_yticklabels(param_names, fontsize=8)
    ax1b.set_xlabel('Normalized Sensitivity', fontsize=10, fontweight='bold')
    ax1b.set_title('(1b) Tornado Diagram', fontsize=12, fontweight='bold')
    ax1b.grid(True, alpha=0.25, linestyle='--', axis='x', linewidth=1)
    ax1b.set_xlim(0, max(sens_values) * 1.3)

    for spine in ax1b.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # ========================================
    # Part 2: Model Assumption Sensitivity (Middle Row)
    # ========================================

    ax2a = fig.add_subplot(gs[1, 0])
    ax2b = fig.add_subplot(gs[1, 1])
    ax2c = fig.add_subplot(gs[1, 2])

    model_axes = [ax2a, ax2b, ax2c]
    model_items = list(model_results.items())

    for idx, (ax, (assumption_name, data)) in enumerate(zip(model_axes, model_items)):
        values = data['values']
        tte = data['tte']
        color = data['color']
        description = data['description']

        ax.plot(values, tte, linewidth=2.5, color=color, alpha=0.9)
        ax.fill_between(values, base_tte * 0.95, tte, alpha=0.2, color=color)

        # 标注范围（调整位置避免重叠）
        tte_range = np.max(tte) - np.min(tte)
        pct_change = (tte_range / base_tte) * 100
        ax.annotate(f'±{pct_change/2:.1f}%',
                   xy=(0.97, 0.92), xycoords='axes fraction',
                   fontsize=8, fontweight='bold', ha='right', va='top',
                   bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                            edgecolor=color, alpha=0.85, linewidth=1.5))

        ax.set_xlabel(description, fontsize=9, fontweight='bold')
        ax.set_ylabel('TTE (hours)', fontsize=9, fontweight='bold')
        ax.set_title(f'(2{["a","b","c"][idx]}) {assumption_name}', fontsize=10, fontweight='bold', pad=8)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=1)

        # 突出显示基准点
        if 'Current' in assumption_name:
            ax.axvline(x=1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.6)
        elif 'Voltage' in assumption_name:
            ax.axvline(x=0.3, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Nominal')
        elif 'Temperature' in assumption_name:
            ax.axvline(x=25, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='Room temp')
        elif 'Saturation' in assumption_name:
            ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='No saturation')

        for spine in ax.spines.values():
            spine.set_linewidth(2)
            spine.set_edgecolor('#333333')

    # ========================================
    # Part 3: Usage Pattern Sensitivity (Bottom Row)
    # ========================================

    ax3a = fig.add_subplot(gs[2, 0])
    ax3b = fig.add_subplot(gs[2, 1])
    ax3c = fig.add_subplot(gs[2, 2])

    # 3a: Categorical Usage Patterns (Bar Chart)
    pattern_categories = ['Brightness Pattern', 'Network Pattern', 'CPU Load Pattern']
    all_patterns = []
    all_ttes = []
    all_colors = []

    color_map = {
        'Brightness Pattern': '#E65100',
        'Network Pattern': '#1976D2',
        'CPU Load Pattern': '#43A047'
    }

    # 缩短标签名称
    label_map = {
        'Auto (adaptive)': 'Auto',
        'Fixed Low': 'Low',
        'Fixed Mid': 'Mid',
        'Fixed High': 'High',
        'WiFi Only': 'WiFi',
        '4G Only': '4G',
        'Mixed (WiFi→4G)': 'Mixed',
        'Adaptive': 'Adapt',
        'Bursty (high variance)': 'Bursty',
        'Sustained Mid': 'Sus Mid',
        'Sustained High': 'Sus High',
        'Gradual increase': 'Gradual',
    }

    for cat in pattern_categories:
        patterns = list(usage_results[cat].keys())
        ttes = list(usage_results[cat].values())
        # 使用简短的标签
        short_patterns = [label_map.get(p, p[:8]) for p in patterns]
        all_patterns.extend([f"{cat[:3]}: {s}" for s in short_patterns])
        all_ttes.extend(ttes)
        all_colors.extend([color_map[cat]] * len(patterns))

    y_pos = np.arange(len(all_patterns))
    bars = ax3a.barh(y_pos, all_ttes, color=all_colors, alpha=0.85,
                     edgecolor='black', linewidth=1)

    # 标注相对于基准的变化
    for i, (bar, tte) in enumerate(zip(bars, all_ttes)):
        pct_change = ((tte - base_tte) / base_tte) * 100
        color = 'green' if pct_change > 0 else 'red'
        ax3a.annotate(f'{pct_change:+.0f}%',
                     xy=(tte, i), xytext=(tte + 0.05, 0),
                     textcoords='offset points', va='center',
                     fontsize=7, fontweight='bold', color=color)

    ax3a.set_yticks(y_pos)
    ax3a.set_yticklabels(all_patterns, fontsize=7)
    ax3a.set_xlabel('Time-to-Empty (hours)', fontsize=9, fontweight='bold')
    ax3a.set_title('(3a) Usage Pattern Comparison', fontsize=10, fontweight='bold', pad=8)
    ax3a.axvline(x=base_tte, color='gray', linestyle='--', linewidth=1.5, alpha=0.5, label='Baseline')
    ax3a.grid(True, alpha=0.25, linestyle='--', axis='x', linewidth=1)
    ax3a.legend(fontsize=8, loc='lower right')

    for spine in ax3a.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # 3b: Signal Strength vs TTE
    signal_data = usage_results['Signal Strength']
    ax3b.plot(signal_data['values'] * 100, signal_data['tte'],
              linewidth=3, color=signal_data['color'], alpha=0.9, marker='o', markersize=4)
    ax3b.fill_between(signal_data['values'] * 100, base_tte * 0.9, signal_data['tte'],
                      alpha=0.2, color=signal_data['color'])

    # 标注关键点（调整位置避免冲突）
    ax3b.annotate('Weak 30%\n↓Power',
                  xy=(30, signal_data['tte'][0]),
                  xytext=(40, signal_data['tte'][0] + 0.15),
                  fontsize=8, color='red', fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='red', lw=1.2))
    ax3b.annotate('Strong 100%\n↑TTE',
                  xy=(100, signal_data['tte'][-1]),
                  xytext=(80, signal_data['tte'][-1] - 0.25),
                  fontsize=8, color='green', fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='green', lw=1.2))

    ax3b.set_xlabel('Signal Strength (%)', fontsize=9, fontweight='bold')
    ax3b.set_ylabel('TTE (hours)', fontsize=9, fontweight='bold')
    ax3b.set_title('(3b) Network Signal Impact', fontsize=10, fontweight='bold', pad=8)
    ax3b.grid(True, alpha=0.25, linestyle='--', linewidth=1)

    for spine in ax3b.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # 3c: GPS Duty Cycle vs TTE
    gps_data = usage_results['GPS Duty Cycle']
    ax3c.plot(gps_data['values'], gps_data['tte'],
              linewidth=3, color=gps_data['color'], alpha=0.9, marker='s', markersize=4)
    ax3c.fill_between(gps_data['values'], base_tte * 0.95, gps_data['tte'],
                      alpha=0.2, color=gps_data['color'])

    # 标注关键点（调整位置）
    tte_0 = gps_data['tte'][0]
    tte_100 = gps_data['tte'][-1]
    loss = ((tte_0 - tte_100) / tte_0) * 100

    ax3c.annotate(f'OFF\n{tte_0:.2f}h',
                  xy=(0, tte_0), xytext=(10, tte_0 + 0.15),
                  fontsize=8, color='green', fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='green', lw=1.2))
    ax3c.annotate(f'ON\n{tte_100:.2f}h\n-{loss:.0f}%',
                  xy=(100, tte_100), xytext=(80, tte_100 - 0.35),
                  fontsize=8, color='red', fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='red', lw=1.2))

    ax3c.set_xlabel('GPS Duty Cycle (%)', fontsize=9, fontweight='bold')
    ax3c.set_ylabel('TTE (hours)', fontsize=9, fontweight='bold')
    ax3c.set_title('(3c) GPS Usage Impact', fontsize=10, fontweight='bold', pad=8)
    ax3c.grid(True, alpha=0.25, linestyle='--', linewidth=1)

    for spine in ax3c.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # ========================================
    # Overall Title and Summary
    # ========================================
    fig.suptitle('Comprehensive Sensitivity Analysis for Time-to-Empty Prediction\n' +
                 r'Baseline: $\bf{Video}$ Scenario, TTE = ' + f'{base_tte:.2f}h',
                 fontsize=15, fontweight='bold', y=0.97)

    # 添加总览框
    summary_text = (
        f"KEY FINDINGS:\n"
        f"• Most sensitive: {sorted_params[0][0]} (S={sorted_params[0][1]:.2f})\n"
        f"• Model assumption: ±{max([np.max(d['tte'])-np.min(d['tte']) for d in model_results.values()])/base_tte*100:.1f}%\n"
        f"• Usage range: {max(all_ttes)-min(all_ttes):.2f}h | Signal: {(signal_data['tte'][-1]-signal_data['tte'][0])/base_tte*100:+.1f}% | GPS: -{loss:.1f}%"
    )

    # 使用figtext添加总结
    fig.text(0.5, 0.01, summary_text,
             ha='center', va='bottom', fontsize=10,
             bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                      edgecolor='#333333', alpha=0.9, linewidth=2),
             family='monospace')

    # 保存
    plt.savefig('sensitivity_analysis_comprehensive.png', dpi=300, bbox_inches='tight',
                pad_inches=0.3, facecolor='white')
    print("\n✓ Generated: sensitivity_analysis_comprehensive.png (Consolidated)")
    plt.close()

    # 打印数值结果
    print("\n" + "="*70)
    print("Sensitivity Analysis Results")
    print("="*70)

    print("\n--- Parameter Sensitivity Ranking ---")
    for i, (param, sens) in enumerate(sorted_params[:5], 1):
        print(f"{i}. {param}: {sens:.3f}")

    print("\n--- Model Assumption Impact ---")
    for name, data in model_results.items():
        tte_range = np.max(data['tte']) - np.min(data['tte'])
        pct = (tte_range / base_tte) * 100
        print(f"{name}: ±{pct/2:.1f}%")

    print("\n--- Usage Pattern Extremes ---")
    for cat in pattern_categories:
        ttes = list(usage_results[cat].values())
        print(f"{cat}: {min(ttes):.2f}h → {max(ttes):.2f}h (Δ{max(ttes)-min(ttes):.2f}h)")

    print("="*70)


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" " * 12 + "Comprehensive Sensitivity Analysis")
    print("="*70)

    # 生成综合敏感性分析图
    figure_comprehensive_sensitivity_analysis()

    print("\n✓ Sensitivity analysis complete!")
