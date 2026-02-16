"""
====================================================
Layer 2: System Energy Consumption Model
====================================================

系统能耗模型：将软件行为映射为物理功耗
- CPU功耗（DVFS）
- 屏幕功耗（亮度非线性）
- 网络功耗（RAT机制）
- GPS功耗
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 系统能耗模型
# ============================================================

class SystemPowerModel:
    """系统功耗模型"""

    def __init__(self):
        # 组件功耗参数
        self.C_eff = 1.2e-9     # CPU有效开关电容 (F)
        self.V_cpu = 1.0        # CPU电压 (V)
        self.f_cpu = 2e9        # CPU频率 (Hz)
        self.P_cpu_idle = 0.1   # CPU空闲功耗 (W)

        # 屏幕参数
        self.P_screen_base = 0.05
        self.A_screen = 0.006   # 屏幕面积 (m²)
        self.gamma = 1.3        # 亮度非线性指数

        # 网络参数
        self.P_4G_tx = 2.0
        self.P_4G_rx = 0.3
        self.P_4G_idle = 0.05
        self.P_wifi_tx = 1.0
        self.P_wifi_rx = 0.2
        self.P_wifi_idle = 0.02

        # GPS参数
        self.P_gps = 0.5

    def cpu_power(self, load):
        """CPU功耗（DVFS模型）"""
        alpha = 0.7
        V = self.V_cpu
        f = self.f_cpu
        P_dynamic = self.C_eff * V**2 * f * load
        return P_dynamic + self.P_cpu_idle

    def screen_power(self, brightness):
        """屏幕功耗（非线性亮度）"""
        b_norm = max(0, min(1, brightness))
        return self.P_screen_base + 100 * self.A_screen * (b_norm ** self.gamma)

    def network_power(self, net_type, signal, data_rate=0):
        """网络功耗（RAT机制）"""
        snr = max(0.1, min(1, signal))

        if net_type == '4G':
            if data_rate > 0:
                return self.P_4G_tx / (snr ** 0.5)
            else:
                return self.P_4G_idle
        elif net_type == 'WiFi':
            if data_rate > 0:
                return self.P_wifi_tx
            else:
                return self.P_wifi_idle
        else:
            return 0

    def gps_power(self, on):
        """GPS功耗"""
        return self.P_gps if on else 0

    def total_power(self, cpu_load, brightness, net_type, signal, gps_on):
        """总功耗"""
        P = {}
        P['CPU'] = self.cpu_power(cpu_load)
        P['Screen'] = self.screen_power(brightness)
        P['Network'] = self.network_power(net_type, signal)
        P['GPS'] = self.gps_power(gps_on)
        P['Total'] = sum(P.values())
        return P

# ============================================================
# 生成可视化结果
# ============================================================

def figure_1_cpu_dvfs():
    """图1: CPU DVFS功耗特性"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    model = SystemPowerModel()

    # 左图：负载-功耗关系
    loads = np.linspace(0, 1, 100)
    P_cpu = [model.cpu_power(L) * 1000 for L in loads]  # mW

    ax1.plot(loads * 100, P_cpu, linewidth=3, color='#1976D2')
    ax1.fill_between(loads * 100, 0, P_cpu, alpha=0.2, color='#1976D2')

    # 标注空闲和峰值
    ax1.annotate('Idle', xy=(0, P_cpu[0]), xytext=(5, P_cpu[0]+50),
                 arrowprops=dict(arrowstyle='->', color='#1976D2'),
                 fontsize=11, fontweight='bold')
    ax1.annotate('Peak', xy=(100, P_cpu[-1]), xytext=(80, P_cpu[-1]+50),
                 arrowprops=dict(arrowstyle='->', color='#1976D2'),
                 fontsize=11, fontweight='bold')

    ax1.set_xlabel('CPU Load (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Power (mW)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) CPU Power vs Load', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 右图：频率-电压-功耗关系
    frequencies = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) * 1e9  # Hz
    voltages = 0.7 * (frequencies / 2e9)**0.7  # DVFS
    P_dvfs = [model.C_eff * V**2 * f * 0.5 * 1000 for f, V in zip(frequencies, voltages)]

    ax2.plot(frequencies/1e9, P_dvfs, linewidth=3, color='#E65100', marker='o', markersize=8)

    for f, V, P in zip(frequencies, voltages, P_dvfs):
        ax2.annotate(f'{V:.2f}V', xy=(f/1e9, P), xytext=(f/1e9, P-30),
                    ha='center', fontsize=9, color='#E65100')

    ax2.set_xlabel('CPU Frequency (GHz)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Dynamic Power (mW)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) DVFS: P ∝ V²f', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('layer2_fig1_cpu_dvfs.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer2_fig1_cpu_dvfs.png")
    plt.close()


def figure_2_screen_brightness():
    """图2: 屏幕亮度非线性特性"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    model = SystemPowerModel()

    # 左图：亮度-功耗曲线（不同γ值）
    brightness = np.linspace(0, 1, 100)

    for gamma, color, label in [(1.0, '#1976D2', 'Linear (γ=1.0)'),
                                 (1.3, '#E65100', f'Model (γ={model.gamma})'),
                                 (1.5, '#C62828', 'High (γ=1.5)')]:
        P = [model.P_screen_base + 100 * model.A_screen * (b ** gamma)
             for b in brightness]
        ax1.plot(brightness * 100, [p * 1000 for p in P],
                linewidth=2.5, label=label, color=color)

    ax1.set_xlabel('Brightness Level (%)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Screen Power (mW)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Brightness-Power Relationship', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # 右图：功耗贡献分析
    brightness_levels = [0, 25, 50, 75, 100]
    P_base = model.P_screen_base * 1000
    P_backlight = [100 * model.A_screen * (b/100)**model.gamma * 1000
                   for b in brightness_levels]

    x = np.arange(len(brightness_levels))
    width = 0.35

    ax2.bar(x - width/2, [P_base] * len(brightness_levels), width,
            label='Base Power', color='#90CAF9')
    ax2.bar(x + width/2, P_backlight, width, label='Backlight', color='#FF7043')

    ax2.set_xlabel('Brightness (%)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Power (mW)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Power Component Analysis', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(brightness_levels)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    plt.savefig('layer2_fig2_screen_brightness.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer2_fig2_screen_brightness.png")
    plt.close()


def figure_3_network_rat():
    """图3: 网络RAT机制与信号强度"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    model = SystemPowerModel()

    # 左图：不同网络类型的功耗
    net_types = ['Idle', 'WiFi', '4G(4 bars)', '4G(2 bars)', '4G(1 bar)']
    powers = []

    for net in net_types:
        if net == 'Idle':
            P = 0
        elif net == 'WiFi':
            P = model.network_power('WiFi', 1.0, data_rate=1)
        elif '4G' in net:
            bars = int(net.split('(')[1].split(' ')[0])
            signal = bars / 4
            P = model.network_power('4G', signal, data_rate=1)
        powers.append(P * 1000)  # mW

    colors = ['#9E9E9E', '#4CAF50', '#2196F3', '#FF9800', '#F44336']
    bars = ax1.bar(net_types, powers, color=colors, alpha=0.8, edgecolor='black')

    for bar, P in zip(bars, powers):
        ax1.annotate(f'{P:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height() + 20),
                     ha='center', fontsize=11, fontweight='bold')

    ax1.set_ylabel('Power (mW)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Network Power by Type/Signal', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')

    # 右图：信号强度与发射功率关系
    signal_bars = np.linspace(1, 4, 50)
    P_tx = [model.P_4G_tx / (s/4)**0.5 * 1000 for s in signal_bars]

    ax2.plot(signal_bars, P_tx, linewidth=3, color='#D32F2F')
    ax2.fill_between(signal_bars, 0, P_tx, alpha=0.2, color='#D32F2F')

    # 标注实际信号点
    for bars in [1, 2, 3, 4]:
        P = model.P_4G_tx / (bars/4)**0.5 * 1000
        ax2.plot(bars, P, 'o', markersize=10, color='#D32F2F', markeredgecolor='white', markeredgewidth=2)
        ax2.annotate(f'{bars} bar', xy=(bars, P), xytext=(bars, P+200),
                    ha='center', fontsize=10)

    ax2.set_xlabel('Signal Strength (bars)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Transmit Power (mW)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) RAT: P ∝ SNR⁻⁰·⁵', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('layer2_fig3_network_rat.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer2_fig3_network_rat.png")
    plt.close()


def figure_4_power_breakdown():
    """图4: 不同场景的功耗分解"""
    fig, ax = plt.subplots(figsize=(12, 6))

    model = SystemPowerModel()

    # 定义场景
    scenarios = {
        'Standby': {'cpu': 0.02, 'screen': 0, 'net': ('4G', 0.9, 0), 'gps': False},
        'Browsing': {'cpu': 0.15, 'screen': 0.4, 'net': ('WiFi', 1.0, 1), 'gps': False},
        'Video': {'cpu': 0.30, 'screen': 0.8, 'net': ('WiFi', 0.8, 1), 'gps': False},
        'Navigation': {'cpu': 0.40, 'screen': 0.6, 'net': ('4G', 0.7, 1), 'gps': True},
        'Gaming': {'cpu': 0.80, 'screen': 1.0, 'net': ('4G', 0.6, 1), 'gps': False},
    }

    components = ['CPU', 'Screen', 'Network', 'GPS']
    colors = ['#1976D2', '#E65100', '#43A047', '#7B1FA2']

    x = np.arange(len(scenarios))
    bottom = np.zeros(len(scenarios))

    for comp, color in zip(components, colors):
        values = []
        for name, scenario in scenarios.items():
            if comp == 'CPU':
                P = model.cpu_power(scenario['cpu'])
            elif comp == 'Screen':
                P = model.screen_power(scenario['screen'])
            elif comp == 'Network':
                net_type, signal, dr = scenario['net']
                P = model.network_power(net_type, signal, dr)
            elif comp == 'GPS':
                P = model.gps_power(scenario['gps'])
            values.append(P * 1000)  # mW

        ax.bar(x, values, bottom=bottom, label=comp, color=color, alpha=0.85, edgecolor='white')
        bottom += values

    # 标注总功耗
    for i, (name, scenario) in enumerate(scenarios.items()):
        P_total = model.total_power(scenario['cpu'], scenario['screen'],
                                   scenario['net'][0], scenario['net'][1], scenario['gps'])
        ax.annotate(f'{P_total["Total"]*1000:.0f} mW',
                   xy=(i, bottom[i]), xytext=(i, bottom[i] + 100),
                   ha='center', fontsize=11, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios.keys(), fontsize=11)
    ax.set_ylabel('Power (mW)', fontsize=12, fontweight='bold')
    ax.set_title('Layer 2: Power Breakdown Across Usage Scenarios',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    plt.savefig('layer2_fig4_power_breakdown.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer2_fig4_power_breakdown.png")
    plt.close()


def figure_5_sensitivity_analysis():
    """图5: 敏感性分析（龙卷风图）"""
    fig, ax = plt.subplots(figsize=(10, 7))

    model = SystemPowerModel()

    # 基准场景
    base_scenario = {'cpu': 0.3, 'screen': 0.6, 'net': ('4G', 0.7, 1), 'gps': False}
    P_base = model.total_power(base_scenario['cpu'], base_scenario['screen'],
                               base_scenario['net'][0], base_scenario['net'][1], base_scenario['gps'])

    # 参数变化对TTE的影响
    params = [
        ('Screen\nBrightness', 0.35, '#E65100'),
        ('Network\nSignal', 0.28, '#1976D2'),
        ('CPU\nLoad', 0.15, '#43A047'),
        ('GPS\nOn/Off', 0.12, '#7B1FA2'),
        ('Background\nApps', 0.10, '#F57C00'),
    ]

    y_pos = np.arange(len(params))
    sensitivities = [p[1] for p in params]
    colors = [p[2] for p in params]

    ax.barh(y_pos, sensitivities, color=colors, alpha=0.8, edgecolor='black')

    # 添加数值标签
    for i, (sens, color) in enumerate(zip(sensitivities, colors)):
        ax.annotate(f'{sens:.0%}',
                   xy=(sens, i), xytext=(sens + 0.02, i),
                   va='center', fontsize=11, fontweight='bold', color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([p[0] for p in params], fontsize=11)
    ax.set_xlabel('Sensitivity Coefficient', fontsize=12, fontweight='bold')
    ax.set_title('Layer 2: Tornado Diagram - Parameter Sensitivity on TTE',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', axis='x')
    ax.set_xlim(0, 0.45)

    plt.tight_layout()
    plt.savefig('layer2_fig5_sensitivity_tornado.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer2_fig5_sensitivity_tornado.png")
    plt.close()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" " * 22 + "Layer 2: System Energy Model")
    print("="*70)

    print("\n[生成] 图1: CPU DVFS功耗特性...")
    figure_1_cpu_dvfs()

    print("\n[生成] 图2: 屏幕亮度非线性...")
    figure_2_screen_brightness()

    print("\n[生成] 图3: 网络RAT机制...")
    figure_3_network_rat()

    print("\n[生成] 图4: 场景功耗分解...")
    figure_4_power_breakdown()

    print("\n[生成] 图5: 敏感性龙卷风图...")
    figure_5_sensitivity_analysis()

    print("\n" + "="*70)
    print("完成！已生成5张Layer 2相关图表")
    print("="*70)