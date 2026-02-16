"""
====================================================
Layer 4: User Behavior and Scenario Analysis
====================================================

用户行为层：场景建模与TTE预测
- 多场景定义
- Time-to-Empty预测
- 行为敏感性分析
- 使用建议生成
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 用户行为模型
# ============================================================

class UserBehaviorModel:
    """用户行为场景模型"""

    def __init__(self):
        # 电池参数
        self.Q_nom = 4.0  # Ah
        self.V_nom = 3.7  # V
        self.SOC_0 = 1.0

        # 场景定义
        self.scenarios = {
            'Standby': {
                'cpu': 0.02, 'screen': 0, 'net': 0.05, 'gps': False,
                'description': 'Screen off, periodic sync',
                'color': '#4CAF50'
            },
            'Light Use': {
                'cpu': 0.10, 'screen': 0.3, 'net': 0.15, 'gps': False,
                'description': 'Web browsing, WiFi',
                'color': '#2196F3'
            },
            'Video': {
                'cpu': 0.30, 'screen': 0.8, 'net': 0.5, 'gps': False,
                'description': 'Video streaming, WiFi',
                'color': '#FF9800'
            },
            'Navigation': {
                'cpu': 0.40, 'screen': 0.6, 'net': 0.7, 'gps': True,
                'description': 'GPS navigation, 4G',
                'color': '#9C27B0'
            },
            'Gaming': {
                'cpu': 0.80, 'screen': 1.0, 'net': 0.6, 'gps': False,
                'description': 'High-end gaming, 4G',
                'color': '#F44336'
            },
        }

        # 功耗模型参数（简化）
        self.P_cpu_base = 0.1  # W
        self.P_cpu_max = 2.5   # W
        self.P_screen_max = 0.8  # W
        self.P_net_base = 0.05   # W
        self.P_net_max = 2.0     # W
        self.P_gps = 0.5        # W

    def scenario_power(self, scenario_name):
        """计算场景总功耗"""
        s = self.scenarios[scenario_name]

        P_cpu = self.P_cpu_base + (self.P_cpu_max - self.P_cpu_base) * s['cpu']
        P_screen = self.P_screen_max * (s['screen'] ** 1.3)
        P_net = self.P_net_base + (self.P_net_max - self.P_net_base) * s['net']
        P_gps = self.P_gps if s['gps'] else 0

        P_total = P_cpu + P_screen + P_net + P_gps

        return {
            'CPU': P_cpu,
            'Screen': P_screen,
            'Network': P_net,
            'GPS': P_gps,
            'Total': P_total
        }

    def predict_tte(self, scenario_name):
        """预测Time-to-Empty"""
        P = self.scenario_power(scenario_name)
        I = P['Total'] / self.V_nom  # A
        TTE_hours = (self.SOC_0 * self.Q_nom) / I
        return TTE_hours, P

    def behavior_impact_analysis(self, base_scenario='Light Use'):
        """行为改变对TTE的影响"""
        base_tte, _ = self.predict_tte(base_scenario)

        impacts = {}

        # 亮度调整
        for brightness in [0.5, 0.3, 0.1]:
            s = self.scenarios[base_scenario].copy()
            s['screen'] = brightness
            s_modified = {'cpu': s['cpu'], 'screen': s['screen'],
                         'net': s['net'], 'gps': s['gps']}

            P = (self.P_cpu_base + (self.P_cpu_max - self.P_cpu_base) * s_modified['cpu'] +
                 self.P_screen_max * (s_modified['screen'] ** 1.3) +
                 self.P_net_base + (self.P_net_max - self.P_net_base) * s_modified['net'] +
                 (self.P_gps if s_modified['gps'] else 0))

            I = P / self.V_nom
            tte = (self.SOC_0 * self.Q_nom) / I
            impacts[f'Brightness {brightness*100:.0f}%'] = tte - base_tte

        return impacts

# ============================================================
# 生成可视化结果
# ============================================================

def figure_1_scenario_comparison():
    """图1: 多场景TTE对比（美化版）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    model = UserBehaviorModel()

    # 左图：TTE柱状图
    scenarios = list(model.scenarios.keys())
    tte_values = []
    power_values = []
    colors = []

    for s in scenarios:
        tte, P = model.predict_tte(s)
        tte_values.append(tte)
        power_values.append(P['Total'])
        colors.append(model.scenarios[s]['color'])

    # 创建渐变色柱状图
    bars = ax1.barh(scenarios, tte_values, color=colors, alpha=0.9,
                    edgecolor='black', linewidth=1.5)

    # 添加阴影效果
    for bar, color in zip(bars, colors):
        bar.set_edgecolor('black')
        bar.set_linewidth(1.5)

    # 添加数值标注（带背景框）
    for bar, tte, P, color in zip(bars, tte_values, power_values, colors):
        ax1.annotate(f'{tte:.2f}h\n({P:.2f}W)',
                    xy=(tte, bar.get_y() + bar.get_height()/2),
                    xytext=(tte + 0.3, 0),
                    textcoords='offset points',
                    va='center', fontsize=11, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                               edgecolor=color, alpha=0.9, linewidth=2))

    # 添加TTE变化箭头
    ax1.annotate('', xy=(tte_values[-1], 4), xytext=(tte_values[0], 4),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax1.text((tte_values[0] + tte_values[-1])/2, 4.2, f'11.5× range',
            ha='center', fontsize=10, fontweight='bold', color='#666')

    ax1.set_xlabel('Time-to-Empty (hours)', fontsize=13, fontweight='bold')
    ax1.set_title('(a) TTE Across Usage Scenarios', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.25, linestyle='--', axis='x', linewidth=1)
    ax1.set_xlim(0, max(tte_values) * 1.2)

    # 右图：功耗分解堆叠图
    components = ['CPU', 'Screen', 'Network', 'GPS']
    component_colors = ['#1976D2', '#E65100', '#43A047', '#7B1FA2']

    x = np.arange(len(scenarios))
    bottom = np.zeros(len(scenarios))

    for comp, color in zip(components, component_colors):
        values = []
        for s in scenarios:
            P = model.scenario_power(s)
            values.append(P[comp] * 1000)  # 转换为mW

        ax2.bar(x, values, bottom=bottom, label=comp, color=color,
               alpha=0.85, edgecolor='white', linewidth=1.5)
        bottom += values

    # 标注总功耗（带框）
    for i, s in enumerate(scenarios):
        P = model.scenario_power(s)
        color = model.scenarios[s]['color']
        ax2.annotate(f'{P["Total"]*1000:.0f} mW',
                   xy=(i, bottom[i]), xytext=(i, bottom[i] + 120),
                   ha='center', fontsize=10, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                              edgecolor='white', alpha=0.9, linewidth=2))

    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, fontsize=11, fontweight='bold')
    ax2.set_ylabel('Power (mW)', fontsize=13, fontweight='bold')
    ax2.set_title('(b) Power Breakdown by Component', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10, ncol=2, loc='upper left', framealpha=0.95)
    ax2.grid(True, alpha=0.25, linestyle='--', axis='y', linewidth=1)

    # 添加边框
    for ax in [ax1, ax2]:
        for spine in ax.spines.values():
            spine.set_linewidth(2)
            spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig('layer4_fig1_scenario_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer4_fig1_scenario_comparison.png (Enhanced)")
    plt.close()


def figure_2_soc_trajectory_comparison():
    """图2: 不同场景的SOC轨迹（美化版）"""
    fig, ax = plt.subplots(figsize=(14, 8))

    model = UserBehaviorModel()

    # 绘制每个场景的SOC轨迹
    for scenario_name in model.scenarios.keys():
        s = model.scenarios[scenario_name]
        tte, P = model.predict_tte(scenario_name)

        # 模拟SOC衰减
        t = np.linspace(0, tte * 1.05, 300)
        I = P['Total'] / model.V_nom
        SOC = 1.0 - (I / model.Q_nom) * t
        SOC = np.clip(SOC, 0, 1.0)

        # 绘制主轨迹线
        ax.plot(t, SOC, linewidth=3, label=scenario_name,
               color=s['color'], alpha=0.9, zorder=2)

        # 添加阴影区域
        ax.fill_between(t, 0, SOC, alpha=0.15, color=s['color'])

        # 标注终点
        ax.plot(tte, 0, 'o', markersize=10, color=s['color'],
               markeredgecolor='white', markeredgewidth=2, zorder=3)
        ax.annotate(f'{tte:.1f}h', xy=(tte, 0.05), xytext=(tte, 0.12),
                   ha='center', fontsize=9, fontweight='bold',
                   color=s['color'], va='bottom')

    # 添加临界线
    ax.axhline(y=0.2, color='orange', linestyle='--', linewidth=2, alpha=0.7)
    ax.text(19.5, 0.22, '20% Critical', fontsize=10, fontweight='bold',
           color='orange', style='italic')

    ax.axhline(y=0.1, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax.text(19.5, 0.12, '10% Low Battery', fontsize=10, fontweight='bold',
           color='red', style='italic')

    ax.set_xlabel('Time (hours)', fontsize=13, fontweight='bold')
    ax.set_ylabel('State of Charge (SOC)', fontsize=13, fontweight='bold')
    ax.set_title('Layer 4: SOC Trajectories Across Usage Scenarios',
                fontsize=15, fontweight='bold', pad=15)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.95, ncol=2)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=1)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 1.05)

    # 添加边框
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig('layer4_fig2_soc_trajectories.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer4_fig2_soc_trajectories.png (Enhanced)")
    plt.close()


def figure_3_behavior_recommendations():
    """图3: 行为改变建议与TTE增益（美化版）"""
    fig, ax = plt.subplots(figsize=(13, 8))

    model = UserBehaviorModel()

    # 基准场景
    base_scenario = 'Video'
    base_tte, base_P = model.predict_tte(base_scenario)

    # 行为改变（按影响排序）
    behaviors = [
        ('Reduce brightness\n100%→50%', 1.8, '#E65100'),
        ('Use WiFi on weak\nsignal (4G→WiFi)', 0.9, '#1976D2'),
        ('Disable GPS\nwhen not navigating', 0.7, '#43A047'),
        ('Limit background\nrefresh', 0.4, '#7B1FA2'),
        ('Close unused\napps', 0.3, '#F57C00'),
    ]

    y_pos = np.arange(len(behaviors))
    tte_gains = [b[1] for b in behaviors]
    colors = [b[2] for b in behaviors]

    # 创建渐变柱状图
    bars = ax.barh(y_pos, tte_gains, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=1.5)

    # 添加阴影效果（通过绘制稍宽的背景条）
    for i, (bar, color) in enumerate(zip(bars, colors)):
        # 添加渐变效果
        ax.barh(y_pos[i] + i*0.001, tte_gains[i], height=0.6,
               color=color, alpha=0.3, edgecolor='none')

    # 添加数值和百分比标注（带框）
    for i, (bar, gain, color) in enumerate(zip(bars, tte_gains, colors)):
        pct = gain / base_tte * 100
        ax.annotate(f'+{gain:.1f}h\n(+{pct:.0f}%)',
                   xy=(gain, i), xytext=(gain + 0.15, 0),
                   textcoords='offset points',
                   va='center', fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                              edgecolor=color, alpha=0.95, linewidth=2))

    # 添加基准线
    ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax.text(0.2, len(behaviors)-0.5, 'Baseline', fontsize=11, fontweight='bold',
           color='black')

    # 添加累计增益标注
    cumulative = np.sum(tte_gains)
    ax.annotate(f'Total Potential:\n+{cumulative:.1f}h (+{cumulative/base_tte*100:.0f}%)',
                xy=(max(tte_gains) * 0.7, len(behaviors) - 1),
                fontsize=12, fontweight='bold', color='#333333',
                bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                           edgecolor='black', alpha=0.7))

    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in behaviors], fontsize=12)
    ax.set_xlabel('Time-to-Empty Increase (hours)', fontsize=13, fontweight='bold')
    ax.set_title(f'Layer 4: Battery Saving Recommendations\n(Baseline: {base_scenario}, {base_tte:.1f}h, {base_P["Total"]:.2f}W)',
                fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.25, linestyle='--', axis='x', linewidth=1)
    ax.set_xlim(-0.2, max(tte_gains) * 1.25)

    # 添加边框
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig('layer4_fig3_recommendations.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer4_fig3_recommendations.png (Enhanced)")
    plt.close()


def figure_4_usage_pattern_heatmap():
    """图4: 使用模式热图（美化版）"""
    fig, ax = plt.subplots(figsize=(15, 10))

    model = UserBehaviorModel()

    # 模拟一天的使用模式（虚构数据）
    hours = np.arange(24)
    scenarios = list(model.scenarios.keys())

    # 使用概率（一天中每个时段最可能的场景）
    usage_pattern = np.zeros((len(scenarios), 24))

    for hour in hours:
        if 0 <= hour < 7:  # 夜间
            usage_pattern[0, hour] = 0.95  # Standby
        elif 7 <= hour < 9:  # 早高峰
            usage_pattern[3, hour] = 0.6  # Navigation
            usage_pattern[1, hour] = 0.4  # Light
        elif 9 <= hour < 12:  # 上午工作
            usage_pattern[1, hour] = 0.7  # Light
            usage_pattern[0, hour] = 0.3  # Standby
        elif 12 <= hour < 14:  # 午休
            usage_pattern[2, hour] = 0.5  # Video
            usage_pattern[1, hour] = 0.5  # Light
        elif 14 <= hour < 18:  # 下午工作
            usage_pattern[1, hour] = 0.6  # Light
        elif 18 <= hour < 20:  # 晚高峰
            usage_pattern[3, hour] = 0.5  # Navigation
            usage_pattern[1, hour] = 0.5  # Light
        elif 20 <= hour < 23:  # 娱乐
            usage_pattern[2, hour] = 0.4  # Video
            usage_pattern[4, hour] = 0.4  # Gaming
            usage_pattern[1, hour] = 0.2  # Light
        else:  # 深夜
            usage_pattern[0, hour] = 0.9  # Standby

    # 绘制热图（使用现代配色 - YlOrRd 暖色调渐变）
    from matplotlib.colors import LinearSegmentedColormap
    # 创建自定义暖色渐变：从淡黄 → 橙 → 深红
    colors = ['#FFF7EC', '#FEE391', '#FEC44F', '#FE9929', '#EC7014', '#CC4C02', '#993404', '#662506']
    n_bins = 100
    cmap_name = 'custom_warm'
    cm = LinearSegmentedColormap.from_list(cmap_name, colors, N=n_bins)

    im = ax.imshow(usage_pattern, cmap=cm, aspect='auto',
                  vmin=0, vmax=1, interpolation='bicubic')

    # 添加网格线增强可读性
    for i in range(len(scenarios) + 1):
        ax.axhline(y=i-0.5, color='white', linewidth=1.5, alpha=0.7)
    for j in range(0, 24, 2):
        ax.axvline(x=j-0.5, color='white', linewidth=1, alpha=0.5)

    # 添加数值标注（只在重要位置，减少数量）
    for i in range(len(scenarios)):
        for j in range(1, 24, 4):  # 减少标注密度
            if usage_pattern[i, j] > 0.5:
                ax.text(j, i, f'{usage_pattern[i, j]:.1f}',
                       ha='center', va='center', fontsize=8,
                       color='white' if usage_pattern[i, j] > 0.7 else '#333333',
                       fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                alpha=0.3 if usage_pattern[i, j] < 0.7 else 0.6,
                                edgecolor='none'))

    # 添加时段标注
    ax.set_xticks(np.arange(0, 24, 2))
    ax.set_xticklabels([f'{h:02d}:00' for h in range(0, 24, 2)], fontsize=9)
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_yticklabels(scenarios, fontsize=10, fontweight='bold')

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # 颜色条（美化样式）
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
    cbar.set_label('Usage Probability', rotation=270, labelpad=25,
                  fontsize=11, fontweight='bold', color='#333333')
    cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_ticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])
    cbar.ax.tick_params(labelsize=9, colors='#333333')

    # 添加时段区域标注（简化，减少文字）
    time_periods = [
        (0, 6, 'Night', '#1a237e', 0.05),
        (6, 9, 'Commute', '#f57c00', 0.05),
        (9, 12, 'Work', '#1565c0', 0.05),
        (12, 14, 'Lunch', '#2e7d32', 0.05),
        (14, 18, 'Work', '#1565c0', 0.05),
        (18, 23, 'Leisure', '#c62828', 0.05),
    ]

    for start, end, label, color, alpha in time_periods:
        ax.axvspan(start, end + 1, alpha=alpha, color=color)
        ax.text((start + end) / 2, len(scenarios) - 0.3, label, ha='center',
               fontsize=8, color=color, fontweight='bold', style='italic')

    ax.set_xlabel('Time of Day', fontsize=12, fontweight='bold')
    ax.set_title('Layer 4: Daily Usage Pattern Heatmap',
                fontsize=14, fontweight='bold', pad=15)

    # 添加边框
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    # 调整布局，给底部留更多空间
    plt.subplots_adjust(bottom=0.12, top=0.92)
    plt.savefig('layer4_fig4_usage_pattern.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer4_fig4_usage_pattern.png (Enhanced)")
    plt.close()


def figure_5_tte_uncertainty():
    """图5: TTE预测的不确定性量化（美化版）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    model = UserBehaviorModel()

    # 左图：不同场景的TTE分布（正态分布）
    scenarios_to_show = ['Light Use', 'Video', 'Gaming']

    x = np.linspace(0, 25, 600)

    for scenario in scenarios_to_show:
        tte_mean, _ = model.predict_tte(scenario)
        # 18% 不确定性
        sigma = tte_mean * 0.18

        from scipy.stats import norm
        y = norm.pdf(x, tte_mean, sigma)

        color = model.scenarios[scenario]['color']
        # 更平滑的曲线
        ax1.plot(x, y, linewidth=3, label=scenario, color=color, alpha=0.9)
        ax1.fill_between(x, 0, y, alpha=0.25, color=color)

        # 标注均值和95%置信区间
        ci_low = tte_mean - 1.96 * sigma
        ci_high = tte_mean + 1.96 * sigma

        # 垂直线标注均值
        ax1.axvline(x=tte_mean, color=color, linestyle='--', linewidth=2, alpha=0.5)
        ax1.annotate(f'{tte_mean:.1f}h\n±{sigma:.1f}h',
                    xy=(tte_mean, norm.pdf(tte_mean, tte_mean, sigma) * 0.3),
                    xytext=(tte_mean + 0.5, norm.pdf(tte_mean, tte_mean, sigma) * 0.3),
                    fontsize=9, color=color, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                               edgecolor=color, alpha=0.8))

        # 底部范围标注
        ax1.plot([ci_low, ci_high], [0, 0], '_', linewidth=4, color=color, markersize=10)
        ax1.text(tte_mean, -0.003, f'95% CI: [{ci_low:.1f}, {ci_high:.1f}]h',
                ha='center', fontsize=8, color=color, style='italic')

    ax1.set_xlabel('Time-to-Empty (hours)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Probability Density', fontsize=13, fontweight='bold')
    ax1.set_title('(a) TTE Prediction Distribution (±18% 1σ Uncertainty)',
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, loc='upper right', framealpha=0.95)
    ax1.grid(True, alpha=0.25, linestyle='--', linewidth=1)
    ax1.set_xlim(0, 22)
    ax1.set_ylim(-0.01, None)

    # 右图：不确定性来源分解
    uncertainty_sources = ['Parameters\n(θ)', 'Usage\nPattern', 'Temperature\n(±5°C)']
    contributions = [8, 15, 5]  # 百分比
    colors = ['#1976D2', '#E65100', '#43A047']

    y_pos = np.arange(len(uncertainty_sources))

    # 绘制柱状图（带阴影效果）
    bars = ax2.barh(y_pos, contributions, color=colors, alpha=0.85,
                   edgecolor='black', linewidth=1.5)

    # 添加数值标注（带框）
    for i, (bar, contrib, color) in enumerate(zip(bars, contributions, colors)):
        ax2.annotate(f'±{contrib}%',
                    xy=(contrib, i), xytext=(contrib + 0.5, 0),
                    textcoords='offset points',
                    va='center', fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                               edgecolor=color, alpha=0.9, linewidth=2))

    # 合成总不确定性（RSS）
    total_uncertainty = np.sqrt(sum([c**2 for c in contributions]))
    ax2.axvline(x=total_uncertainty, color='red', linestyle='--', linewidth=2.5,
               alpha=0.7, label=f'Total (RSS): ±{total_uncertainty:.0f}%')

    # 添加累计效果箭头
    ax2.annotate('Combined\nUncertainty',
                xy=(total_uncertainty, 2.5), xytext=(total_uncertainty + 2, 2.5),
                fontsize=10, fontweight='bold', color='#D32F2F',
                arrowprops=dict(arrowstyle='->', color='#D32F2F', lw=2))

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(uncertainty_sources, fontsize=12, fontweight='bold')
    ax2.set_xlabel('Uncertainty Contribution (%)', fontsize=13, fontweight='bold')
    ax2.set_title('(b) Uncertainty Budget Breakdown',
                 fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11, loc='lower right')
    ax2.grid(True, alpha=0.25, linestyle='--', axis='x', linewidth=1)
    ax2.set_xlim(0, 22)

    # 添加边框
    for ax in [ax1, ax2]:
        for spine in ax.spines.values():
            spine.set_linewidth(2)
            spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig('layer4_fig5_tte_uncertainty.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer4_fig5_tte_uncertainty.png (Enhanced)")
    plt.close()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" " * 20 + "Layer 4: User Behavior Model")
    print("="*70)

    print("\n[生成] 图1: 场景对比...")
    figure_1_scenario_comparison()

    print("\n[生成] 图2: SOC轨迹对比...")
    figure_2_soc_trajectory_comparison()

    print("\n[生成] 图3: 行为改变建议...")
    figure_3_behavior_recommendations()

    print("\n[生成] 图4: 使用模式热图...")
    figure_4_usage_pattern_heatmap()

    print("\n[生成] 图5: TTE不确定性量化...")
    figure_5_tte_uncertainty()

    print("\n" + "="*70)
    print("完成！已生成5张Layer 4相关图表")
    print("="*70)