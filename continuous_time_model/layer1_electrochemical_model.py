"""
====================================================
Layer 1: Battery Electrochemical Physical Model
====================================================

基于电化学原理的连续时间电池模型
- 质量守恒（锂离子）
- 电荷守恒(SOC动力学)
- Arrhenius动力学(温度依赖)
- SEI膜生长(容量衰减)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# ============================================================
# 电化学物理模型
# ============================================================

class ElectrochemicalModel:
    """电化学电池物理模型"""

    def __init__(self, Q_nom=4.0, R_nom=0.1):
        self.Q_nom = Q_nom  # 标称容量 (Ah)
        self.R_nom = R_nom  # 标称内阻 (Ω)
        self.R_gas = 8.314  # 气体常数

        # 老化参数（从CALCE数据估计）
        self.k_sei = 1e-5        # SEI生长速率
        self.E_a = 20000         # 活化能 (J/mol)
        self.alpha = 0.5         # 传递系数

    def arrhenius(self, T):
        """Arrhenius方程：温度依赖性"""
        T_kelvin = T + 273.15
        T_ref = 298.15  # 25°C
        return np.exp(-self.E_a / self.R_gas * (1/T_kelvin - 1/T_ref))

    def sei_growth_rate(self, SOC, T):
        """SEI膜生长速率"""
        k_T = self.k_sei * self.arrhenius(T)
        soc_factor = 1 + 2 * SOC  # 高SOC加速
        return k_T * soc_factor

    def dynamics(self, state, t, current):
        """ODE系统:[SOC, Q, SoH]"""
        SOC, Q, SoH = state

        # 数值保护
        SOC = np.clip(SOC, 0.01, 0.99)
        Q = max(Q, 0.5)

        # SOC动力学（电荷守恒）
        eta = 0.99  # 库仑效率
        dSOC_dt = -current / Q * eta

        # 容量衰减（SEI生长）
        T = 25  # 假设恒温
        dQ_dt = -self.sei_growth_rate(SOC, T) * 0.01  # 简化

        # SoH演化
        dSoH_dt = dQ_dt / self.Q_nom

        return [dSOC_dt, dQ_dt, dSoH_dt]

    def simulate(self, current, t_span, initial_state=None):
        """模拟放电过程"""
        if initial_state is None:
            initial_state = [1.0, self.Q_nom, 1.0]

        states = odeint(self.dynamics, initial_state, t_span, args=(current,))
        return states

# ============================================================
# 生成可视化结果
# ============================================================

def figure_1_soc_trajectories():
    """图1: 不同放电倍率下的SOC轨迹"""
    fig, ax = plt.subplots(figsize=(10, 6))

    discharge_rates = [0.5, 1.0, 2.0, 3.0]  # C-rate
    colors = ['#2E7D32', '#1976D2', '#F57C00', '#C62828']

    model = ElectrochemicalModel()

    for rate, color in zip(discharge_rates, colors):
        current = rate * model.Q_nom  # A
        t = np.linspace(0, 3, 1000)  # 3小时
        states = model.simulate(current, t)
        SOC = states[:, 0]

        # 只画到SOC>0的部分
        valid_idx = SOC > 0.01
        ax.plot(t[valid_idx]/60, SOC[valid_idx], linewidth=2.5,
                label=f'{rate}C ({current:.1f}A)', color=color)

    ax.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
    ax.set_ylabel('State of Charge (SOC)', fontsize=12, fontweight='bold')
    ax.set_title('Layer 1: SOC Trajectories at Different Discharge Rates',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig('layer1_fig1_soc_trajectories.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer1_fig1_soc_trajectories.png")
    plt.close()


def figure_2_capacity_fade():
    """图2: 容量衰减曲线（循环老化）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    model = ElectrochemicalModel()

    # 左图：容量衰减曲线
    cycles = np.arange(0, 500)
    Q_nom = model.Q_nom

    # 简化的衰减模型
    for T, color, label in [(25, '#1976D2', '25°C'),
                            (45, '#C62828', '45°C')]:
        k_T = model.k_sei * model.arrhenius(T)
        Q_cycle = Q_nom * (1 - k_T * cycles * 0.1)  # 简化模型
        SoH = Q_cycle / Q_nom

        ax1.plot(cycles, SoH, linewidth=2.5, label=label, color=color)

    ax1.set_xlabel('Cycle Number', fontsize=12, fontweight='bold')
    ax1.set_ylabel('State of Health (SoH)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Capacity Fade vs Cycles', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim(0.6, 1.05)

    # 右图：Arrhenius温度依赖
    temperatures = np.linspace(0, 60, 100)
    rates = [model.arrhenius(T) for T in temperatures]

    ax2.plot(temperatures, rates, linewidth=2.5, color='#E65100')
    ax2.fill_between(temperatures, 0, rates, alpha=0.2, color='#E65100')

    ax2.set_xlabel('Temperature (°C)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Relative Reaction Rate', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Arrhenius Temperature Dependence', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')

    # 标注工作温度范围
    ax2.axvspan(15, 35, alpha=0.15, color='green', label='Normal operating')
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('layer1_fig2_capacity_fade.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer1_fig2_capacity_fade.png")
    plt.close()


def figure_3_voltage_characteristics():
    """图3: 电压特性曲线"""
    fig, ax = plt.subplots(figsize=(10, 6))

    # OCV-SOC关系（经验公式）
    SOC = np.linspace(0.05, 1.0, 100)
    OCV = 3.2 + 1.0 * SOC - 0.3 * SOC**2 + 0.05 * np.log(SOC / (1 - SOC))

    ax.plot(SOC * 100, OCV, linewidth=3, color='#7B1FA2', label='OCV')

    # 不同电流下的端电压
    for current, color, linestyle in [(0.5, '#1976D2', '-'),
                                       (1.5, '#F57C00', '--'),
                                       (3.0, '#C62828', '-.')]:
        R = 0.1 * (1 + 0.5 * (1 - SOC))  # SOC相关的内阻
        V_terminal = OCV - current * R
        ax.plot(SOC * 100, V_terminal, linewidth=2,
                linestyle=linestyle, color=color, label=f'I = {current}A')

    ax.set_xlabel('SOC (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Voltage (V)', fontsize=12, fontweight='bold')
    ax.set_title('Layer 1: Voltage Characteristics vs SOC',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(0, 100)
    ax.set_ylim(2.8, 4.3)

    plt.tight_layout()
    plt.savefig('layer1_fig3_voltage_characteristics.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer1_fig3_voltage_characteristics.png")
    plt.close()


def figure_4_phase_plane():
    """图4: 相平面分析（美化版）"""
    fig, ax = plt.subplots(figsize=(12, 10))

    model = ElectrochemicalModel()

    # 创建更细的网格
    SOC_range = np.linspace(0.05, 1.0, 25)
    Q_range = np.linspace(1.5, 4.2, 25)
    SOC_grid, Q_grid = np.meshgrid(SOC_range, Q_range)

    current = 1.0  # 1A
    T = 25  # 温度

    # 计算导数
    dSOC = -current / Q_grid
    dQ = -model.sei_growth_rate(SOC_grid, T) * 0.01

    # 计算速率大小（用于颜色）
    speed = np.sqrt(dSOC**2 + dQ**2)

    # 绘制流线图（更现代的向量场表示）
    strm = ax.streamplot(SOC_grid * 100, Q_grid, dSOC, dQ,
                        color=speed, cmap='viridis',
                        linewidth=1.2, arrowsize=1.5,
                        density=1.5, norm=plt.Normalize(vmin=0, vmax=np.max(speed)))

    # 添加colorbar
    cbar = plt.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('State Evolution Rate', rotation=270, labelpad=20,
                  fontsize=12, fontweight='bold')

    # 绘制多条轨迹，使用渐变色
    colors_trajectories = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 6))

    for idx, SOC0 in enumerate([1.0, 0.9, 0.8, 0.7, 0.6, 0.5]):
        states = model.simulate(current, np.linspace(0, 5, 800),
                              initial_state=[SOC0, 4.0, 1.0])

        # 绘制轨迹
        ax.plot(states[:, 0] * 100, states[:, 1],
               linewidth=3, color=colors_trajectories[idx],
               label=f'SOC₀ = {SOC0:.1f}',
               alpha=0.9, zorder=3)

        # 添加方向箭头
        mid_idx = len(states) // 3
        dx = states[mid_idx+5, 0] - states[mid_idx, 0]
        dy = states[mid_idx+5, 1] - states[mid_idx, 1]
        ax.arrow(states[mid_idx, 0] * 100, states[mid_idx, 1],
                dx * 100 * 20, dy * 20,
                head_width=0.08, head_length=0.1,
                fc=colors_trajectories[idx], ec=colors_trajectories[idx],
                zorder=4, alpha=0.8)

        # 标记起点
        ax.plot(SOC0 * 100, 4.0, 'o', markersize=10,
               color=colors_trajectories[idx],
               markeredgecolor='white', markeredgewidth=2, zorder=5)

    # 标注关键区域
    # 高SOC低衰减区域
    ax.annotate('High SOC\nLow Aging', xy=(85, 3.8), xytext=(75, 3.5),
               fontsize=10, color='darkgreen', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.6),
               arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))

    # 低SOC高衰减区域
    ax.annotate('Low SOC\nHigh Aging', xy=(20, 3.7), xytext=(30, 3.3),
               fontsize=10, color='darkred', fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcoral', alpha=0.6),
               arrowprops=dict(arrowstyle='->', color='darkred', lw=2))

    # 临界SOC线
    ax.axvline(x=20, color='red', linestyle='--', linewidth=2, alpha=0.5,
              label='Critical SOC (20%)')
    ax.text(22, 4.0, 'Critical SOC\nThreshold', fontsize=9,
           color='red', style='italic', ha='left')

    # 设置标签和标题
    ax.set_xlabel('State of Charge SOC (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Battery Capacity Q (Ah)', fontsize=13, fontweight='bold')
    ax.set_title('Layer 1: Phase Plane Analysis - Battery Dynamics',
                fontsize=15, fontweight='bold', pad=20)

    # 改进图例
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95,
             shadow=True, fancybox=True, ncol=2)

    # 改进网格
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=1, color='gray')
    ax.set_xlim(0, 105)
    ax.set_ylim(1.5, 4.2)

    # 添加边框
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig('layer1_fig4_phase_plane.png', dpi=300, bbox_inches='tight')
    print("✓ Generated: layer1_fig4_phase_plane.png (Enhanced)")
    plt.close()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print(" " * 20 + "Layer 1: Electrochemical Model")
    print("="*70)

    print("\n[生成] 图1: SOC轨迹对比...")
    figure_1_soc_trajectories()

    print("\n[生成] 图2: 容量衰减与温度依赖...")
    figure_2_capacity_fade()

    print("\n[生成] 图3: 电压特性曲线...")
    figure_3_voltage_characteristics()

    print("\n[生成] 图4: 相平面分析...")
    figure_4_phase_plane()

    print("\n" + "="*70)
    print("完成！已生成4张Layer 1相关图表")
    print("="*70)