import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===== 物理参数 =====
L = 1.0  # 杆长 (m)
alpha = 0.01  # 热扩散系数 (m²/s)
Nx = 50  # 空间网格点数
Nt = 1000  # 时间步数
t_max = 5.0  # 最大时间 (s)

# ===== 1. 数值求解函数 =====
def heat_conduction_explicit(L, alpha, Nx, Nt, t_max):
    """一维热传导方程显式差分求解"""
    dx = L / (Nx - 1)  # 空间步长
    dt = t_max / Nt  # 时间步长
    r = alpha * dt / (dx ** 2)  # 稳定性参数

    print(f"稳定性参数 r = {r:.3f}")
    if r > 0.5:
        print("警告: r > 0.5, 数值解可能不稳定!")

    # 初始化温度数组
    x = np.linspace(0, L, Nx)
    T = np.zeros((Nt+1, Nx))

    # 初始条件
    T[0, :] = np.sin(np.pi * x)

    # 边界条件
    T[:, 0] = 0  # T(0,t) = 0
    T[:, -1] = 0  # T(L,t) = 0

    # 时间演化
    for n in range(Nt):
        for i in range(1, Nx-1):
            T[n+1, i] = T[n, i] + r * (T[n, i+1] - 2*T[n, i] + T[n, i-1])

    return x, T, r

# ===== 2. 解析解 =====
def analytical_solution(x, t, alpha):
    """解析解"""
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)

# ===== 3. 误差分析 =====
def calculate_error(T_numerical, T_analytical):
    """计算数值误差"""
    return np.abs(T_numerical - T_analytical)

# ===== 主程序 =====
if __name__ == "__main__":
    print("热传导的数值模拟")
    print("=" * 50)

    # 1. 数值求解
    print("\n1. 数值求解:")
    print("-" * 30)
    x, T, r = heat_conduction_explicit(L, alpha, Nx, Nt, t_max)

    # 2. 指定时间点的温度分布
    print("\n2. 指定时间点的温度分布:")
    print("-" * 30)
    time_points = [0, 0.1, 0.5, 1.0, 5.0]
    time_indices = [int(t * Nt / t_max) for t in time_points]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (t, idx) in enumerate(zip(time_points, time_indices)):
        if i < 5:  # 只绘制前5个时间点
            # 数值解
            axes[i].plot(x, T[idx], 'b-', linewidth=2, label='数值解')
            # 解析解
            T_ana = analytical_solution(x, t, alpha)
            axes[i].plot(x, T_ana, 'r--', linewidth=2, label='解析解')
            axes[i].set_title(f't = {t} s', fontsize=12)
            axes[i].set_xlabel('位置 x (m)')
            axes[i].set_ylabel('温度 T')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()

            # 计算误差
            error = calculate_error(T[idx], T_ana)
            max_error = np.max(error)
            print(f"t = {t}s: 最大误差 = {max_error:.6f}")

    # 误差随时间变化
    axes[5].plot(time_points, [np.max(calculate_error(T[int(t * Nt / t_max)], analytical_solution(x, t, alpha))) for t in time_points],
                'g-o', linewidth=2, markersize=8)
    axes[5].set_title('最大误差随时间变化', fontsize=12)
    axes[5].set_xlabel('时间 t (s)')
    axes[5].set_ylabel('最大误差')
    axes[5].grid(True, alpha=0.3)
    axes[5].set_yscale('log')

    # 设置y轴对数刻度标签
    yticks = [1e-6, 1e-4, 1e-2, 1e0]
    yticklabels = [r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$', r'$10^{0}$']
    axes[5].set_yticks(yticks)
    axes[5].set_yticklabels(yticklabels, fontsize=12)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4, wspace=0.3)  # 增加垂直和水平间距
    plt.show()

    # 3. 3D可视化
    print("\n3. 3D温度分布可视化:")
    print("-" * 30)

    # 创建时间网格
    t_plot = np.linspace(0, t_max, 100)
    X, T_mesh = np.meshgrid(x, t_plot)

    # 计算解析解在网格上的值
    Z = np.zeros_like(T_mesh)
    for i, t_val in enumerate(t_plot):
        Z[i, :] = analytical_solution(x, t_val, alpha)

    # 3D曲面图
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, T_mesh, Z, cmap='hot', alpha=0.8)
    ax.set_xlabel('位置 x (m)')
    ax.set_ylabel('时间 t (s)')
    ax.set_zlabel('温度 T')
    ax.set_title('热传导解析解3D分布', fontsize=14, fontweight='bold')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    plt.show()

    # 4. 数值解动画
    print("\n4. 数值解动画演示:")
    print("-" * 30)

    fig, ax = plt.subplots(figsize=(10, 6))
    line_num, = ax.plot([], [], 'b-', linewidth=3, label='数值解')
    line_ana, = ax.plot([], [], 'r--', linewidth=2, label='解析解')
    ax.set_xlim(0, L)
    ax.set_ylim(-1, 1)
    ax.set_xlabel('位置 x (m)')
    ax.set_ylabel('温度 T')
    ax.set_title('热传导数值模拟动画', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()

    time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                       fontsize=12, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    def init():
        line_num.set_data([], [])
        line_ana.set_data([], [])
        time_text.set_text('')
        return line_num, line_ana, time_text

    def animate(frame):
        idx = frame * 10  # 每10帧更新一次
        if idx < len(T):
            line_num.set_data(x, T[idx])
            t_current = idx * t_max / Nt
            T_ana_current = analytical_solution(x, t_current, alpha)
            line_ana.set_data(x, T_ana_current)
            time_text.set_text(f'时间: {t_current:.2f} s')
        return line_num, line_ana, time_text

    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                 frames=Nt//10, interval=50, blit=True)

    print("动画控制说明:")
    print("- 关闭窗口退出动画")

    plt.show()

    # ===== 详细结果输出 =====
    print("\n详细结果对比:")
    print("=" * 60)
    print("时间(s)".ljust(10), "数值解最大值".ljust(15), "解析解最大值".ljust(15), "最大误差".ljust(15))
    print("-" * 60)
    for t in time_points:
        idx = int(t * Nt / t_max)
        T_num_max = np.max(T[idx])
        T_ana = analytical_solution(x, t, alpha)
        T_ana_max = np.max(T_ana)
        error_max = np.max(calculate_error(T[idx], T_ana))
        print(f"{t:<10.1f}{T_num_max:<15.6f}{T_ana_max:<15.6f}{error_max:<15.6f}")
    print("=" * 60)

    print("\n结论:")
    print("- 数值解与解析解基本一致")
    print("- 随着时间推移，温度逐渐衰减")
    print("- 稳定性参数 r 影响数值解的准确性")
    print("- 动画展示了热量扩散过程")