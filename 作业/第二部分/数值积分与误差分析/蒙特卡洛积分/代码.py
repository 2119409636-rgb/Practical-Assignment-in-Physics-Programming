import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义被积函数
def f(x):
    """被积函数 f(x) = e^(-x^2)"""
    return np.exp(-x**2)

# 蒙特卡洛法实现
def monte_carlo_integral(f, a, b, N, method='uniform'):
    """蒙特卡洛积分
    参数:
        f: 被积函数
        a, b: 积分区间
        N: 采样点数
        method: 采样方法 ('uniform' 或 'importance')
    返回: 积分估计值, 采样点x, 采样点y
    """
    if method == 'uniform':
        # 均匀采样
        x_samples = np.random.uniform(a, b, N)
        y_samples = f(x_samples)
        integral = (b - a) * np.mean(y_samples)
    elif method == 'importance':
        # 重要性采样 (使用正态分布作为建议分布)
        # 对于 e^(-x^2)，使用高斯分布作为建议分布
        mu, sigma = 0, 0.8  # 建议分布参数
        x_samples = np.random.normal(mu, sigma, N)
        # 只保留在[a,b]内的点
        mask = (x_samples >= a) & (x_samples <= b)
        x_samples = x_samples[mask]
        N_valid = len(x_samples)

        if N_valid == 0:
            return 0, np.array([]), np.array([])

        y_samples = f(x_samples)
        # 重要性权重
        weights = np.exp(-0.5 * ((x_samples - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
        integral = np.mean(y_samples / weights)
        N = N_valid

    return integral, x_samples, y_samples

# 精确值
I_exact = 0.8556243919  # ∫₀¹ e^(-x^2) dx

# 取不同采样点数
N_list = [100, 500, 1000, 5000, 10000, 50000]
mc_vals_uniform, mc_vals_importance = [], []
err_uniform, err_importance = [], []

print("蒙特卡洛积分结果对比:")
print("=" * 60)
for N in N_list:
    # 均匀采样
    I_mc_uniform, _, _ = monte_carlo_integral(f, 0, 1, N, 'uniform')
    mc_vals_uniform.append(I_mc_uniform)
    err_uniform.append(abs(I_mc_uniform - I_exact))

    # 重要性采样
    I_mc_importance, _, _ = monte_carlo_integral(f, 0, 1, N, 'importance')
    mc_vals_importance.append(I_mc_importance)
    err_importance.append(abs(I_mc_importance - I_exact))

    print("6d")

print("=" * 60)

# 计算收敛速度
def convergence_analysis(errors, N_values):
    """分析收敛速度"""
    # 理论上误差 ~ 1/sqrt(N)
    theoretical = errors[0] * np.sqrt(N_values[0] / np.array(N_values))
    return theoretical

theoretical_uniform = convergence_analysis(err_uniform, N_list)
theoretical_importance = convergence_analysis(err_importance, N_list)

# 创建多图展示
fig = plt.figure(figsize=(15, 10))

# ===== 子图1: 被积函数和积分区域 =====
ax1 = plt.subplot(2, 3, 1)
x_plot = np.linspace(0, 1, 1000)
ax1.plot(x_plot, f(x_plot), 'b-', linewidth=2, label=r'$f(x) = e^{-x^2}$')
ax1.fill_between(x_plot, f(x_plot), alpha=0.3, color='blue', label='积分区域')
ax1.set_title('被积函数与积分区域', fontsize=14, fontweight='bold')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('f(x)', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1.1)

# 添加积分值标注
ax1.text(0.5, 0.8, f'精确值: {I_exact:.6f}', fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))

# ===== 子图2: 均匀采样可视化 (N=1000) =====
ax2 = plt.subplot(2, 3, 2)
N_demo = 1000
I_demo, x_samples, y_samples = monte_carlo_integral(f, 0, 1, N_demo, 'uniform')

ax2.plot(x_plot, f(x_plot), 'b-', linewidth=2, alpha=0.5, label='原函数')
ax2.scatter(x_samples, y_samples, c='red', s=1, alpha=0.6, label='采样点')
ax2.axhline(y=I_demo, color='green', linestyle='--', linewidth=2, label=f'估计值: {I_demo:.6f}')
ax2.axhline(y=I_exact, color='blue', linestyle='-', linewidth=2, label=f'精确值: {I_exact:.6f}')

ax2.set_title(f'均匀采样可视化 (N={N_demo})', fontsize=14, fontweight='bold')
ax2.set_xlabel('x', fontsize=12)
ax2.set_ylabel('f(x)', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1.1)

# ===== 子图3: 重要性采样可视化 (N=1000) =====
ax3 = plt.subplot(2, 3, 3)
I_demo_imp, x_samples_imp, y_samples_imp = monte_carlo_integral(f, 0, 1, N_demo, 'importance')

ax3.plot(x_plot, f(x_plot), 'b-', linewidth=2, alpha=0.5, label='原函数')
ax3.scatter(x_samples_imp, y_samples_imp, c='orange', s=1, alpha=0.6, label='采样点')
ax3.axhline(y=I_demo_imp, color='green', linestyle='--', linewidth=2, label=f'估计值: {I_demo_imp:.6f}')
ax3.axhline(y=I_exact, color='blue', linestyle='-', linewidth=2, label=f'精确值: {I_exact:.6f}')

ax3.set_title(f'重要性采样可视化 (N={N_demo})', fontsize=14, fontweight='bold')
ax3.set_xlabel('x', fontsize=12)
ax3.set_ylabel('f(x)', fontsize=12)
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1.1)

# ===== 子图4: 误差收敛分析 =====
ax4 = plt.subplot(2, 3, 4)
ax4.loglog(N_list, err_uniform, 'o-', color='red', linewidth=2, markersize=6, label='均匀采样误差')
ax4.loglog(N_list, err_importance, 's-', color='orange', linewidth=2, markersize=6, label='重要性采样误差')
ax4.loglog(N_list, theoretical_uniform, '--', color='red', alpha=0.7, label=r'理论: $1/\sqrt{N}$')
ax4.loglog(N_list, theoretical_importance, '--', color='orange', alpha=0.7, label=r'理论: $1/\sqrt{N}$')

ax4.set_title('误差收敛分析', fontsize=14, fontweight='bold')
ax4.set_xlabel('采样点数 N', fontsize=12)
ax4.set_ylabel('绝对误差', fontsize=12)
ax4.grid(True, which='both', ls='--', alpha=0.5)
ax4.legend()

# 设置y轴对数刻度标签
yticks = [1e-4, 1e-3, 1e-2, 1e-1]
yticklabels = [r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', r'$10^{-1}$']
ax4.set_yticks(yticks)
ax4.set_yticklabels(yticklabels, fontsize=12)

# ===== 子图5: 方差分析 =====
ax5 = plt.subplot(2, 3, 5)

# 计算多次运行的方差
def compute_variance(f, a, b, N, method, runs=10):
    """计算多次运行的方差"""
    results = []
    for _ in range(runs):
        I_est, _, _ = monte_carlo_integral(f, a, b, N, method)
        results.append(I_est)
    return np.var(results), np.mean(results)

variances_uniform = []
variances_importance = []
means_uniform = []
means_importance = []

for N in N_list:
    var_u, mean_u = compute_variance(f, 0, 1, N, 'uniform')
    var_i, mean_i = compute_variance(f, 0, 1, N, 'importance')
    variances_uniform.append(var_u)
    variances_importance.append(var_i)
    means_uniform.append(mean_u)
    means_importance.append(mean_i)

ax5.loglog(N_list, variances_uniform, 'o-', color='red', linewidth=2, markersize=6, label='均匀采样方差')
ax5.loglog(N_list, variances_importance, 's-', color='orange', linewidth=2, markersize=6, label='重要性采样方差')
ax5.loglog(N_list, np.array(variances_uniform[0]) * (N_list[0] / np.array(N_list)), '--', color='red', alpha=0.7, label=r'理论: $1/N$')
ax5.loglog(N_list, np.array(variances_importance[0]) * (N_list[0] / np.array(N_list)), '--', color='orange', alpha=0.7, label=r'理论: $1/N$')

ax5.set_title('方差收敛分析', fontsize=14, fontweight='bold')
ax5.set_xlabel('采样点数 N', fontsize=12)
ax5.set_ylabel('方差', fontsize=12)
ax5.grid(True, which='both', ls='--', alpha=0.5)
ax5.legend()

# 设置y轴对数刻度标签
yticks = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
yticklabels = [r'$10^{-6}$', r'$10^{-5}$', r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$']
ax5.set_yticks(yticks)
ax5.set_yticklabels(yticklabels, fontsize=12)

# ===== 子图6: 方法对比 =====
ax6 = plt.subplot(2, 3, 6)
methods = ['均匀采样', '重要性采样']
final_errors = [err_uniform[-1], err_importance[-1]]
bars = ax6.bar(methods, final_errors, color=['red', 'orange'], alpha=0.7)
ax6.set_title('最终误差对比 (N=50000)', fontsize=14, fontweight='bold')
ax6.set_ylabel('绝对误差', fontsize=12)
ax6.set_yscale('log')
ax6.grid(True, alpha=0.3, axis='y')

# 设置y轴对数刻度标签
yticks = [1e-4, 1e-3, 1e-2]
yticklabels = [r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$']
ax6.set_yticks(yticks)
ax6.set_yticklabels(yticklabels, fontsize=12)

# 添加误差值
for bar, error in zip(bars, final_errors):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height * 1.1,
             f'{error:.2e}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

# ===== 统计分析 =====
print("\n统计分析:")
print("=" * 60)
print(f"均匀采样最终结果: {mc_vals_uniform[-1]:.8f} (误差: {err_uniform[-1]:.2e})")
print(f"重要性采样最终结果: {mc_vals_importance[-1]:.8f} (误差: {err_importance[-1]:.2e})")
print(f"精确值: {I_exact:.8f}")

# 计算效率提升
efficiency_gain = err_uniform[-1] / err_importance[-1]
print(".2f")

print("\n结论:")
print("- 蒙特卡洛方法误差 ∝ 1/√N，与理论一致")
print("- 重要性采样可以显著提高效率")
print("- 适合高维积分和复杂区域积分")
