import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体，保证图中可以显示中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义被积函数
def f(x):
    """被积函数 f(x) = sin(x)"""
    return np.sin(x)

# 梯形法实现
def trapezoidal_rule(f, a, b, n):
    """梯形法数值积分
    参数:
        f: 被积函数
        a, b: 积分区间
        n: 分割数
    返回: 积分值
    """
    x = np.linspace(a, b, n+1)
    y = f(x)
    h = (b - a) / n
    return h * (0.5*y[0] + np.sum(y[1:-1]) + 0.5*y[-1])

# Simpson法实现
def simpson_rule(f, a, b, n):
    """Simpson法数值积分，自动调整n为偶数
    参数:
        f: 被积函数
        a, b: 积分区间
        n: 分割数（自动调整为偶数）
    返回: 积分值
    """
    if n % 2 == 1:
        n += 1  # 确保n为偶数
    x = np.linspace(a, b, n+1)
    y = f(x)
    h = (b - a) / n
    return h/3 * (y[0] + 2*np.sum(y[2:n:2]) + 4*np.sum(y[1:n:2]) + y[n])

# 精确值
I_exact = 2.0

# 取不同分割数，计算误差
n_list = [4, 8, 16, 32, 64]
trap_vals, simp_vals = [], []
trap_err, simp_err = [], []

print("数值积分结果对比:")
print("=" * 50)
for n in n_list:
    I_trap = trapezoidal_rule(f, 0, np.pi, n)
    I_simp = simpson_rule(f, 0, np.pi, n)
    trap_vals.append(I_trap)
    simp_vals.append(I_simp)
    trap_err.append(abs(I_trap - I_exact))
    simp_err.append(abs(I_simp - I_exact))
    print(f"n={n:2d}, 梯形法: {I_trap:.6f}, Simpson法: {I_simp:.6f}, 误差: {trap_err[-1]:.2e}, {simp_err[-1]:.2e}")

print("=" * 50)

# 计算收敛阶数
def convergence_order(errors, h_values):
    """计算收敛阶数"""
    orders = []
    for i in range(1, len(errors)):
        if errors[i-1] > 0 and errors[i] > 0:
            order = np.log(errors[i]/errors[i-1]) / np.log(h_values[i]/h_values[i-1])
            orders.append(order)
    return orders

h_list = [np.pi / n for n in n_list]
trap_orders = convergence_order(trap_err, h_list)
simp_orders = convergence_order(simp_err, h_list)

print(f"梯形法收敛阶数: {trap_orders}")
print(f"Simpson法收敛阶数: {simp_orders}")

# 创建多图展示
fig = plt.figure(figsize=(15, 10))

# ===== 子图1: 被积函数和积分区域 =====
ax1 = plt.subplot(2, 3, 1)
x_plot = np.linspace(0, np.pi, 1000)
ax1.plot(x_plot, f(x_plot), 'b-', linewidth=2, label=r'$f(x) = \sin(x)$')
ax1.fill_between(x_plot, f(x_plot), alpha=0.3, color='blue', label='积分区域')
ax1.set_title('被积函数与积分区域', fontsize=14, fontweight='bold')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('f(x)', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim(0, np.pi)
ax1.set_ylim(0, 1.1)

# 添加积分值标注
ax1.text(np.pi/2, 0.5, f'精确值: {I_exact}', fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))

# ===== 子图2: 梯形法可视化 (n=8) =====
ax2 = plt.subplot(2, 3, 2)
n_demo = 8
x_demo = np.linspace(0, np.pi, n_demo+1)
y_demo = f(x_demo)
ax2.plot(x_plot, f(x_plot), 'b-', linewidth=2, alpha=0.5, label='原函数')
for i in range(n_demo):
    # 绘制梯形
    x_trap = [x_demo[i], x_demo[i], x_demo[i+1], x_demo[i+1]]
    y_trap = [0, y_demo[i], y_demo[i+1], 0]
    ax2.fill(x_trap, y_trap, alpha=0.4, color='orange', edgecolor='red', linewidth=1)
ax2.set_title(f'梯形法可视化 (n={n_demo})', fontsize=14, fontweight='bold')
ax2.set_xlabel('x', fontsize=12)
ax2.set_ylabel('f(x)', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, np.pi)
ax2.set_ylim(0, 1.1)

# ===== 子图3: Simpson法可视化 (n=8) =====
ax3 = plt.subplot(2, 3, 3)
ax3.plot(x_plot, f(x_plot), 'b-', linewidth=2, alpha=0.5, label='原函数')
for i in range(0, n_demo, 2):
    # 绘制抛物线近似
    x_para = x_demo[i:i+3]
    y_para = y_demo[i:i+3]
    if len(x_para) == 3:
        # 用二次多项式拟合
        coeffs = np.polyfit(x_para, y_para, 2)
        x_fit = np.linspace(x_para[0], x_para[2], 50)
        y_fit = np.polyval(coeffs, x_fit)
        ax3.fill_between(x_fit, y_fit, alpha=0.4, color='green', edgecolor='darkgreen', linewidth=1)
ax3.set_title(f'Simpson法可视化 (n={n_demo})', fontsize=14, fontweight='bold')
ax3.set_xlabel('x', fontsize=12)
ax3.set_ylabel('f(x)', fontsize=12)
ax3.grid(True, alpha=0.3)
ax3.set_xlim(0, np.pi)
ax3.set_ylim(0, 1.1)

# ===== 子图4: 误差分析 =====
ax4 = plt.subplot(2, 3, 4)
ax4.loglog(n_list, trap_err, 'o-', color='orange', linewidth=2, markersize=6, label='梯形法误差')
ax4.loglog(n_list, simp_err, 's-', color='green', linewidth=2, markersize=6, label='Simpson法误差')
ax4.set_title('误差收敛分析', fontsize=14, fontweight='bold')
ax4.set_xlabel('分割数 n', fontsize=12)
ax4.set_ylabel('绝对误差', fontsize=12)
ax4.grid(True, which='both', ls='--', alpha=0.5)
ax4.set_xticks(n_list)
ax4.set_xticklabels([f'{n}' for n in n_list])

# 添加理论斜率线
h_vals = np.array(h_list)
ax4.loglog(n_list, trap_err[0] * (h_vals/h_vals[0])**2, '--', color='orange', alpha=0.7, label=r'$O(h^2)$')
ax4.loglog(n_list, simp_err[0] * (h_vals/h_vals[0])**4, '--', color='green', alpha=0.7, label=r'$O(h^4)$')

# 设置y轴对数刻度标签（必须在所有绘图命令之后）
ax4.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
ax4.set_yticklabels([r'$10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$'], fontsize=12)

ax4.legend()

# ===== 子图5: 收敛阶数 =====
ax5 = plt.subplot(2, 3, 5)
n_orders = n_list[1:]
ax5.plot(n_orders, trap_orders, 'o-', color='orange', linewidth=2, markersize=6, label='梯形法阶数')
ax5.plot(n_orders, simp_orders, 's-', color='green', linewidth=2, markersize=6, label='Simpson法阶数')
ax5.axhline(y=2, color='orange', linestyle='--', alpha=0.7, label='理论阶数 2')
ax5.axhline(y=4, color='green', linestyle='--', alpha=0.7, label='理论阶数 4')
ax5.set_title('收敛阶数验证', fontsize=14, fontweight='bold')
ax5.set_xlabel('分割数 n', fontsize=12)
ax5.set_ylabel('收敛阶数', fontsize=12)
ax5.grid(True, alpha=0.3)
ax5.legend()
ax5.set_xticks(n_orders)
ax5.set_xticklabels([f'{n}' for n in n_orders])

# ===== 子图6: 方法对比 =====
ax6 = plt.subplot(2, 3, 6)
methods = ['梯形法', 'Simpson法']
final_errors = [trap_err[-1], simp_err[-1]]
bars = ax6.bar(methods, final_errors, color=['orange', 'green'], alpha=0.7)
ax6.set_title('最终误差对比 (n=64)', fontsize=14, fontweight='bold')
ax6.set_ylabel('绝对误差', fontsize=12)
ax6.set_yscale('log')
ax6.grid(True, alpha=0.3, axis='y')

# 设置y轴对数刻度标签
yticks = [1e-8, 1e-6, 1e-4, 1e-2]
yticklabels = [r'$10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$']
ax6.set_yticks(yticks)
ax6.set_yticklabels(yticklabels, fontsize=12)

# 添加误差值
for bar, error in zip(bars, final_errors):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height * 1.1,
             f'{error:.2e}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.show()

# ===== 额外分析：Taylor展开误差 =====
print("\n误差分析 (基于Taylor展开):")
print("=" * 50)

# 对于梯形法，误差项为 - (b-a) h^2 / 12 * f''(ξ)
# 对于Simpson法，误差项为 - (b-a) h^4 / 180 * f^{(4)}(ξ)

# 计算二阶导数 f''(x) = -sin(x), 在[0,π]区间最大值为1
# 四阶导数 f^{(4)}(x) = sin(x), 在[0,π]区间最大值为1

max_f2 = 1.0  # |f''(x)|_max
max_f4 = 1.0  # |f^{(4)}(x)|_max

for n in n_list:
    h = np.pi / n
    trap_error_theory = (np.pi) * h**2 / 12 * max_f2
    simp_error_theory = (np.pi) * h**4 / 180 * max_f4
    print(f"n={n:2d}, h={h:.4f}, 梯形法理论误差: {trap_error_theory:.2e}, Simpson法理论误差: {simp_error_theory:.2e}")

print("\n结论:")
print("- 梯形法误差 ∝ h²，与理论一致")
print("- Simpson法误差 ∝ h⁴，收敛更快")
print("- 实验结果验证了理论分析")
