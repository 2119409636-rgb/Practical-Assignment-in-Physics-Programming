import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 高斯积分 I = ∫_{-∞}^∞ e^{-x^2} dx = √π
I_exact = np.sqrt(np.pi)

# ===== 1. 区间截断法分析 =====
print("区间截断法分析:")
print("=" * 50)

L_list = np.linspace(1, 5, 9)
I_truncation = []
errors_truncation = []

for L in L_list:
    I_val, _ = quad(lambda x: np.exp(-x**2), -L, L)
    I_truncation.append(I_val)
    error = abs(I_val - I_exact)
    errors_truncation.append(error)
    print(f"L={L:4.1f}, 积分值: {I_val:.10f}, 误差: {error:.2e}")

print("=" * 50)

# ===== 2. 区间变换法 =====
def gaussian_integral_transformation():
    """使用变换 t = x / √(1-x^2) 将无限区间映射到有限区间"""
    def integrand(t):
        # 变换: x = t / √(1-t^2)
        # dx/dt = (1 + t^2) / (1 - t^2)^{3/2}
        x = t / np.sqrt(1 - t**2)
        dx_dt = (1 + t**2) / (1 - t**2)**(3/2)
        return np.exp(-x**2) * dx_dt

    # 积分区间 [-0.99, 0.99] 避免奇异点
    I_trans, _ = quad(integrand, -0.99, 0.99)
    return I_trans

I_transformation = gaussian_integral_transformation()
error_transformation = abs(I_transformation - I_exact)

print(f"\n区间变换法结果: {I_transformation:.10f}")
print(f"精确值: {I_exact:.10f}")
print(f"误差: {error_transformation:.2e}")

# ===== 3. 高斯-埃尔米特求积法 =====
def gauss_hermite_quadrature(n):
    """高斯-埃尔米特求积法，专门用于 ∫_{-∞}^∞ e^{-x^2} f(x) dx"""
    # 高斯-埃尔米特求积点和权重
    # 这里使用预计算的值，对于 n=5
    if n == 5:
        points = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287])
        weights = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324])
    elif n == 3:
        points = np.array([-1.22474487, 0.0, 1.22474487])
        weights = np.array([0.29540897, 1.18163590, 0.29540897])
    else:
        raise ValueError("只实现了n=3和n=5的情况")

    # 对于 f(x) = 1，积分值为权重之和
    I_gh = np.sum(weights)
    return I_gh, points, weights

# ===== 可视化 =====
fig = plt.figure(figsize=(15, 10))

# ===== 子图1: 被积函数在无限区间 =====
ax1 = plt.subplot(2, 3, 1)
x_infinite = np.linspace(-4, 4, 1000)
y_infinite = np.exp(-x_infinite**2)
ax1.plot(x_infinite, y_infinite, 'b-', linewidth=2, label=r'$f(x) = e^{-x^2}$')
ax1.fill_between(x_infinite, y_infinite, alpha=0.3, color='blue', label='积分区域')
ax1.set_title('高斯函数 (无限区间)', fontsize=14, fontweight='bold')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('f(x)', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim(-4, 4)
ax1.set_ylim(0, 1.1)

# 添加积分值标注
ax1.text(0, 0.9, f'精确值: √π ≈ {I_exact:.6f}', fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))

# ===== 子图2: 区间截断误差分析 =====
ax2 = plt.subplot(2, 3, 2)
ax2.semilogy(L_list, errors_truncation, 'o-', color='red', linewidth=2, markersize=6, label='截断误差')
ax2.set_title('区间截断误差分析', fontsize=14, fontweight='bold')
ax2.set_xlabel('截断区间 L', fontsize=12)
ax2.set_ylabel('绝对误差 (对数)', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.legend()

# 设置y轴对数刻度标签
yticks = [1e-12, 1e-9, 1e-6, 1e-3]
yticklabels = [r'$10^{-12}$', r'$10^{-9}$', r'$10^{-6}$', r'$10^{-3}$']
ax2.set_yticks(yticks)
ax2.set_yticklabels(yticklabels, fontsize=12)

# 添加误差值标注
for L, error in zip(L_list, errors_truncation):
    if error > 1e-6:  # 只标注较大的误差
        ax2.annotate('.2e', xy=(L, error), xytext=(L, error*1.5),
                    fontsize=8, ha='center')

# ===== 子图3: 区间变换可视化 =====
ax3 = plt.subplot(2, 3, 3)
t_plot = np.linspace(-0.99, 0.99, 1000)
x_transformed = t_plot / np.sqrt(1 - t_plot**2)
y_transformed = np.exp(-x_transformed**2) * (1 + t_plot**2) / (1 - t_plot**2)**(3/2)

ax3.plot(t_plot, y_transformed, 'g-', linewidth=2, label='变换后被积函数')
ax3.set_title('区间变换法', fontsize=14, fontweight='bold')
ax3.set_xlabel('t (变换变量)', fontsize=12)
ax3.set_ylabel('变换后函数值', fontsize=12)
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.set_xlim(-1, 1)

# 添加变换公式
transform_text = (
    '变换公式:\n'
    r'$x = \frac{t}{\sqrt{1-t^2}}$'
    '\n'
    r'$\int_{-\infty}^{\infty} f(x) dx = \int_{-1}^{1} f(x(t)) \frac{dx}{dt} dt$'
)
ax3.text(0.02, 0.98, transform_text, transform=ax3.transAxes, fontsize=8,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
         verticalalignment='top')

# ===== 子图4: 高斯-埃尔米特求积可视化 =====
ax4 = plt.subplot(2, 3, 4)
I_gh3, points3, weights3 = gauss_hermite_quadrature(3)
I_gh5, points5, weights5 = gauss_hermite_quadrature(5)

# 绘制函数和求积点
ax4.plot(x_infinite, y_infinite, 'b-', linewidth=2, alpha=0.7, label='高斯函数')

# 绘制3点求积
for point, weight in zip(points3, weights3):
    ax4.plot([point, point], [0, np.exp(-point**2)], 'r--', linewidth=2, alpha=0.8)
    ax4.scatter([point], [np.exp(-point**2)], c='red', s=100, alpha=0.8,
               label=f'3点求积 (权重{weight:.3f})' if point == points3[0] else "")

# 绘制5点求积
for point, weight in zip(points5, weights5):
    ax4.plot([point, point], [0, np.exp(-point**2)], 'g--', linewidth=2, alpha=0.8)
    ax4.scatter([point], [np.exp(-point**2)], c='green', s=100, alpha=0.8,
               label=f'5点求积 (权重{weight:.3f})' if point == points5[0] else "")

ax4.set_title('高斯-埃尔米特求积', fontsize=14, fontweight='bold')
ax4.set_xlabel('x', fontsize=12)
ax4.set_ylabel('f(x)', fontsize=12)
ax4.grid(True, alpha=0.3)
ax4.legend()
ax4.set_xlim(-3, 3)
ax4.set_ylim(0, 1.1)

# ===== 子图5: 方法对比 =====
ax5 = plt.subplot(2, 3, 5)
methods = ['截断法\n(L=5)', '变换法', 'GH-3点', 'GH-5点']
errors = [
    errors_truncation[-1],  # L=5的误差
    error_transformation,
    abs(I_gh3 - I_exact),
    abs(I_gh5 - I_exact)
]

bars = ax5.bar(methods, errors, color=['red', 'green', 'orange', 'purple'], alpha=0.7)
ax5.set_title('不同方法误差对比', fontsize=14, fontweight='bold')
ax5.set_ylabel('绝对误差', fontsize=12)
ax5.set_yscale('log')
ax5.grid(True, alpha=0.3, axis='y')

# 设置y轴对数刻度标签
yticks = [1e-6, 1e-4, 1e-2, 1e0]
yticklabels = [r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$', r'$10^{0}$']
ax5.set_yticks(yticks)
ax5.set_yticklabels(yticklabels, fontsize=12)

# 添加误差值
for bar, error in zip(bars, errors):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height * 1.1,
             f'{error:.2e}', ha='center', va='bottom', fontsize=9)

# ===== 子图6: 收敛分析 =====
ax6 = plt.subplot(2, 3, 6)

# 计算不同n的高斯求积误差
n_values = [2, 3, 4, 5, 6]
gh_errors = []
for n in n_values:
    if n == 2:
        # 2点高斯-埃尔米特
        points = np.array([-0.70710678, 0.70710678])
        weights = np.array([0.88622693, 0.88622693])
    elif n == 3:
        points = np.array([-1.22474487, 0.0, 1.22474487])
        weights = np.array([0.29540897, 1.18163590, 0.29540897])
    elif n == 4:
        points = np.array([-1.65068012, -0.52464762, 0.52464762, 1.65068012])
        weights = np.array([0.08131284, 0.80491409, 0.80491409, 0.08131284])
    elif n == 5:
        points = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287])
        weights = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324])
    elif n == 6:
        points = np.array([-2.35060497, -1.33584907, -0.43607741, 0.43607741, 1.33584907, 2.35060497])
        weights = np.array([0.00453001, 0.15706732, 0.72462960, 0.72462960, 0.15706732, 0.00453001])

    I_gh = np.sum(weights)
    gh_errors.append(abs(I_gh - I_exact))

ax6.semilogy(n_values, gh_errors, 'o-', color='purple', linewidth=2, markersize=6, label='高斯-埃尔米特误差')
ax6.set_title('高斯求积收敛', fontsize=14, fontweight='bold')
ax6.set_xlabel('求积点数 n', fontsize=12)
ax6.set_ylabel('绝对误差', fontsize=12)
ax6.grid(True, alpha=0.3)

# 设置y轴对数刻度标签
yticks = [1e-8, 1e-6, 1e-4, 1e-2]
yticklabels = [r'$10^{-8}$', r'$10^{-6}$', r'$10^{-4}$', r'$10^{-2}$']
ax6.set_yticks(yticks)
ax6.set_yticklabels(yticklabels, fontsize=12)
ax6.legend()
ax6.set_xticks(n_values)

plt.tight_layout()
plt.show()

# ===== 详细结果输出 =====
print("\n详细结果对比:")
print("=" * 60)
print("方法名称".ljust(15), "结果".ljust(15), "误差".ljust(15))
print("-" * 60)
print("精确值".ljust(15), f"{I_exact:.10f}".ljust(15), "-".ljust(15))
print("截断法(L=5)".ljust(15), f"{I_truncation[-1]:.10f}".ljust(15), f"{errors_truncation[-1]:.2e}".ljust(15))
print("变换法".ljust(15), f"{I_transformation:.10f}".ljust(15), f"{error_transformation:.2e}".ljust(15))
print("GH-3点".ljust(15), f"{I_gh3:.10f}".ljust(15), f"{abs(I_gh3 - I_exact):.2e}".ljust(15))
print("GH-5点".ljust(15), f"{I_gh5:.10f}".ljust(15), f"{abs(I_gh5 - I_exact):.2e}".ljust(15))
print("=" * 60)

print("\n结论:")
print("- 区间截断法误差随L增加指数衰减")
print("- 区间变换法将无限区间映射到有限区间")
print("- 高斯-埃尔米特求积对高斯型积分最精确")
print("- 不同方法各有优势，适用于不同场景")
