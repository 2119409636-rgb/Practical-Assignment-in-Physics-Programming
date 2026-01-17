import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义三角波函数
def triangle_wave(x):
    """周期为2π的三角波，g(x)=|x|, -π<x<π"""
    # 将x映射到[-π, π)区间
    x_mod = (x + np.pi) % (2 * np.pi) - np.pi
    return np.abs(x_mod)

# 定义三角波的傅里叶级数部分和
def fourier_triangle_partial(x, N):
    """三角波傅里叶级数的前N项部分和"""
    # N表示余弦项的个数 (k=1到N)
    result = np.pi / 2 * np.ones_like(x)
    for k in range(1, N + 1):
        n = 2 * k - 1  # 只取奇数项
        result -= (4 / (np.pi * n**2)) * np.cos(n * x)
    return result

# 创建x轴数据
x = np.linspace(-2*np.pi, 2*np.pi, 1000)

# 创建图形
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# ===== 左图：所有逼近在同一坐标系 =====
ax1.plot(x, triangle_wave(x), 'k-', linewidth=3, alpha=0.7, label='原始三角波')

# 不同N值的逼近
N_values = [1, 3, 5, 10]
colors = ['red', 'orange', 'green', 'blue']
line_styles = ['-', '--', '-.', ':']

for i, N in enumerate(N_values):
    fourier_approx = fourier_triangle_partial(x, N)
    ax1.plot(x, fourier_approx, color=colors[i], linewidth=2, 
             linestyle=line_styles[i], label=f'N = {N}')

# 设置左图属性
ax1.set_title('三角波的傅里叶级数逼近', fontsize=16, fontweight='bold')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('g(x)', fontsize=12)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.legend(loc='upper right', fontsize=11)
ax1.set_xlim(-2*np.pi, 2*np.pi)
ax1.set_ylim(-0.5, np.pi + 0.5)

# 设置x轴刻度
xticks = [-2*np.pi, -np.pi, 0, np.pi, 2*np.pi]
xtick_labels = [r'$-2\pi$', r'$-\pi$', r'$0$', r'$\pi$', r'$2\pi$']
ax1.set_xticks(xticks)
ax1.set_xticklabels(xtick_labels, fontsize=11)

# 添加公式说明
formula_text = r'傅里叶级数: $g(x) = \frac{\pi}{2} - \frac{4}{\pi}\sum_{k=1}^{\infty} \frac{\cos((2k-1)x)}{(2k-1)^2}$'
ax1.text(0.02, 0.98, formula_text, transform=ax1.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8),
         verticalalignment='top')

# ===== 右图：误差分析 =====
# 计算误差
errors = []
x_error = np.linspace(-np.pi, np.pi, 500)
true_value = triangle_wave(x_error)

for N in N_values:
    approx_value = fourier_triangle_partial(x_error, N)
    error = np.mean(np.abs(approx_value - true_value))  # 平均绝对误差
    errors.append(error)

# 绘制误差条形图
bars = ax2.bar(range(len(N_values)), errors, color=colors, alpha=0.7)
ax2.set_title('不同N值的平均绝对误差', fontsize=14, fontweight='bold')
ax2.set_xlabel('项数 N', fontsize=12)
ax2.set_ylabel('平均绝对误差', fontsize=12)
ax2.set_xticks(range(len(N_values)))
ax2.set_xticklabels([f'$N={N}$' for N in N_values])
ax2.grid(True, alpha=0.3, axis='y')

# 在条形上添加误差值
for bar, error in zip(bars, errors):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 0.002,
             f'{error:.4f}', ha='center', va='bottom', fontsize=10)

# 添加收敛速度说明（修正了符号显示）
conv_text = (
    '收敛速度分析:\n'
    '1. 系数衰减: $O(1/n²)$\n'
    '2. 比方波($O(1/n)$)更快\n'
    '3. 三角波无吉布斯现象'
)
ax2.text(0.02, 0.98, conv_text, transform=ax2.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
         verticalalignment='top')

plt.tight_layout()
plt.show()

# ===== 第三张图：系数衰减对比 =====
fig2, ax3 = plt.subplots(figsize=(10, 6))

# 三角波系数衰减 (|a_n| ~ 4/(πn²))
n_values = np.arange(1, 21)
tri_coeffs = 4 / (np.pi * n_values**2)  # 三角波系数幅度
square_coeffs = 4 / (np.pi * n_values)  # 方波系数幅度

ax3.plot(n_values, tri_coeffs, 'bo-', linewidth=2, markersize=6, label=r'$a_n \sim 1/n^2$')
ax3.plot(n_values, square_coeffs, 'ro-', linewidth=2, markersize=6, label=r'$b_n \sim 1/n$')


# 对数坐标显示
ax3.set_yscale('log')
ax3.set_title('傅里叶系数衰减速度对比', fontsize=16, fontweight='bold')
ax3.set_xlabel(r'谐波次数 $n$', fontsize=12)
ax3.set_ylabel(r'系数幅度 (对数坐标)', fontsize=12)
ax3.grid(True, alpha=0.3, which='both')
ax3.legend(fontsize=11)

# 手动设置y轴对数刻度和标签
yticks = [1e-2, 1e-1, 1e0, 1e1]
yticklabels = [r'$10^{-2}$', r'$10^{-1}$', r'$10^{0}$', r'$10^{1}$']
ax3.set_yticks(yticks)
ax3.set_yticklabels(yticklabels, fontsize=12)

# 添加说明（修正了符号显示）
comparison_text = (
    '收敛速度比较:\n'
    r'方波: $b_n \sim 1/n$ (慢收敛)'
    '\n'
    r'三角波: $a_n \sim 1/n^2$ (快收敛)'
    '\n'
    '函数越光滑，衰减越快'
)
ax3.text(0.02, 0.98, comparison_text, transform=ax3.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
         verticalalignment='top')

plt.tight_layout()
plt.show()

# ===== 第四张图：收敛过程动画效果（静态展示） =====
fig3, ax4 = plt.subplots(figsize=(12, 6))

# 绘制原始三角波
ax4.plot(x, triangle_wave(x), 'k-', linewidth=3, alpha=0.3, label='原始三角波')

# 用不同透明度展示逼近过程
alphas = [0.3, 0.5, 0.7, 0.9]
for i, N in enumerate(N_values):
    fourier_approx = fourier_triangle_partial(x, N)
    ax4.plot(x, fourier_approx, color=colors[i], linewidth=2, 
             alpha=alphas[i], label=f'N = {N}')

# 设置图形属性
ax4.set_title('三角波傅里叶逼近收敛过程', fontsize=16, fontweight='bold')
ax4.set_xlabel('x', fontsize=12)
ax4.set_ylabel('g(x)', fontsize=12)
ax4.grid(True, alpha=0.2, linestyle='--')
ax4.legend(loc='upper right', fontsize=11)
ax4.set_xlim(-np.pi, np.pi)
ax4.set_ylim(-0.2, np.pi + 0.2)

# 设置x轴刻度
ax4.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax4.set_xticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'], fontsize=11)

# 添加数学解释
math_explain = (
    '数学解释:\n'
    r'三角波连续 $\sim$ 无吉布斯现象'
    '\n'
    r'导数不连续 $\sim$ 系数衰减为$1/n^2$'
    '\n'
    r'方波($1/n$)收敛更快'
    '\n'
    'N=10已接近完美逼近'
)
ax4.text(0.02, 0.02, math_explain, transform=ax4.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8),
         verticalalignment='bottom')

plt.tight_layout()
plt.show()