import numpy as np
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 定义方波函数
def square_wave(x):
    """周期为2π的方波，0到π为1，π到2π为-1"""
    x_mod = x % (2 * np.pi)
    return np.where((x_mod >= 0) & (x_mod < np.pi), 1, -1)

# 定义傅里叶级数部分和
def fourier_partial_sum(x, N):
    """方波傅里叶级数的前N项部分和"""
    result = np.zeros_like(x)
    for k in range(1, N + 1):
        n = 2 * k - 1  # 只取奇数项
        result += (4 / (np.pi * n)) * np.sin(n * x)
    return result

# 创建x轴数据
x = np.linspace(-np.pi, 3 * np.pi, 2000)

# 创建图形
fig, ax = plt.subplots(figsize=(14, 8))

# 绘制原始方波
ax.plot(x, square_wave(x), 'k-', linewidth=3, alpha=0.7, label='原始方波')

# 绘制不同N值的傅里叶逼近
N_values = [1, 3, 5, 11, 51]
colors = ['red', 'orange', 'green', 'blue', 'purple']
line_styles = ['-', '--', '-.', ':', '-']

for i, N in enumerate(N_values):
    fourier_approx = fourier_partial_sum(x, N)
    ax.plot(x, fourier_approx, color=colors[i], linewidth=2, 
            linestyle=line_styles[i], label=f'N = {N}')

# 标记吉布斯现象区域
ax.axvline(x=np.pi, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.axvline(x=2*np.pi, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

# 添加吉布斯现象标注
ax.annotate('吉布斯现象: 过冲约8.95%', xy=(np.pi+0.2, 1.1), xytext=(np.pi+1, 1.3),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontsize=11, color='red', bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))

# 设置图形属性
ax.set_title('方波的傅里叶级数逼近与吉布斯现象', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('x', fontsize=12)
ax.set_ylabel('f(x)', fontsize=12)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='upper right', fontsize=11)
ax.set_xlim(-np.pi, 3*np.pi)
ax.set_ylim(-1.8, 1.8)

# 添加x轴刻度标签
xticks = [-np.pi, 0, np.pi, 2*np.pi, 3*np.pi]
xtick_labels = ['-π', '0', 'π', '2π', '3π']
ax.set_xticks(xticks)
ax.set_xticklabels(xtick_labels, fontsize=11)

# 添加水平参考线
ax.axhline(y=1, color='gray', linestyle=':', alpha=0.3, linewidth=1)
ax.axhline(y=-1, color='gray', linestyle=':', alpha=0.3, linewidth=1)
ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3, linewidth=1)

# 添加描述文本
desc_text = (
    '傅里叶级数: $f(x) = \\frac{4}{\\pi} \\sum_{k=1}^{\\infty} \\frac{\\sin((2k-1)x)}{2k-1}$\n'
    '吉布斯现象: 在间断点附近出现约8.95%的过冲，不随项数增加而消失'
)
ax.text(0.02, 0.02, desc_text, transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8),
        verticalalignment='bottom')

plt.tight_layout()
plt.show()

# 创建第二张图：吉布斯现象放大图
fig2, ax2 = plt.subplots(figsize=(12, 6))

# 聚焦在间断点附近
x_detail = np.linspace(np.pi - 1.5, np.pi + 1.5, 1000)

# 绘制方波
ax2.plot(x_detail, square_wave(x_detail), 'k-', linewidth=3, alpha=0.7, label='原始方波')

# 绘制不同N值的逼近
for i, N in enumerate([3, 11, 51]):
    fourier_detail = fourier_partial_sum(x_detail, N)
    ax2.plot(x_detail, fourier_detail, colors[i+1], linewidth=2, 
             label=f'N = {N}')

# 标记间断点和过冲
ax2.axvline(x=np.pi, color='red', linestyle='--', alpha=0.7, linewidth=2, label='间断点 x=π')
ax2.axhline(y=1.08949, color='orange', linestyle=':', linewidth=2, label='理论过冲极限 1.08949')
ax2.axhline(y=1.0, color='green', linestyle=':', linewidth=1.5, label='方波幅值 1.0')

# 设置第二张图属性
ax2.set_title('吉布斯现象放大图（间断点附近）', fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('x', fontsize=12)
ax2.set_ylabel('f(x)', fontsize=12)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.legend(loc='upper right', fontsize=10)
ax2.set_xlim(np.pi - 1.5, np.pi + 1.5)
ax2.set_ylim(0.8, 1.3)

# 添加x轴刻度
xticks_detail = [np.pi - 1, np.pi - 0.5, np.pi, np.pi + 0.5, np.pi + 1]
xtick_labels_detail = ['π-1', 'π-0.5', 'π', 'π+0.5', 'π+1']
ax2.set_xticks(xticks_detail)
ax2.set_xticklabels(xtick_labels_detail, fontsize=11)

# 添加描述
desc_text2 = (
    '过冲幅度不随N增加而消失:\n'
    'N=3: 过冲约1.07\n'
    'N=11: 过冲约1.085\n'
    'N=51: 过冲约1.089\n'
    'N→∞: 过冲约1.08949 (8.95%)'
)
ax2.text(0.02, 0.98, desc_text2, transform=ax2.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.9),
         verticalalignment='top')

plt.tight_layout()
plt.show()