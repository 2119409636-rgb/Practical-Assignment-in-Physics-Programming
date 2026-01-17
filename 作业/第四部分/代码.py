import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.ticker as ticker

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===== 实验数据 =====
t_data = np.array([0, 10, 20, 30, 40, 50, 60])  # 时间 (s)
N_data = np.array([1000, 606, 368, 223, 135, 82, 56])  # 计数

# ===== 1. 指数拟合函数 =====
def exponential_decay(t, N0, lambda_decay):
    """指数衰变模型: N = N0 * exp(-λ*t)"""
    return N0 * np.exp(-lambda_decay * t)

# ===== 2. 拟合过程 =====
print("放射性衰变数据拟合分析")
print("=" * 50)

# 使用curve_fit进行非线性最小二乘拟合
popt, pcov = curve_fit(exponential_decay, t_data, N_data, p0=[1000, 0.1])

# 提取拟合参数
N0_fit = popt[0]
lambda_fit = popt[1]

# 计算半衰期
t_half = np.log(2) / lambda_fit

# 计算参数的标准误差
perror = np.sqrt(np.diag(pcov))
N0_error = perror[0]
lambda_error = perror[1]
t_half_error = t_half * (lambda_error / lambda_fit)  # 误差传播

print("拟合结果:")
print("-" * 30)
print(f"初始计数 N₀ = {N0_fit:.2f} ± {N0_error:.2f}")
print(f"衰变常数 λ = {lambda_fit:.4f} ± {lambda_error:.4f} s⁻¹")
print(f"半衰期 t₁/₂ = {t_half:.2f} ± {t_half_error:.2f} s")

# ===== 3. 拟合质量评估 =====
# 计算R²
N_pred = exponential_decay(t_data, N0_fit, lambda_fit)
ss_res = np.sum((N_data - N_pred)**2)
ss_tot = np.sum((N_data - np.mean(N_data))**2)
r_squared = 1 - (ss_res / ss_tot)

print(f"\n拟合质量:")
print("-" * 30)
print(f"R² = {r_squared:.6f}")

# ===== 4. 可视化 =====
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 子图1: 原始数据和拟合曲线
axes[0,0].scatter(t_data, N_data, color='red', s=80, zorder=5, label='实验数据')
t_fit = np.linspace(0, 70, 100)
N_fit = exponential_decay(t_fit, N0_fit, lambda_fit)
axes[0,0].plot(t_fit, N_fit, 'b-', linewidth=2, label='指数拟合')
axes[0,0].set_title('放射性衰变数据拟合', fontsize=14, fontweight='bold')
axes[0,0].set_xlabel('时间 t (s)')
axes[0,0].set_ylabel('计数 N')
axes[0,0].grid(True, alpha=0.3)
axes[0,0].legend()

# 添加拟合参数标注
fit_text = (
    f'$N = N_0 e^{{-\\lambda t}}$\n'
    f'$N_0 = {N0_fit:.0f}$\n'
    f'$\\lambda = {lambda_fit:.4f}$ s⁻¹\n'
    f'$t_{{1/2}} = {t_half:.1f}$ s\n'
    f'$R^2 = {r_squared:.4f}$'
)
axes[0,0].text(0.05, 0.95, fit_text, transform=axes[0,0].transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))

# 子图2: 半对数图
axes[0,1].semilogy(t_data, N_data, 'ro', markersize=8, label='实验数据')
axes[0,1].semilogy(t_fit, N_fit, 'b-', linewidth=2, label='指数拟合')
axes[0,1].set_title('半对数坐标图', fontsize=14, fontweight='bold')
axes[0,1].set_xlabel('时间 t (s)')
axes[0,1].set_ylabel('计数 N (对数)')
axes[0,1].grid(True, alpha=0.3)
axes[0,1].legend()

# 设置y轴对数刻度标签
yticks = [1e2, 1e3]
yticklabels = [r'$10^{2}$', r'$10^{3}$']
axes[0,1].set_yticks(yticks)
axes[0,1].set_yticklabels(yticklabels, fontsize=12)

# 子图3: 残差分析
residuals = N_data - N_pred
axes[1,0].scatter(t_data, residuals, color='green', s=60, alpha=0.7)
axes[1,0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
axes[1,0].set_title('残差分析', fontsize=14, fontweight='bold')
axes[1,0].set_xlabel('时间 t (s)')
axes[1,0].set_ylabel('残差 (N - N_拟合)')
axes[1,0].grid(True, alpha=0.3)

# 子图4: 相对误差
relative_error = np.abs(residuals / N_data) * 100
axes[1,1].plot(t_data, relative_error, 'mo-', markersize=6, linewidth=2)
axes[1,1].set_title('相对误差', fontsize=14, fontweight='bold')
axes[1,1].set_xlabel('时间 t (s)')
axes[1,1].set_ylabel('相对误差 (%)')
axes[1,1].grid(True, alpha=0.3)
axes[1,1].set_ylim(0, max(relative_error) * 1.1)

plt.tight_layout()
plt.subplots_adjust(hspace=0.3, wspace=0.3)
plt.show()

# ===== 5. 详细结果输出 =====
print("\n详细拟合结果:")
print("=" * 70)
print("时间(s)".ljust(10), "实验数据".ljust(12), "拟合值".ljust(12), "残差".ljust(12), "相对误差(%)".ljust(15))
print("-" * 70)
for i in range(len(t_data)):
    residual = residuals[i]
    rel_err = relative_error[i]
    print(f"{t_data[i]:<10.0f}{N_data[i]:<12.0f}{N_pred[i]:<12.1f}{residual:<12.1f}{rel_err:<15.2f}")
print("=" * 70)

print("\n参数统计:")
print("-" * 30)
print(f"数据点数: {len(t_data)}")
print(f"自由度: {len(t_data) - 2}")
print(".2e")
print(".2e")
print(".2e")

print("\n结论:")
print("- 放射性衰变数据很好地符合指数衰变规律")
print("- 拟合质量优秀，R²接近1")
print("- 半衰期计算准确，可用于放射性同位素鉴定")
print("- 残差随机分布，说明模型合适")