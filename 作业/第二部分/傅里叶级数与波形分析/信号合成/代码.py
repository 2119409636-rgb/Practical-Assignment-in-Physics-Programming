import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===== 1. 生成复合信号 =====
def generate_signal(t):
    """生成复合信号 s(t) = sin(2π·3t) + 0.5sin(2π·7t) + 0.3sin(2π·11t)"""
    return (np.sin(2 * np.pi * 3 * t) + 
            0.5 * np.sin(2 * np.pi * 7 * t) + 
            0.3 * np.sin(2 * np.pi * 11 * t))

# 时间参数
t_start = 0
t_end = 2
fs = 1000  # 采样频率 1000 Hz
N = int((t_end - t_start) * fs)  # 采样点数

# 时间序列
t = np.linspace(t_start, t_end, N, endpoint=False)
signal = generate_signal(t)

# ===== 2. 创建图形 =====
fig = plt.figure(figsize=(15, 10))

# ===== 子图1: 完整信号波形 =====
ax1 = plt.subplot(3, 1, 1)
ax1.plot(t, signal, 'b-', linewidth=1.5, alpha=0.8)
ax1.set_title('复合信号波形: s(t) = sin(2π·3t) + 0.5sin(2π·7t) + 0.3sin(2π·11t)', 
              fontsize=14, fontweight='bold')
ax1.set_xlabel('时间 t (秒)', fontsize=12)
ax1.set_ylabel('幅值', fontsize=12)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlim(t_start, t_end)
ax1.set_ylim(-2, 2)

# 添加信号分量说明
components_text = (
    '信号分量:\n'
    '- 3 Hz: 幅值 1.0\n'
    '- 7 Hz: 幅值 0.5\n'
    '- 11 Hz: 幅值 0.3'
)
ax1.text(0.98, 0.98, components_text, transform=ax1.transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8),
         verticalalignment='top', horizontalalignment='right')

# ===== 子图2: 信号局部放大 (观察混合效果) =====
ax2 = plt.subplot(3, 1, 2)

# 放大到 t ∈ [0, 0.5] 秒
t_zoom = t[t <= 0.5]
signal_zoom = signal[:len(t_zoom)]
ax2.plot(t_zoom, signal_zoom, 'g-', linewidth=2, alpha=0.8)
ax2.set_title('信号局部放大 (t ∈ [0, 0.5] 秒)', fontsize=14, fontweight='bold')
ax2.set_xlabel('时间 t (秒)', fontsize=12)
ax2.set_ylabel('幅值', fontsize=12)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_xlim(0, 0.5)

# 用不同颜色显示各分量
freqs = [3, 7, 11]
amplitudes = [1.0, 0.5, 0.3]
colors = ['red', 'orange', 'purple']
for i, (freq, amp, color) in enumerate(zip(freqs, amplitudes, colors)):
    component = amp * np.sin(2 * np.pi * freq * t_zoom)
    ax2.plot(t_zoom, component, color=color, linewidth=1, alpha=0.4, 
             label=f'{freq} Hz (A={amp})')
ax2.legend(loc='upper right', fontsize=9)

# ===== 子图3: FFT频谱分析 =====
ax3 = plt.subplot(3, 1, 3)

# 计算FFT
yf = fft(signal)
xf = fftfreq(N, 1/fs)[:N//2]  # 正频率部分

# 计算幅度谱
magnitude = 2.0/N * np.abs(yf[:N//2])

# 绘制频谱
ax3.stem(xf, magnitude, linefmt='b-', markerfmt='bo', basefmt='r-')
ax3.set_title('信号频谱分析 (FFT)', fontsize=14, fontweight='bold')
ax3.set_xlabel('频率 (Hz)', fontsize=12)
ax3.set_ylabel('幅值', fontsize=12)
ax3.grid(True, alpha=0.3, linestyle='--')
ax3.set_xlim(0, 15)

# 标记三个频率成分
target_freqs = [3, 7, 11]
for freq in target_freqs:
    # 找到最接近的频率索引
    idx = np.argmin(np.abs(xf - freq))
    ax3.annotate(f'{freq} Hz\nA={magnitude[idx]:.2f}', 
                xy=(xf[idx], magnitude[idx]), 
                xytext=(xf[idx], magnitude[idx] + 0.05),
                arrowprops=dict(arrowstyle='->', color='red', lw=1),
                ha='center', fontsize=10, color='red')

# 添加FFT参数说明
fft_info = (
    f'FFT参数:\n'
    f'采样频率: {fs} Hz\n'
    f'采样点数: {N}\n'
    f'频率分辨率: {fs/N:.3f} Hz\n'
    f'最大频率: {fs/2} Hz'
)
ax3.text(0.98, 0.98, fft_info, transform=ax3.transAxes, fontsize=9,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
         verticalalignment='top', horizontalalignment='right')

plt.tight_layout()
plt.show()

# ===== 额外图: 频域和时域的详细分析 =====
fig2, axes = plt.subplots(2, 2, figsize=(14, 10))

# 左上: 信号分量分解
ax4 = axes[0, 0]
for i, (freq, amp, color) in enumerate(zip(freqs, amplitudes, colors)):
    component = amp * np.sin(2 * np.pi * freq * t_zoom)
    ax4.plot(t_zoom, component, color=color, linewidth=2, alpha=0.8, 
             label=f'{freq} Hz (A={amp})')
ax4.set_title('信号分量分解', fontsize=13, fontweight='bold')
ax4.set_xlabel('时间 t (秒)', fontsize=11)
ax4.set_ylabel('幅值', fontsize=11)
ax4.grid(True, alpha=0.3)
ax4.legend(loc='upper right')
ax4.set_xlim(0, 0.5)
ax4.set_ylim(-1.2, 1.2)

# 右上: 合成信号与各分量对比
ax5 = axes[0, 1]
ax5.plot(t_zoom, signal_zoom, 'k-', linewidth=3, alpha=0.7, label='合成信号')
for i, (freq, amp, color) in enumerate(zip(freqs, amplitudes, colors)):
    component = amp * np.sin(2 * np.pi * freq * t_zoom)
    ax5.plot(t_zoom, component, color=color, linewidth=1, alpha=0.4, 
             linestyle='--')
ax5.set_title('合成信号与各分量对比', fontsize=13, fontweight='bold')
ax5.set_xlabel('时间 t (秒)', fontsize=11)
ax5.set_ylabel('幅值', fontsize=11)
ax5.grid(True, alpha=0.3)
ax5.legend(loc='upper right')
ax5.set_xlim(0, 0.5)

# 左下: 频谱柱状图
ax6 = axes[1, 0]
# 只显示目标频率附近的频谱
mask = (xf >= 0) & (xf <= 15)
ax6.bar(xf[mask], magnitude[mask], width=0.1, color='steelblue', alpha=0.7)
ax6.set_title('频谱柱状图 (0-15 Hz)', fontsize=13, fontweight='bold')
ax6.set_xlabel('频率 (Hz)', fontsize=11)
ax6.set_ylabel('幅值', fontsize=11)
ax6.grid(True, alpha=0.3, axis='y')
# 标记三个主要频率
for freq in target_freqs:
    idx = np.argmin(np.abs(xf[mask] - freq))
    ax6.annotate(f'{freq} Hz', xy=(xf[mask][idx], magnitude[mask][idx]), 
                xytext=(xf[mask][idx], magnitude[mask][idx] + 0.05),
                ha='center', fontsize=9, color='red')

# 右下: 频谱对数坐标
ax7 = axes[1, 1]
ax7.stem(xf, magnitude, linefmt='b-', markerfmt='bo', basefmt='r-')
ax7.set_yscale('log')
ax7.set_title('频谱图 (对数坐标)', fontsize=13, fontweight='bold')
ax7.set_xlabel('频率 (Hz)', fontsize=11)
ax7.set_ylabel('幅值 (对数)', fontsize=11)
ax7.grid(True, alpha=0.3, which='both')
ax7.set_xlim(0, 50)
ax7.set_ylim(1e-4, 2)

# 标记三个主要频率（对数坐标）
for freq in target_freqs:
    idx = np.argmin(np.abs(xf - freq))
    ax7.annotate(f'{freq} Hz', xy=(xf[idx], magnitude[idx]), 
                xytext=(xf[idx], magnitude[idx] * 2),
                arrowprops=dict(arrowstyle='->', color='red', lw=1),
                ha='center', fontsize=9, color='red')

plt.tight_layout()
plt.show()

# ===== 打印验证结果 =====
print("=" * 60)
print("频谱分析结果验证:")
print("=" * 60)

# 找到频谱中的峰值
peak_indices = []
for freq in target_freqs:
    # 在目标频率附近寻找峰值
    search_range = 0.5  # 搜索范围 ±0.5 Hz
    mask = (xf >= freq - search_range) & (xf <= freq + search_range)
    if np.any(mask):
        local_max_idx = np.argmax(magnitude[mask])
        global_idx = np.where(mask)[0][local_max_idx]
        peak_indices.append(global_idx)
        
        print(f"目标频率 {freq} Hz:")
        print(f"  检测频率: {xf[global_idx]:.3f} Hz")
        print(f"  幅值: {magnitude[global_idx]:.4f}")
        print(f"  理论幅值: {amplitudes[target_freqs.index(freq)]:.1f}")
        print(f"  误差: {abs(magnitude[global_idx] - amplitudes[target_freqs.index(freq)]):.4f}")
        print("-" * 40)

# 检查是否有其他显著峰值
threshold = 0.05  # 幅值阈值
significant_peaks = np.where(magnitude > threshold)[0]
other_peaks = []
for idx in significant_peaks:
    freq = xf[idx]
    # 检查是否不是目标频率
    is_target = any(abs(freq - target_freq) < 0.1 for target_freq in target_freqs)
    if not is_target and freq > 0.1:  # 排除直流和接近直流的成分
        other_peaks.append((freq, magnitude[idx]))

if other_peaks:
    print("\n其他显著频率成分:")
    for freq, amp in other_peaks[:5]:  # 只显示前5个
        print(f"  频率: {freq:.3f} Hz, 幅值: {amp:.4f}")
else:
    print("\n无其他显著频率成分")
print("=" * 60)