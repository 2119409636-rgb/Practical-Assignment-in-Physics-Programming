import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib.animation as animation
from matplotlib.patches import Circle
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===== 物理参数 =====
g = 9.8  # 重力加速度 (m/s²)
v0 = 20.0  # 初速度 (m/s)
m = 1.0  # 质量 (kg)

# ===== 1. 无空气阻力的抛体运动 =====
def projectile_motion_no_drag(theta_deg):
    """无阻力抛体运动解析解"""
    theta = np.radians(theta_deg)
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)

    # 飞行时间
    t_flight = 2 * vy0 / g

    # 时间数组
    t = np.linspace(0, t_flight, 1000)

    # 位置方程
    x = vx0 * t
    y = vy0 * t - 0.5 * g * t**2

    # 只返回y >= 0的部分
    valid_idx = y >= 0
    return t[valid_idx], x[valid_idx], y[valid_idx]

# ===== 2. 考虑空气阻力的抛体运动 =====
def projectile_motion_with_drag(theta_deg, b_over_m, t_max=10.0, dt=0.01):
    """有阻力抛体运动数值解"""
    theta = np.radians(theta_deg)

    def equations(t, state):
        x, y, vx, vy = state
        v = np.sqrt(vx**2 + vy**2)
        ax = -b_over_m * vx
        ay = -g - b_over_m * vy
        return [vx, vy, ax, ay]

    # 初条件
    x0 = 0
    y0 = 0
    vx0 = v0 * np.cos(theta)
    vy0 = v0 * np.sin(theta)

    # 求解
    t_eval = np.arange(0, t_max, dt)
    sol = solve_ivp(equations, [0, t_max], [x0, y0, vx0, vy0],
                   t_eval=t_eval, method='RK45', rtol=1e-8)

    # 只返回y >= 0的部分
    valid_idx = sol.y[1] >= 0
    return sol.t[valid_idx], sol.y[0][valid_idx], sol.y[1][valid_idx]

# ===== 3. 能量计算 =====
def calculate_energy_no_drag(t, x, y, theta_deg):
    """无阻力情况下计算机械能"""
    theta = np.radians(theta_deg)
    vx = v0 * np.cos(theta)
    vy = v0 * np.sin(theta) - g * t
    v = np.sqrt(vx**2 + vy**2)
    kinetic = 0.5 * m * v**2
    potential = m * g * y
    total = kinetic + potential
    return kinetic, potential, total

def calculate_energy_with_drag(t, x, y, b_over_m, theta_deg):
    """有阻力情况下计算能量"""
    theta = np.radians(theta_deg)

    # 数值计算速度（近似）
    vx = np.zeros_like(t)
    vy = np.zeros_like(t)
    vx[0] = v0 * np.cos(theta)
    vy[0] = v0 * np.sin(theta)

    for i in range(1, len(t)):
        dt = t[i] - t[i-1]
        ax = -b_over_m * vx[i-1]
        ay = -g - b_over_m * vy[i-1]
        vx[i] = vx[i-1] + ax * dt
        vy[i] = vy[i-1] + ay * dt

    v = np.sqrt(vx**2 + vy**2)
    kinetic = 0.5 * m * v**2
    potential = m * g * y
    total = kinetic + potential
    return kinetic, potential, total

# ===== 4. 实时动画制作 =====
def create_realtime_animation(theta_deg=45, b_over_m=0.1, save_file=None):
    """创建流畅的实时抛体运动动画"""
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.3)

    # 主轨迹图 - 占据上方2/3
    ax1 = fig.add_subplot(gs[0:2, 0:2])
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 15)
    ax1.set_xlabel('水平距离 x (m)', fontsize=12)
    ax1.set_ylabel('垂直高度 y (m)', fontsize=12)
    ax1.set_title(f'实时抛体运动动画 (θ=45°, b/m={b_over_m:.1f})' if b_over_m > 0 else '实时抛体运动动画 (θ=45°)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 能量图
    ax2 = fig.add_subplot(gs[2, 0])
    ax2.set_xlim(0, 5)
    ax2.set_ylim(0, 220)
    ax2.set_xlabel('时间 t (s)', fontsize=10)
    ax2.set_ylabel('能量 (J)', fontsize=10)
    ax2.set_title('能量变化', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # 速度图
    ax3 = fig.add_subplot(gs[2, 1])
    ax3.set_xlim(0, 5)
    ax3.set_ylim(0, 25)
    ax3.set_xlabel('时间 t (s)', fontsize=10)
    ax3.set_ylabel('速度 (m/s)', fontsize=10)
    ax3.set_title('速度变化', fontsize=12)
    ax3.grid(True, alpha=0.3)

    # 控制面板
    ax4 = fig.add_subplot(gs[0:2, 2])
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    ax4.set_title('控制面板', fontsize=12, fontweight='bold')

    # 获取轨迹数据 - 使用更密的点以获得更平滑的动画
    dt_fine = 0.02  # 更小的时间步长
    if b_over_m == 0:
        t, x, y = projectile_motion_no_drag(theta_deg)
        # 插值到更密的网格
        t_fine = np.arange(0, t[-1], dt_fine)
        x_fine = np.interp(t_fine, t, x)
        y_fine = np.interp(t_fine, t, y)
        t, x, y = t_fine, x_fine, y_fine
        kin, pot, total = calculate_energy_no_drag(t, x, y, theta_deg)
    else:
        t, x, y = projectile_motion_with_drag(theta_deg, b_over_m, t_max=100.0, dt=dt_fine)
        kin, pot, total = calculate_energy_with_drag(t, x, y, b_over_m, theta_deg)

    # 计算速度
    vx = np.zeros_like(t)
    vy = np.zeros_like(t)
    v_total = np.zeros_like(t)

    if b_over_m == 0:
        theta = np.radians(theta_deg)
        vx = v0 * np.cos(theta) * np.ones_like(t)
        vy = v0 * np.sin(theta) - g * t
    else:
        vx[0] = v0 * np.cos(np.radians(theta_deg))
        vy[0] = v0 * np.sin(np.radians(theta_deg))
        for i in range(1, len(t)):
            dt = t[i] - t[i-1]
            ax = -b_over_m * vx[i-1]
            ay = -g - b_over_m * vy[i-1]
            vx[i] = vx[i-1] + ax * dt
            vy[i] = vy[i-1] + ay * dt

    v_total = np.sqrt(vx**2 + vy**2)

    # 轨迹线 - 使用更粗的线条
    line_traj, = ax1.plot([], [], 'b-', linewidth=3, alpha=0.7, label='运动轨迹')
    line_full_traj, = ax1.plot([], [], 'r--', linewidth=1, alpha=0.5, label='完整轨迹')

    # 小球 - 更大的尺寸
    ball = Circle((0, 0), 0.5, color='red', zorder=10, alpha=0.9)
    ax1.add_patch(ball)

    # 发射点标记
    ax1.scatter([0], [0], color='green', s=100, marker='^', zorder=5, label='发射点')

    # 能量线
    line_kin, = ax2.plot([], [], 'r-', linewidth=2, label='动能')
    line_pot, = ax2.plot([], [], 'b-', linewidth=2, label='势能')
    line_total, = ax2.plot([], [], 'k-', linewidth=2, label='总能量')

    # 速度线
    line_vx, = ax3.plot([], [], 'g-', linewidth=2, label='水平速度')
    line_vy, = ax3.plot([], [], 'm-', linewidth=2, label='垂直速度')
    line_vtotal, = ax3.plot([], [], 'k-', linewidth=2, label='总速度')

    # 物理量显示
    physics_text = ax1.text(0.02, 0.85, '', transform=ax1.transAxes,
                           fontsize=12, verticalalignment='top',
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))

    # 控制面板 - 添加滑动条控制
    # 动画速度滑动条
    ax_speed = fig.add_axes([0.75, 0.75, 0.15, 0.03])  # [left, bottom, width, height]
    slider_speed = Slider(ax_speed, '速度', 0.1, 5.0, valinit=1.0)
    slider_speed.label.set_fontsize(10)

    # 角度滑动条
    ax_angle = fig.add_axes([0.75, 0.65, 0.15, 0.03])
    slider_angle = Slider(ax_angle, '角度', 10, 80, valinit=45)
    slider_angle.label.set_fontsize(10)

    # 阻力系数滑动条
    ax_drag = fig.add_axes([0.75, 0.55, 0.15, 0.03])
    slider_drag = Slider(ax_drag, '阻力', 0.0, 1.0, valinit=b_over_m)
    slider_drag.label.set_fontsize(10)

    # 状态显示文本
    status_text = ax4.text(0.1, 0.3, '状态: 播放中',
                          fontsize=10, verticalalignment='top',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightcyan", alpha=0.8))

    # 参数显示
    param_text = ax4.text(0.1, 0.1, f'阻力系数: {b_over_m:.1f}\n发射角度: 45°\n初速度: 20 m/s' if b_over_m > 0 else '阻力系数: 0.0\n发射角度: 45°\n初速度: 20 m/s',
                         fontsize=9, verticalalignment='top',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))

    ax1.legend(loc='upper right')
    ax2.legend(fontsize=8)
    ax3.legend(fontsize=8)

    # 动画状态
    anim_running = True
    progress = 0.0
    anim_speed = 1.0
    landed_counter = 0

    def init():
        line_traj.set_data([], [])
        line_full_traj.set_data([], [])
        ball.center = (0, 0)
        line_kin.set_data([], [])
        line_pot.set_data([], [])
        line_total.set_data([], [])
        line_vx.set_data([], [])
        line_vy.set_data([], [])
        line_vtotal.set_data([], [])
        physics_text.set_text('')
        return (line_traj, line_full_traj, ball, line_kin, line_pot, line_total,
                line_vx, line_vy, line_vtotal, physics_text)

    def animate(frame):
        nonlocal progress, landed_counter
        if not anim_running:
            return (line_traj, line_full_traj, ball, line_kin, line_pot, line_total,
                    line_vx, line_vy, line_vtotal, physics_text)

        # 根据动画速度调整进度
        progress += anim_speed
        if progress >= len(t) - 1:
            if landed_counter < 10:  # 落地后停顿10帧再循环
                landed_counter += 1
                progress = len(t) - 1
            else:
                landed_counter = 0
                progress = 0
        n = min(int(progress) + 1, len(t))
        # 安全检查，确保不超过数组长度
        n = min(n, len(v_total), len(kin), len(pot), len(total), len(vx), len(vy))
        current_t = t[:n]
        current_x = x[:n]
        current_y = y[:n]

        # 更新轨迹 - 添加渐变效果
        line_traj.set_data(current_x, current_y)
        line_full_traj.set_data(x, y)

        # 更新小球位置
        if n > 0:
            ball.center = (current_x[-1], current_y[-1])

        # 更新能量
        line_kin.set_data(current_t, kin[:n])
        line_pot.set_data(current_t, pot[:n])
        line_total.set_data(current_t, total[:n])

        # 更新速度
        line_vx.set_data(current_t, vx[:n])
        line_vy.set_data(current_t, vy[:n])
        line_vtotal.set_data(current_t, v_total[:n])

        # 更新时间和物理量显示
        if n > 0:
            current_vx = vx[n-1]
            current_vy = vy[n-1]
            current_v = v_total[n-1]
            current_ke = kin[n-1]
            current_pe = pot[n-1]
            current_te = total[n-1]

            physics_text.set_text(f'动能: {current_ke:.1f} J\n势能: {current_pe:.1f} J\n总能: {current_te:.1f} J')

        return (line_traj, line_full_traj, ball, line_kin, line_pot, line_total,
                line_vx, line_vy, line_vtotal, physics_text)

    def on_key_press(event):
        nonlocal anim_running, progress
        if event.key == ' ':  # 空格键暂停/播放
            anim_running = not anim_running
            if anim_running:
                status_text.set_text(f'状态: 播放中 (速度: {slider_speed.val:.1f}x)')
            else:
                status_text.set_text('状态: 已暂停')
        elif event.key == 'r':  # R键重置
            anim_running = False
            progress = 0.0
            landed_counter = 0
            init()
            anim_running = True
            status_text.set_text(f'状态: 已重置 (速度: {slider_speed.val:.1f}x)')
        elif event.key == 'q':  # Q键退出
            plt.close(fig)

    # 滑动条回调函数
    def update_speed(val):
        nonlocal anim_speed
        anim_speed = val
        status_text.set_text(f'状态: 播放中 (速度: {val:.1f}x)')

    def update_angle(val):
        nonlocal theta_deg, progress, t, x, y, vx, vy, kin, pot, total
        theta_deg = val
        # 重新计算轨迹
        if slider_drag.val > 0:
            t, x, y = projectile_motion_with_drag(theta_deg, slider_drag.val, t_max=100.0, dt=dt_fine)
            kin, pot, total = calculate_energy_with_drag(t, x, y, slider_drag.val, theta_deg)
            # 重新计算速度
            vx = np.zeros_like(t)
            vy = np.zeros_like(t)
            vx[0] = v0 * np.cos(np.radians(theta_deg))
            vy[0] = v0 * np.sin(np.radians(theta_deg))
            for i in range(1, len(t)):
                dt = t[i] - t[i-1]
                ax = -slider_drag.val * vx[i-1]
                ay = -g - slider_drag.val * vy[i-1]
                vx[i] = vx[i-1] + ax * dt
                vy[i] = vy[i-1] + ay * dt
        else:
            raw_t, raw_x, raw_y = projectile_motion_no_drag(theta_deg)
            # 插值到更密的网格，与初始保持一致
            t_fine_arr = np.arange(0, raw_t[-1], dt_fine)
            x_fine = np.interp(t_fine_arr, raw_t, raw_x)
            y_fine = np.interp(t_fine_arr, raw_t, raw_y)
            t, x, y = t_fine_arr, x_fine, y_fine
            kin, pot, total = calculate_energy_no_drag(t, x, y, theta_deg)
            # 计算速度
            theta = np.radians(theta_deg)
            vx = v0 * np.cos(theta) * np.ones_like(t)
            vy = v0 * np.sin(theta) - g * t
        # 更新参数显示
        param_text.set_text(f'阻力系数: {slider_drag.val:.1f}\n发射角度: {val:.0f}°\n初速度: 20 m/s' if slider_drag.val > 0 else f'阻力系数: 0.0\n发射角度: {val:.0f}°\n初速度: 20 m/s')
        # 重置动画到开始
        progress = 0.0
        landed_counter = 0
        init()

    def update_drag(val):
        nonlocal b_over_m, progress, t, x, y, vx, vy, kin, pot, total
        b_over_m = val
        # 重新计算轨迹
        if b_over_m > 0:
            t, x, y = projectile_motion_with_drag(theta_deg, b_over_m, t_max=100.0, dt=dt_fine)
            kin, pot, total = calculate_energy_with_drag(t, x, y, b_over_m, theta_deg)
            # 重新计算速度
            vx = np.zeros_like(t)
            vy = np.zeros_like(t)
            vx[0] = v0 * np.cos(np.radians(theta_deg))
            vy[0] = v0 * np.sin(np.radians(theta_deg))
            for i in range(1, len(t)):
                dt = t[i] - t[i-1]
                ax = -b_over_m * vx[i-1]
                ay = -g - b_over_m * vy[i-1]
                vx[i] = vx[i-1] + ax * dt
                vy[i] = vy[i-1] + ay * dt
        else:
            raw_t, raw_x, raw_y = projectile_motion_no_drag(theta_deg)
            # 插值到更密的网格，与初始保持一致
            t_fine_arr = np.arange(0, raw_t[-1], dt_fine)
            x_fine = np.interp(t_fine_arr, raw_t, raw_x)
            y_fine = np.interp(t_fine_arr, raw_t, raw_y)
            t, x, y = t_fine_arr, x_fine, y_fine
            kin, pot, total = calculate_energy_no_drag(t, x, y, theta_deg)
            # 计算速度
            theta = np.radians(theta_deg)
            vx = v0 * np.cos(theta) * np.ones_like(t)
            vy = v0 * np.sin(theta) - g * t
        # 更新参数显示
        param_text.set_text(f'阻力系数: {val:.1f}\n发射角度: {slider_angle.val:.0f}°\n初速度: 20 m/s' if val > 0 else f'阻力系数: 0.0\n发射角度: {slider_angle.val:.0f}°\n初速度: 20 m/s')
        # 重置动画到开始
        progress = 0.0
        landed_counter = 0
        init()

    # 连接滑动条事件
    slider_speed.on_changed(update_speed)
    slider_angle.on_changed(update_angle)
    slider_drag.on_changed(update_drag)

    # 创建更流畅的动画 - 使用更大的frames范围以支持循环播放
    frames = 10000  # 大数字以支持长时间播放
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                 frames=frames, interval=25, blit=True, repeat=True)

    # plt.tight_layout()  # gridspec布局不兼容tight_layout，使用gridspec的hspace/wspace参数控制间距

    if save_file:
        try:
            anim.save(save_file, writer='pillow', fps=30, dpi=100)
            print(f"动画已保存到: {save_file}")
        except Exception as e:
            print(f"保存动画失败: {e}")

    print("实时动画控制说明:")
    print("- 空格键: 暂停/播放动画")
    print("- R键: 重置动画到开始")
    print("- Q键: 退出动画")
    print("- 鼠标可以与图表交互")

    plt.show()
    return anim

# ===== 主程序 =====
if __name__ == "__main__":
    print("抛体运动完整模拟")
    print("=" * 50)

    # 1. 无阻力情况 - 不同角度
    angles = [15, 30, 45, 60, 75]
    trajectories = []

    print("\n1. 无阻力抛体运动:")
    print("-" * 30)

    max_ranges = []
    for theta in angles:
        t, x, y = projectile_motion_no_drag(theta)
        trajectories.append((t, x, y, theta))
        max_range = x[-1]
        max_ranges.append(max_range)
        print(f"角度 {theta}°: 射程 = {max_range:.1f}m")

    # 验证45度射程最大
    max_range_idx = np.argmax(max_ranges)
    print(f"最大射程角度: {angles[max_range_idx]}° (射程 = {max_ranges[max_range_idx]:.1f}m)")

    # 2. 有阻力情况
    print("\n2. 考虑空气阻力:")
    print("-" * 30)

    b_over_m_values = [0, 0.1, 0.3, 0.5]
    drag_trajectories = []

    for b_m in b_over_m_values:
        t, x, y = projectile_motion_with_drag(45, b_m)
        drag_trajectories.append((t, x, y, b_m))
        max_range = x[-1] if len(x) > 0 else 0
        print(f"阻力系数 b/m = {b_m}: 射程 = {max_range:.3f}m")

    # ===== 绘图 =====
    fig = plt.figure(figsize=(16, 12))

    # 子图1: 无阻力不同角度轨迹
    ax1 = plt.subplot(2, 3, 1)
    colors = ['red', 'orange', 'green', 'blue', 'purple']
    for i, (t, x, y, theta) in enumerate(trajectories):
        ax1.plot(x, y, '-', color=colors[i], linewidth=2,
                label=f'{theta:.0f}°')
        # 标记着陆点
        ax1.scatter([x[-1]], [0], color=colors[i], s=50, zorder=5)

    ax1.set_title('无阻力抛体运动轨迹', fontsize=14, fontweight='bold')
    ax1.set_xlabel('水平距离 x (m)', fontsize=12)
    ax1.set_ylabel('垂直高度 y (m)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, max(max_ranges) * 1.1)
    ax1.set_ylim(0, 25)

    # 子图2: 有阻力轨迹比较
    ax2 = plt.subplot(2, 3, 2)
    drag_colors = ['black', 'red', 'orange', 'green']
    for i, (t, x, y, b_m) in enumerate(drag_trajectories):
        ax2.plot(x, y, '-', color=drag_colors[i], linewidth=2,
                label=f'b/m={b_m:.1f}' if b_m > 0 else '无阻力')
        if len(x) > 0:
            ax2.scatter([x[-1]], [0], color=drag_colors[i], s=50, zorder=5)

    ax2.set_title('有阻力抛体运动轨迹 (θ=45°)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('水平距离 x (m)', fontsize=12)
    ax2.set_ylabel('垂直高度 y (m)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(0, 45)
    ax2.set_ylim(0, 15)

    # 子图3: 射程 vs 角度
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(angles, max_ranges, 'o-', color='blue', linewidth=2, markersize=8)
    ax3.scatter([45], [max_ranges[2]], color='red', s=100, zorder=5,
               label='最大射程 (45°)')
    ax3.set_title('射程 vs 发射角度', fontsize=14, fontweight='bold')
    ax3.set_xlabel('发射角度 θ (°)', fontsize=12)
    ax3.set_ylabel('最大射程 R (m)', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # 子图4: 无阻力能量守恒
    ax4 = plt.subplot(2, 3, 4)
    t_45, x_45, y_45 = trajectories[2][0], trajectories[2][1], trajectories[2][2]  # 45度
    kin, pot, total = calculate_energy_no_drag(t_45, x_45, y_45, 45)

    ax4.plot(t_45, kin, 'r-', linewidth=2, label='动能')
    ax4.plot(t_45, pot, 'b-', linewidth=2, label='势能')
    ax4.plot(t_45, total, 'k--', linewidth=2, label='总机械能')
    ax4.set_title('无阻力能量守恒 (θ=45°)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('时间 t (s)', fontsize=12)
    ax4.set_ylabel('能量 (J)', fontsize=12)
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    # 子图5: 有阻力能量变化
    ax5 = plt.subplot(2, 3, 5)
    for i, (t, x, y, b_m) in enumerate(drag_trajectories[1:]):  # 跳过无阻力
        if len(t) > 0:
            kin, pot, total = calculate_energy_with_drag(t, x, y, b_m, 45)
            ax5.plot(t, total, '-', linewidth=2,
                    label=f'b/m={b_m:.1f}', color=drag_colors[i+1])

    ax5.set_title('有阻力能量变化 (θ=45°)', fontsize=14, fontweight='bold')
    ax5.set_xlabel('时间 t (s)', fontsize=12)
    ax5.set_ylabel('总机械能 (J)', fontsize=12)
    ax5.grid(True, alpha=0.3)
    ax5.legend()

    # 子图6: 最佳角度分析
    ax6 = plt.subplot(2, 3, 6)
    angles_fine = np.linspace(10, 80, 71)  # 更密的的角度
    ranges_no_drag = []
    ranges_with_drag = []

    for theta in angles_fine:
        # 无阻力
        _, x_nd, _ = projectile_motion_no_drag(theta)
        ranges_no_drag.append(x_nd[-1] if len(x_nd) > 0 else 0)

        # 有阻力 (b/m=0.3)
        _, x_wd, _ = projectile_motion_with_drag(theta, 0.3)
        ranges_with_drag.append(x_wd[-1] if len(x_wd) > 0 else 0)

    ax6.plot(angles_fine, ranges_no_drag, 'b-', linewidth=2, label='无阻力')
    ax6.plot(angles_fine, ranges_with_drag, 'r-', linewidth=2, label='有阻力 (b/m=0.3)')

    # 标记最大值
    max_idx_nd = np.argmax(ranges_no_drag)
    max_idx_wd = np.argmax(ranges_with_drag)
    ax6.scatter([angles_fine[max_idx_nd]], [ranges_no_drag[max_idx_nd]],
               color='blue', s=100, zorder=5, label=f'{angles_fine[max_idx_nd]:.0f}°')
    ax6.scatter([angles_fine[max_idx_wd]], [ranges_with_drag[max_idx_wd]],
               color='red', s=100, zorder=5, label=f'{angles_fine[max_idx_wd]:.0f}°')

    ax6.set_title('最佳发射角度分析', fontsize=14, fontweight='bold')
    ax6.set_xlabel('发射角度 θ (°)', fontsize=12)
    ax6.set_ylabel('最大射程 R (m)', fontsize=12)
    ax6.grid(True, alpha=0.3)
    ax6.legend()

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4, wspace=0.3)  # 增加垂直间距
    plt.show()

    # ===== 动画演示 (选做) =====
    print("\n3. 实时动画演示 (选做):")
    print("-" * 30)
    print("正在创建无阻力抛体运动实时动画...")

    # 创建无阻力实时动画
    try:
        anim_no_drag = create_realtime_animation(theta_deg=45, b_over_m=0, save_file=None)
        print("无阻力实时动画创建完成!")
    except Exception as e:
        print(f"无阻力实时动画创建失败: {e}")

    print("\n正在创建有阻力抛体运动实时动画...")
    # 创建有阻力实时动画
    try:
        anim_with_drag = create_realtime_animation(theta_deg=45, b_over_m=0.3, save_file=None)
        print("有阻力实时动画创建完成!")
    except Exception as e:
        print(f"有阻力实时动画创建失败: {e}")

    # ===== 详细结果输出 =====
    print("\n详细结果对比:")
    print("=" * 60)
    print("情况".ljust(20), "最大射程 (m)".ljust(15), "最佳角度 (°)".ljust(15))
    print("-" * 60)
    print("无阻力".ljust(20), f"{max_ranges[max_range_idx]:.2f}".ljust(15), f"{angles[max_range_idx]:.0f}".ljust(15))
    print("有阻力 (b/m=0.3)".ljust(20), f"{ranges_with_drag[max_idx_wd]:.2f}".ljust(15), f"{angles_fine[max_idx_wd]:.0f}".ljust(15))
    print("=" * 60)

    print("\n结论:")
    print("- 无阻力时，45°发射角获得最大射程")
    print("- 有阻力时，最佳发射角小于45°")
    print("- 阻力使轨迹变短，能量不守恒")
    print("- 动画演示了运动过程和能量变化")