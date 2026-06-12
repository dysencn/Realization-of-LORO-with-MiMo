import pickle, json, gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

# ----------------- 1. 加载所有数据 -----------------
# 加载 LORO 和 On-policy 训练结果 (从 online_main.py 生成的文件)
try:
    with open('data/fast_results_Pendulum-v1.pkl', 'rb') as f:
        online_results = pickle.load(f)
except FileNotFoundError:
    print("错误：未找到 online 训练数据，请先运行 online_main.py")
    exit()

# 加载 deepseek 基准分 (从你刚刚跑完的 llm_main.py 生成)
try:
    with open('data/deepseek_stats.json', 'r') as f:
        mimo_data = json.load(f)
    mimo_baseline = mimo_data["average_reward"]
except FileNotFoundError:
    print("警告：未找到 deepseek_stats.json，将不显示 deepseek 基准线")
    mimo_baseline = None

# ----------------- 2. 现场运行 Random 策略 -----------------
print("正在采集 Random 随机基准数据...")
env = gym.make("Pendulum-v1")
random_returns = []
for _ in range(200): # 跑10局取平均
    obs, _ = env.reset()
    ep_ret = 0
    for _ in range(200): # 对应 Pendulum 的 max_steps
        action = env.action_space.sample()
        _, r, d, t, _ = env.step(action)
        ep_ret += r
        if d or t: break
    random_returns.append(ep_ret)
random_baseline = np.mean(random_returns)

# ----------------- 3. 绘图逻辑 (参考官方风格) -----------------
def smooth_data(data, window=5):
    """简单的移动平均平滑，比 Rbf 更适合展示训练趋势"""
    return np.convolve(data, np.ones(window)/window, mode='valid')

plt.figure(figsize=(10, 6))
plt.rcParams["font.size"] = 12

# 绘制 LORO 和 On-policy 的曲线
# 如果你有多次实验数据（n_exp > 1），可以用 fill_between 画阴影，目前按单次平均处理
colors = {'loro': '#ff7f0e', 'on_policy': '#1f77b4'}
for label, rewards in online_results.items():
    y = smooth_data(rewards)
    x = np.arange(len(y))
    plt.plot(x, y, label=f'{label.upper()} (Online RL)', 
             color=colors.get(label), linewidth=2.5)

# 绘制 deepseek 基准线 (红色虚线)
if mimo_baseline is not None:
    plt.axhline(y=mimo_baseline, color='red', linestyle='--', 
                label=f'deepseek Baseline ({mimo_baseline:.1f})', alpha=0.8)

# 绘制 Random 基准线 (灰色点线)
plt.axhline(y=random_baseline, color='gray', linestyle=':', 
            label=f'Random Baseline ({random_baseline:.1f})', alpha=0.6)

# 装饰美化
plt.title('Pendulum-v1: Performance Comparison', fontsize=15)
plt.xlabel('Number of Episodes', fontsize=12)
plt.ylabel('Episode Reward', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend(loc='lower right', frameon=True)

# 保存图片
plt.savefig('reproduction_results.png', dpi=300, bbox_inches='tight')
print("\n>>> 绘图完成！结果已保存至: reproduction_results.png")
plt.show()