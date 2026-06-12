import pickle

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from pretrain_from_llm import get_llm_data_paths, hyperparams


ENV_ID = "Pendulum-v1"
CACHE_PATH = "data/fast_results_Pendulum-v1.pkl"
OUTPUT_PATH = "reproduction_results.png"


def episode_return(episode):
    if hasattr(episode, "compute_return"):
        return float(episode.compute_return())
    return float(np.sum(episode.rewards))


def load_cache(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def load_llm_baseline(env_id, n_eps):
    path_7b, path_32b = get_llm_data_paths(env_id)

    with open(path_7b, "rb") as file:
        dataset_7b = pickle.load(file)
    rewards_7b = [episode_return(ep) for ep in dataset_7b.episodes[:n_eps]]

    rewards_32b = None
    if path_32b is not None:
        with open(path_32b, "rb") as file:
            dataset_32b = pickle.load(file)
        rewards_32b = [episode_return(ep) for ep in dataset_32b.episodes[:n_eps]]

    return rewards_7b, rewards_32b


def stack_runs(cache, key_prefix, n_exp, n_episodes):
    runs = []
    for i in range(n_exp):
        key = f"{key_prefix}_{i}"
        if key not in cache:
            raise KeyError(f"Missing {key} in {CACHE_PATH}")
        run = np.asarray(cache[key], dtype=np.float32)
        if len(run) < n_episodes:
            raise ValueError(f"{key} has {len(run)} points, expected {n_episodes}.")
        runs.append(run[:n_episodes])
    return np.vstack(runs)


def random_baseline(n_trials=200, max_episode_len=200, seed=42069):
    env = gym.make(ENV_ID)
    returns = []
    for i in range(n_trials):
        observation, _ = env.reset(seed=seed + i)
        episode_reward = 0.0
        for _ in range(max_episode_len):
            action = env.action_space.sample()
            observation, reward, done, truncated, _ = env.step(action)
            episode_reward += float(reward)
            if done or truncated:
                break
        returns.append(episode_reward)
    env.close()
    return float(np.mean(returns))


def summarize(runs):
    return np.mean(runs, axis=0), np.std(runs, axis=0)


def plot_curve(ax, x, mean, std, label, color):
    ax.plot(
        x,
        mean,
        label=f"{label}. Cum. reward={int(np.sum(mean))}",
        color=color,
        linewidth=1.4,
    )
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.22, linewidth=0)


def main():
    n_exp = hyperparams["n_exp"]
    n_episodes = hyperparams["n_episodes"]
    n_pretrain_eps = hyperparams["n_pretrain_eps"]

    cache = load_cache(CACHE_PATH)
    online_runs = stack_runs(cache, "on_policy", n_exp, n_episodes)
    loro_runs = stack_runs(cache, "loro", n_exp, n_episodes)

    mean_online, std_online = summarize(online_runs)
    mean_loro, std_loro = summarize(loro_runs)

    deepseek_rewards, path_32b_rewards = load_llm_baseline(ENV_ID, n_pretrain_eps)
    deepseek_baseline = float(np.mean(deepseek_rewards))
    path_32b_baseline = (
        float(np.mean(path_32b_rewards)) if path_32b_rewards is not None else None
    )
    random_score = random_baseline(
        max_episode_len=hyperparams["max_episode_len"],
        seed=hyperparams["seed"],
    )

    x = np.arange(n_episodes)
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    plt.rcParams["font.size"] = 15

    plot_curve(ax, x, mean_online, std_online, "On-policy", "#1f77b4")
    plot_curve(ax, x, mean_loro, std_loro, "LORO", "#ff7f0e")

    ax.axhline(
        deepseek_baseline,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.4,
        label=f"DeepSeek. Cum. reward={int(deepseek_baseline * n_episodes)}",
    )
    if path_32b_baseline is not None:
        ax.axhline(
            path_32b_baseline,
            color="#d62728",
            linestyle=":",
            linewidth=1.4,
            label=f"DeepSeek-32B. Cum. reward={int(path_32b_baseline * n_episodes)}",
        )
    ax.axhline(
        random_score,
        color="#9467bd",
        linestyle=":",
        linewidth=1.4,
        label=f"Random. Cum. reward={int(random_score * n_episodes)}",
    )

    ax.set_title("Pendulum", fontsize=20)
    ax.set_xlabel("# of episodes", fontsize=16)
    ax.set_ylabel("Episode reward", fontsize=16)
    ax.grid(False)
    ax.legend(loc="lower right", frameon=True, fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=300)
    print(f"Saved figure to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
