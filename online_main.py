import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gymnasium as gym
import numpy as np
import d3rlpy
import pickle
from tqdm import trange
from datetime import datetime

from d3rlpy.metrics import EnvironmentEvaluator

from pretrain_from_llm import get_new_dataset, get_llm_data_paths


class OneHotWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        assert isinstance(
            env.observation_space, gym.spaces.Discrete
        ), "Only Discrete observation spaces are supported."
        self.n = env.observation_space.n
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(self.n,), dtype=np.float32
        )

    def observation(self, obs):
        one_hot = np.zeros((self.n,), dtype=np.float32)
        one_hot[obs] = 1.0
        return one_hot


def evaluate_qlearning_with_environment(
    algo,
    env,
    max_episode_len,
    n_trials: int = 10,
    epsilon: float = 0.0,
) -> float:
    episode_rewards = []
    for _ in range(n_trials):
        observation, _ = env.reset()
        episode_reward = 0.0
        count = 0
        while True:
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                if isinstance(observation, np.ndarray):
                    observation = np.expand_dims(observation, axis=0)
                elif isinstance(observation, (tuple, list)):
                    observation = [np.expand_dims(o, axis=0) for o in observation]
                else:
                    raise ValueError(
                        f"Unsupported observation type: {type(observation)}"
                    )
                action = algo.predict(observation)[0]
            observation, reward, done, truncated, _ = env.step(action)
            episode_reward += float(reward)
            count += 1
            if count >= max_episode_len:
                done = True

            if done or truncated:
                break
        episode_rewards.append(episode_reward)
    return float(np.mean(episode_rewards))


def create_algo_config(env, hyperparams):
    if isinstance(env.action_space, gym.spaces.Box):
        return d3rlpy.algos.SACConfig(
            batch_size=hyperparams["batch_size"],
            gamma=hyperparams["gamma"],
        )

    return d3rlpy.algos.DoubleDQNConfig(
        batch_size=hyperparams["batch_size"],
        learning_rate=hyperparams["learning_rate"],
        gamma=hyperparams["gamma"],
        target_update_interval=hyperparams["target_update_interval"],
    )


def clone_model(model_path, model):
    if model_path:
        return d3rlpy.load_learnable(model_path)
    if model is not None:
        return pickle.loads(pickle.dumps(model))
    return None


def evaluate_algo(dqn, env, eval_env, hyperparams):
    if hyperparams["env"] == "CliffWalking-v0":
        return evaluate_qlearning_with_environment(
            dqn, eval_env, hyperparams["max_episode_len"]
        )
    env_evaluator = EnvironmentEvaluator(env, n_trials=1)
    return env_evaluator(dqn, dataset=None)


def online_training(env, eval_env, hyperparams, explorer=None, model=None):
    algo_config = create_algo_config(env, hyperparams)

    dqn = clone_model(hyperparams.get("model_path"), model)
    if dqn is None:
        dqn = algo_config.create(device=hyperparams["gpu"])

    buffer = d3rlpy.dataset.ReplayBuffer(
        buffer=d3rlpy.dataset.FIFOBuffer(limit=hyperparams["buffer_size"]),
        env=env,
    )

    n_pretrain_eps = hyperparams["n_pretrain_eps"]
    if hyperparams.get("data_path"):
        with open(hyperparams["data_path"], "rb") as file:
            dataset = pickle.load(file)
        dataset_new = get_new_dataset(dataset, n_pretrain_eps)
        for episode in dataset_new.episodes:
            buffer.append_episode(episode)
            n_pretrain_eps -= 1
            if n_pretrain_eps <= 0:
                break

    if buffer.transition_count == 0:
        print("Empty buffer (just Online training)!")

    rewards = []
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    for _ in trange(n_pretrain_eps + hyperparams["n_online_eps"]):
        dqn.fit_online(
            env=env,
            buffer=buffer,
            explorer=explorer,
            n_steps=hyperparams["max_episode_len"],
            experiment_name=f"{timestamp}_online_training",
        )
        rewards.append(evaluate_algo(dqn, env, eval_env, hyperparams))
    return rewards


def make_envs(env_id):
    if isinstance(gym.make(env_id).observation_space, gym.spaces.Discrete):
        return OneHotWrapper(gym.make(env_id)), OneHotWrapper(gym.make(env_id))
    return gym.make(env_id), gym.make(env_id)


def seed_everything(env, eval_env, seed):
    d3rlpy.seed(seed)
    d3rlpy.envs.seed_env(env, seed)
    d3rlpy.envs.seed_env(eval_env, seed)
    np.random.seed(seed)


def load_pretrained_models(hyperparams, suffix):
    models = {}
    for n_steps in (1000, 3000):
        model_path = (
            f'models/{hyperparams["env"].split("-")[0]}_ddqn_pretrain_7b_'
            f'{n_steps}_steps_{hyperparams["n_pretrain_eps"]}{suffix}.pkl'
        )
        if not os.path.exists(model_path):
            print(f"Pretrained model not found, skipping: {model_path}")
            continue
        with open(model_path, "rb") as file:
            models[n_steps] = pickle.load(file)
    return models


def load_llm_returns(data_path, n_eps):
    with open(data_path, "rb") as file:
        dataset = pickle.load(file)

    returns = []
    for episode in dataset.episodes[:n_eps]:
        if hasattr(episode, "compute_return"):
            returns.append(float(episode.compute_return()))
        else:
            returns.append(float(np.sum(episode.rewards)))
    return returns


if __name__ == "__main__":
    hyperparams = {
        "env": "Pendulum-v1",
        "seed": 42069,
        "n_episodes": 200,
        "max_episode_len": 200,
        "eps": 0.1,
        "n_exp": 5,
        "n_pretrain_eps": 5,
        "n_online_eps": 195,
        "gpu": True,
        "buffer_size": 100000,
        "data_path": None,
        "model_path": None,
        "batch_size": 256,
        "learning_rate": 5e-5,
        "gamma": 0.99,
        "target_update_interval": 1000,
    }
    assert (
        hyperparams["n_episodes"]
        == hyperparams["n_pretrain_eps"] + hyperparams["n_online_eps"]
    ), "Check n_episodes=n_pretrain_eps+n_online_eps"

    env, eval_env = make_envs(hyperparams["env"])
    seed_everything(env, eval_env, hyperparams["seed"])

    explorer = None
    if not isinstance(env.action_space, gym.spaces.Box):
        explorer = d3rlpy.algos.ConstantEpsilonGreedy(hyperparams["eps"])

    path_7b, _ = get_llm_data_paths(hyperparams["env"])
    suffix = ""
    if "SFT" in path_7b:
        suffix = "SFT"
    elif "DS" in path_7b:
        suffix = "DS"

    cache = {}
    llm_returns = load_llm_returns(path_7b, hyperparams["n_pretrain_eps"])
    pretrained_models = load_pretrained_models(hyperparams, suffix)

    tmp_n_pretrain_eps = hyperparams["n_pretrain_eps"]
    pretrained_params = {
        **hyperparams,
        "data_path": None,
        "model_path": None,
        "n_pretrain_eps": 0,
        "n_online_eps": hyperparams["n_episodes"],
    }
    for n_steps, pretrained_model in pretrained_models.items():
        for i in range(hyperparams["n_exp"]):
            seed_everything(env, eval_env, hyperparams["seed"] + i)
            cache[f"pretrain_7b_{n_steps}_{i}"] = online_training(
                env,
                eval_env,
                pretrained_params,
                explorer,
                pretrained_model,
            )

    online_params = {
        **hyperparams,
        "data_path": None,
        "model_path": None,
        "n_pretrain_eps": 0,
        "n_online_eps": hyperparams["n_episodes"],
    }
    for i in range(hyperparams["n_exp"]):
        seed_everything(env, eval_env, hyperparams["seed"] + i)
        cache[f"online_{i}"] = online_training(env, eval_env, online_params, explorer)

    finetune_params = {
        **hyperparams,
        "data_path": path_7b,
        "model_path": None,
        "n_pretrain_eps": tmp_n_pretrain_eps,
        "n_online_eps": hyperparams["n_episodes"] - tmp_n_pretrain_eps,
    }
    for i in range(hyperparams["n_exp"]):
        seed_everything(env, eval_env, hyperparams["seed"] + i)
        cache[f"finetune_7b_{i}"] = online_training(
            env,
            eval_env,
            finetune_params,
            explorer,
        )

    # Compatibility aliases for the existing plotting script.
    preferred_loro_key = "finetune_7b"
    fallback_loro_key = "pretrain_7b_1000"
    for i in range(hyperparams["n_exp"]):
        if f"{preferred_loro_key}_{i}" in cache:
            cache[f"loro_{i}"] = llm_returns + cache[f"{preferred_loro_key}_{i}"]
        else:
            cache[f"loro_{i}"] = cache[f"{fallback_loro_key}_{i}"]
        cache[f"on_policy_{i}"] = cache[f"online_{i}"]

    official_output = (
        f'data/cache_{hyperparams["env"].split("-")[0]}_'
        f'Neps_{hyperparams["n_pretrain_eps"]}{suffix}.pkl'
    )
    with open(official_output, "wb") as file:
        pickle.dump(cache, file)

    fast_output = f'data/fast_results_{hyperparams["env"]}.pkl'
    with open(fast_output, "wb") as file:
        pickle.dump(cache, file)

    print(f"Saved official-style cache to: {official_output}")
    print(f"Saved plotting cache to: {fast_output}")
