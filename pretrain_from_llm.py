import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import gymnasium as gym
import numpy as np
import d3rlpy
import pickle


PENDULUM_DEEPSEEK_PATH = "data/Pendulum_deepseek-v4-pro_Neps_5_20260610221028.pkl"
PRETRAIN_STEPS = (1000, 3000)


def get_llm_data_paths(env):
    env_name = env.split("-")[0]
    if env_name != "Pendulum":
        raise ValueError(f"Only Pendulum is configured in this reproduction, got {env}.")

    path_7b = PENDULUM_DEEPSEEK_PATH
    path_32b = None
    return path_7b, path_32b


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
    "n_steps_per_epoch": 200,
    "n_pretrain_steps": 1000,
}


def ensure_numpy_array(x, params=hyperparams):
    observation_space = gym.make(params["env"]).observation_space
    if isinstance(observation_space, gym.spaces.Discrete):
        return np.eye(observation_space.n)[x]
    if not isinstance(x, np.ndarray):
        return np.array([x])
    return x


def get_new_dataset(dataset, n_eps):
    observations, actions, rewards, terminals = [], [], [], []
    for episode in dataset.episodes[:n_eps]:
        observations += [ensure_numpy_array(o) for o in episode.observations]
        actions += [a for a in episode.actions]
        rewards += [r for r in episode.rewards]
        terminals += [0] * (len(episode.rewards) - 1) + [1]

    dataset_new = d3rlpy.dataset.MDPDataset(
        observations=np.array(observations),
        actions=np.array(actions),
        rewards=np.array(rewards),
        terminals=np.array(terminals),
    )
    print(f"Number of episodes: {len(dataset_new.episodes)}")
    return dataset_new


def create_algo(params):
    action_space = gym.make(params["env"]).action_space
    if isinstance(action_space, gym.spaces.Box):
        return d3rlpy.algos.SACConfig(
            batch_size=params["batch_size"],
            gamma=params["gamma"],
        ).create(device=params["gpu"])

    return d3rlpy.algos.DoubleDQNConfig(
        batch_size=params["batch_size"],
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        target_update_interval=params["target_update_interval"],
    ).create(device=params["gpu"])


def pretrain_model_path(env, n_steps, n_eps, suffix=""):
    env_name = env.split("-")[0]
    return f"models/{env_name}_ddqn_pretrain_7b_{n_steps}_steps_{n_eps}{suffix}.pkl"


def pretrain_d3_path(env, n_steps, n_eps):
    env_name = env.split("-")[0]
    return f"models/{env_name}_sac_pretrain_deepseek_{n_steps}_steps_{n_eps}eps.d3"


if __name__ == "__main__":
    n_pretrain_eps = hyperparams["n_pretrain_eps"]
    hyperparams["target_update_interval"] = 200

    d3rlpy.seed(hyperparams["seed"])
    np.random.seed(hyperparams["seed"])

    path_7b, _ = get_llm_data_paths(hyperparams["env"])
    suffix = ""
    if "SFT" in path_7b:
        suffix = "SFT"
    elif "DS" in path_7b:
        suffix = "DS"

    with open(path_7b, "rb") as file:
        llm_dataset = pickle.load(file)
    llm_dataset_new = get_new_dataset(llm_dataset, n_pretrain_eps)

    os.makedirs("models", exist_ok=True)
    for n_steps in PRETRAIN_STEPS:
        algo = create_algo(hyperparams)
        algo.fit(
            llm_dataset_new,
            n_steps=n_steps,
            n_steps_per_epoch=hyperparams["n_steps_per_epoch"],
        )

        pickle_path = pretrain_model_path(
            hyperparams["env"],
            n_steps,
            n_pretrain_eps,
            suffix,
        )
        d3_path = pretrain_d3_path(hyperparams["env"], n_steps, n_pretrain_eps)
        with open(pickle_path, "wb") as file:
            pickle.dump(algo, file)
        algo.save(d3_path)
        print(f"Saved pickle model to {pickle_path}")
        print(f"Saved d3rlpy model to {d3_path}")
