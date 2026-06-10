import os
from tqdm import trange
from datetime import datetime
import argparse


import gymnasium as gym
import numpy as np
import d3rlpy
import pickle

from env.classic_control import pendulum_translator
import env.translation_agent as translation_agent

import openai
import re

# 配置你的 API
client = openai.OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com" # 例如硅基流动的地址
)

def get_action_via_api(prompt, hyperparams):
    # 调用 deepseek
    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": prompt}],
        temperature=hyperparams["generate/temperature"],
        extra_body={"thinking": {"type": "disabled"}}
    )
    res_text = response.choices[0].message.content
    print(f"\n[LLM CoT]: {res_text}") # 打印思维链
    
    # 解析动作：论文要求动作在 < > 中，例如 <1.5>
    match = re.findall(r"<(.*?)>", res_text)


    if match:
        try:
            # 稳稳地提取思维链推导最后、最新给出的一个核心动作数值，并去除空格
            torque = float(match[-1].strip())
        except ValueError:
            print(f"[Warning]: 解析文本 '{match[-1]}' 为 float 失败。默认返回 0.0")
            torque = 0.0
    else:
        print("[Warning]: 未在模型回复中匹配到 <action> 格式。默认返回 0.0")
        torque = 0.0
        
    # 【核心修改】依照原论文，必须将扭矩限制在 [-2.0, 2.0] 之间
    if torque < -2.0 or torque > 2.0:
        print(f"[Warning] Torque {torque} out of bounds. Clamping to [-2.0, 2.0]")
        torque = max(-2.0, min(2.0, torque))
        
    return torque


def get_agent(device, hyperparams):
    """
    Returns an instance of the Agent with the provided model, tokenizer, device, and hyperparameters.
    """
    # parser = argparse.ArgumentParser(description="Place holder args to init stuff.")
    # parser.add_argument(
    #     "--is_only_local_obs",
    #     type=int,
    #     default=1,
    #     help="Whether only taking local observations, if is_only_local_obs = 1, only using local obs",
    # )
    # parser.add_argument(
    #     "--max_episode_len",
    #     type=int,
    #     default=hyperparams["max_episode_len"],
    #     help="The maximum number of steps in an episode",
    # )
    # args = parser.parse_args()
    # Create the agent with the specified parameters

    # 替代原本繁琐的 argparse
    # 直接创建一个简单的对象，手动赋值
    class SimpleArgs:
        def __init__(self):
            self.is_only_local_obs = 1
            self.max_episode_len = hyperparams["max_episode_len"]
    args = SimpleArgs() # 现在有了这个 args 对象，后面的初始化就不会报错了

    if hyperparams["env"] == "Pendulum-v1":
        print("Creating PendulumAgent for API mode")
        agent = translation_agent.PendulumAgent(
            model=None,
            tokenizer=None,
            device=device,
            generate_config_dict={
                key: value
                for key, value in hyperparams.items()
                if key.startswith("generate/")
            },
            ppo_config_dict={
                "batch_size": hyperparams["batch_size"],
                "mini_batch_size": hyperparams["batch_size"],
            },
            obs_translator=pendulum_translator.ObsTranslator(),
            game_describer=pendulum_translator.GameDescriber(args),
        )
    else:
        assert (
            False
        ), f"Environment {hyperparams['env']} is not supported. Please provide a valid environment."
    return agent


if __name__ == "__main__":
    hyperparams = {
        "model_name": "deepseek-v4-pro",
        "env": "Pendulum-v1",
        "lora/target_modules": [
            "q_proj",
            "up_proj",
            "o_proj",
            "k_proj",
            "down_proj",
            "gate_proj",
            "v_proj",
        ],
        "lora/r": 8,
        "lora/lora_alpha": 16,
        "lora/lora_dropout": 0.05,
        "lora/bias": "none",
        "lora/task_type": "CAUSAL_LM",
        "load_in_8bit": True,
        "batch_size": 1,
        "seed": 42069,
        "n_episodes": 5,  # 5000, #CartPole: 50m for 1 eps (length 39) for 32B, 36m (31 steps) for 7B, 15-25 steps for rand. Pong: 5.5h for 1 episode (500 length) on 7B with CoT, 9h for 32B
        "generate/max_new_tokens": 300,
        "generate/do_sample": True,
        "generate/top_p": 0.7,
        "generate/top_k": 0,
        "generate/temperature": 0.2,
        "max_episode_len": 200,  # 200 for CartPole-v0, 500 for Pong, 200 for MountainCar (optimal 110), 50 for Pendulum
        "eps": 0.0,  # 0.01,  # epsilon for exploration
        "SFT": False,
    }
    # wandb_run = wandb.init(project=os.environ.get("WANDB_PROJECT"), config=hyperparams)
    device = "cpu"
    HF_TOKEN = os.environ.get("HF_TOKEN")

    agent = get_agent(device, hyperparams)
    env = gym.make(hyperparams["env"])

    d3rlpy.seed(hyperparams["seed"])
    d3rlpy.envs.seed_env(env, hyperparams["seed"])
    np.random.seed(hyperparams["seed"])

    observations, actions, rewards, terminals = [], [], [], []
    episode_returns = [] # 新增：用于存储每局的总奖励
    counter = 0
    for episode in trange(hyperparams["n_episodes"]):
        observation, info = env.reset()
        done = False
        n_step = 0
        current_episode_reward = 0.0 # 新增：本局累积奖励
        while not done:
            # --- 核心改装点：调用 API ---
            # 1. 把当前状态翻译成文字 Prompt
            prompt = agent.translate_observation(observation)

            # 先把当前的 State 描述存下来，留着这一步执行完后记录到历史中
            current_state_desc = agent.obs_translator.translate(observation)

            # 2. 通过 API 获取动作数值
            action_val = get_action_via_api(prompt, hyperparams)
            # 3. 封装成环境需要的格式
            action = np.array([action_val], dtype=np.float32)

            # 执行步骤
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            current_episode_reward += float(reward) # 记录奖励

            # 【核心修改】获取 Step 之后的新状态描述
            next_state_desc = agent.obs_translator.translate(observation)

            # 【核心改装点】将完整的单步 Transition 喂给 agent 记录成历史
            agent.record_transition(current_state_desc, action_val, float(reward), next_state_desc)
            
            # 记录数据用于后续热启动训练
            observations.append(observation)
            actions.append(action)
            rewards.append(reward)
            n_step += 1
            if n_step >= hyperparams["max_episode_len"]:
                done = True
            terminals.append(int(done))
            print(n_step, observation, action, reward)
        # episode_stats = {
        #     "episode": episode,
        #     "sum_return": sum(agent.current_episode_rewards),
        #     "message_ct": len(agent.current_episode_messages),
        #     "episode_messages": agent.current_episode_messages,
        # }
        train_stats = agent.terminate_episode(train=hyperparams["SFT"])
        # episode_stats.update(train_stats)
        # wandb.log(episode_stats)

        episode_returns.append(current_episode_reward) # 存入本局总分
        print(f"Episode {episode} finished. Total Reward: {current_episode_reward}")


        if counter > 0 and counter % int(hyperparams["n_episodes"] % 100) == 0:
            print(
                f"Episode {counter}, sum return: {sum(agent.current_episode_rewards)}"
            )
        counter += 1
    
    # --- 新增：计算平均值并保存到 JSON ---
    avg_reward = np.mean(episode_returns)
    import json
    stats = {
        "model_name": hyperparams["model_name"],
        "env": hyperparams["env"],
        "n_episodes": hyperparams["n_episodes"],
        "average_reward": float(avg_reward),
        "all_episode_returns": episode_returns,
        "timestamp": datetime.now().strftime("%Y%m%d%H%M%S")
    }
    with open("data/deepseek_stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(f"\n>>> deepseek 平均奖励: {avg_reward}")
    print(">>> 统计结果已保存至 data/deepseek_stats.json")

    dataset = d3rlpy.dataset.MDPDataset(
        observations=np.array(observations),
        actions=np.array(actions),
        rewards=np.array(rewards),
        terminals=np.array(terminals),
    )
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    if hyperparams["SFT"]:
        is_SFT = "SFT"
    else:
        is_SFT = ""
    with open(
        "data/"
        + hyperparams["env"].split("-")[0]
        + "_"
        + hyperparams["model_name"].split("/")[-1]
        + "_Neps_"
        + str(hyperparams["n_episodes"])
        + "_"
        + timestamp
        + is_SFT
        + ".pkl",
        "wb",
    ) as file:
        pickle.dump(dataset, file)
