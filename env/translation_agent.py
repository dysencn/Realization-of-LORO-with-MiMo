# env/translation_agent.py
import numpy as np

class PendulumAgent:
    def __init__(
        self,
        model,
        tokenizer,
        device,
        generate_config_dict,
        ppo_config_dict,
        obs_translator,
        game_describer,
    ):
        # API 模式下，这些其实都是 None，我们只需要保存翻译器
        self.obs_translator = obs_translator
        self.game_describer = game_describer
        self.current_episode_rewards = []
        self.current_episode_messages = []

    def translate_observation(self, observation):
        # 1. 数组转文字描述 (例如: The pendulum is at an angle of...)
        state_desc = self.obs_translator.translate(observation)
        
        # 2. 手动拼接 GameDescriber 里的信息
        # 因为你的 GameDescriber 只有碎片化的描述，我们需要组合它们
        prompt_parts = [
            "### Game Description",
            self.game_describer.describe_game(),
            
            "\n### Goal",
            self.game_describer.describe_goal(),
            
            "\n### Current State",
            state_desc,
            
            "\n### Action Instruction",
            self.game_describer.describe_action(),
            
            "\nPlease provide a very brief analysis of the current state, and output the torque in < >. Example: <1.25>"
        ]
        
        # 组合成最终发给 MIMO 的字符串
        prompt = "\n".join(prompt_parts)
        return prompt

    def terminate_episode(self, train=False):
        # 每个回合结束时的清理工作
        self.current_episode_rewards = []
        self.current_episode_messages = []
        return {}
    
