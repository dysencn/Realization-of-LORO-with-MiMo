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
        self.history_transitions = []

    def translate_observation(self, observation):
        # 1. 翻译当前最新状态
        current_state_desc = self.obs_translator.translate(observation)
        
        # 2. 组装历史轨迹信息 (In-Context History)
        history_desc = ""
        if len(self.history_transitions) > 0:
            history_desc += "\n### Recent History Trajectory\n"
            # 限制只给大模型看最近的 3-5 步，避免 Context 过长导致调用成本高且干扰判断
            for i, trans in enumerate(self.history_transitions[-4:]):
                history_desc += f"Step {i+1}:\n"
                history_desc += f"  - State: {trans['state_desc']}\n"
                history_desc += f"  - Your Action: Apply a torque of {trans['action']:.2f}\n"
                history_desc += f"  - Result: Obtained reward of {trans['reward']:.2f}\n"
        else:
            history_desc = "\n### Recent History Trajectory\nNo history available yet. This is the first step."

        # 3. 组合最终发给大模型的字符串
        prompt_parts = [
            "### Game Description",
            self.game_describer.describe_game(),
            
            "\n### Goal",
            self.game_describer.describe_goal(),
            
            history_desc,
            
            "\n### Target Current State to Act Upon",
            current_state_desc,
            
            "\n### Action Instruction",
            self.game_describer.describe_action(),
            
            "\nPlease provide a very brief physics analysis of the current state and velocity trajectory, then output your next torque choice inside < >. Example: <-1.50>"
        ]
        
        return "\n".join(prompt_parts)
    
    def record_transition(self, state_desc, action_val, reward, next_state_desc):
        """【优化】传入包含 next_state_desc 的完整四元组描述"""
        self.history_transitions.append({
            "state_desc": state_desc,
            "action": action_val,
            "reward": reward,
            "next_state_desc": next_state_desc
        })

    def terminate_episode(self, train=False):
        # 每个回合结束时的清理工作
        self.current_episode_rewards = []
        self.current_episode_messages = []
        return {}
    
