import openai
import re

# 配置你的 API
client = openai.OpenAI(
    api_key="sk-cxtcan3uysihkhkgdbo7islr26p8lqjpv7tioezdb912j2f4",
    base_url="https://api.xiaomimimo.com/v1" # 例如硅基流动的地址
)

def get_action_via_api(prompt):
    # 调用 MIMO 或其他模型
    response = client.chat.completions.create(
        model="mimo-v2-flash", # 或者 deepseek-reasoner
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    res_text = response.choices[0].message.content
    print(f"\n[LLM CoT]: {res_text}") # 打印思维链
    
    # 解析动作：论文要求动作在 < > 中，例如 <1.5>
    match = re.search(r"<(.*?)>", res_text)
    if match:
        try:
            return float(match.group(1))
        except:
            return 0.0
    return 0.0
