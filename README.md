# 基于MiMo模型对LORO算法的复现

本项目复现了论文Improving the Data-efficiency of ReinforcementLearning by Warm-starting with LLM（https://arxiv.org/abs/2505.10861）

代码参考自原项目地址
https://github.com/duongnhatthang/LORO-legacy#

##运行

conda新建虚拟环境，python = 3.10

安装pytorch：

conda install torch

安装依赖：

pip install -r requirements.txt

数据生成：llm_main.py

预训练：pretrain_from_llm.py

在线训练：online_main.py

绘图：visualization.py