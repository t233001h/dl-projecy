# 电商 FAQ 问答与对比学习

本项目是一个电商 FAQ 检索实验：将用户问题与知识库中的标准问题匹配，返回对应的固定答案，并支持根据相似度阈值拒答。

实验使用 AI 草拟的模拟商城数据，包含 100 条标准问题，覆盖订单、物流、退款、支付和售后等场景。对比 TF-IDF、BM25、原始 BGE 和对比学习微调后的 BGE，使用 Top-1、Recall@3、MRR 和库外误接受率评估效果。微调模型基于 `BAAI/bge-small-zh-v1.5`，使用正样本问句对和 MultipleNegativesRankingLoss 训练。

## 安装环境

使用 Python 3.12，在项目根目录执行以下 PowerShell 命令：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8='1'
```

## 启动项目

使用原始 BGE 启动网页演示：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py -- --faq data/faq.json --model outputs/base_model
```

浏览器打开终端显示的地址（默认 `http://localhost:8501`），输入购物问题即可查询。此命令未加载拒答阈值。

若已准备好微调权重，可启动带拒答功能的演示：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py -- --faq data/faq.json --model outputs/runs/gpu-train-5090/best_model --threshold outputs/runs/final-eval-5090/threshold-BGE-tuned.json
```

也可以通过命令行查询，省略 `--query` 则进入交互模式：

```powershell
.\.venv\Scripts\python.exe -m faq_system.cli --faq data/faq.json --model outputs/base_model --query '已经付钱但没发货怎么取消'
```

模型权重不随 Git 仓库分发，需自行准备上述本地模型目录。原始模型也可省略 `--model`，首次运行会从 Hugging Face 下载配置中指定版本的模型，需要能够访问 Hugging Face。拒答阈值必须与使用的模型和 FAQ 库匹配。

## 运行实验

正式训练在安装好 CUDA 版 PyTorch 的 GPU 环境中执行：

```bash
python -m faq_system.train --model outputs/base_model --batch-size 16 --output outputs/runs/gpu-train-new
```

训练完成后，在本机评估四组方法：

```powershell
.\.venv\Scripts\python.exe -m faq_system.evaluate --base-model outputs/base_model --fine-tuned outputs/runs/gpu-train-5090/best_model --training-log outputs/runs/gpu-train-5090/training.jsonl --threads 2 --output outputs/runs/eval-new
```

如使用本次训练结果，将评估命令中的微调模型和日志路径替换为 `outputs/runs/gpu-train-new/` 下的对应文件。省略 `--fine-tuned` 和 `--training-log` 可只评估三组基线。训练和评估的输出目录必须尚不存在。

已有实验结果位于 `outputs/runs/final-eval-5090/`，包含指标汇总、预测结果、错误案例、拒答阈值与图表；训练日志位于 `outputs/runs/gpu-train-5090/`。
