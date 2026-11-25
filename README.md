# 电商 FAQ 问答与对比学习

系统在标准问中检索，命中后返回模拟商城的固定答案。默认模型是 BAAI/bge-small-zh-v1.5，使用共享 BERT 编码器的末层 [CLS]，输出 512 维向量。训练使用每批意图唯一的正样本对和 MultipleNegativesRankingLoss。正式训练只在远程 CUDA 计算节点运行。

## 本机运行

使用 Python 3.12 及独立环境。Windows 的 PowerShell 可按以下顺序运行。若已在当前工作区装好 .venv，从最后两条开始。CPU 版的 PyTorch 与其余依赖分开安装。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m faq_system.data
.\.venv\Scripts\python.exe -m faq_system.cli --model outputs/base_model --query '已经付钱但没发货怎么取消'
```

省略 --query 可进入交互模式。--faq 可传 FAQ JSON 或同字段的 UTF-8 CSV，默认使用 12 条示例 FAQ。当前工作区的 outputs/base_model 存有官方 Safetensors、Tokenizer 和 Pooling 文件。如果在新机器上运行且可直接访问 Hugging Face，可省略 --model，由程序加载 configs/default.json 中钉住的官方 revision。

## 在「一〇七」训练

1. 使用 [科大统一身份认证进入「一〇七」](https://107.ustc.edu.cn)。将 outputs/faq-remote.zip 上传并解压，进入包含 faq_system、data、configs、scripts、requirements.txt 和 outputs/base_model 的项目目录。包里包含固定 revision 的预训练权重，训练无需访问 Hugging Face。
先在容器终端核对项目目录与权重文件：

```bash
pwd
ls -lh outputs/base_model/config.json outputs/base_model/modules.json outputs/base_model/model.safetensors
```

若提示文件不存在，先定位已解压的权重，再进入对应项目根目录：

```bash
find "$HOME" "$PWD" -type f -path '*/base_model/model.safetensors' 2>/dev/null
```

也可将 --model 改为容器内权重目录的绝对路径。Apptainer 中需要确认目录已挂载到容器。相对路径按命令当前目录解析。重试采用新的 --output 名称，旧目录保留用于排查。

2. 在平台终端创建独立环境，或者使用已验证的 PyTorch CUDA 镜像。按节点驱动和 GPU 型号选择 PyTorch CUDA 构建。RTX 5090 的计算能力是 sm_120，使用下面的 CUDA 12.8 构建。安装后在 GPU 计算节点执行实际张量计算与反向传播，确认内核可用；torch.cuda.is_available() 单独返回 True 仍不足以证明计算兼容。

```bash
conda create -n faq-bge python=3.12 -y
conda activate faq-bge
python -m pip install --upgrade 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m faq_system.data
```

3. 在平台提交 **单卡 GPU** 作业。可以用作业界面选择自己账号可用的分区、QOS 和单卡，将工作目录设为项目根目录。作业里先激活刚创建的环境；用终端提交时，在已激活环境和项目目录下提交 scripts/train.sbatch，按平台补上分区、QOS 与 GPU 参数，例如 --gres=gpu:1。脚本预设 4 CPU、12 GB 内存、1 小时，可按平台可用规格调整。以下命令的 Python 进程需要在计算节点运行。

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
x = torch.randn(32, 32, device="cuda", requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize()
print("GPU forward/backward OK")
PY
python -m faq_system.train --model outputs/base_model --batch-size 4 --smoke-steps 4 --output outputs/runs/gpu-smoke
```

4. 冒烟目录应有 run.json、training.jsonl、best_epoch.json 和 best_model/。确认日志有有限 loss、峰值显存及每步时间，并且进程成功完成模型重载。随后用同一环境提交正式训练。出现显存不足时将 batch size 改为 8，再改为 4，重试用新的 --output。每轮保存验证最好的模型，正式训练成功后下载整个 gpu-train 目录至本机相同位置。

```bash
python -m faq_system.train --model outputs/base_model --batch-size 16 --output outputs/runs/gpu-train
```

[一〇七深度学习作业指南](https://107.ustc.edu.cn/docs/guides/ai/deep-learning-homework/) · [PyTorch 按平台选构建](https://pytorch.org/get-started/locally/)

## 本机跑四组实验和演示

将已下载的远程实验目录放到 outputs/runs/gpu-train 后，在 PowerShell 运行：

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m faq_system.evaluate --base-model outputs/base_model --fine-tuned outputs/runs/gpu-train/best_model --training-log outputs/runs/gpu-train/training.jsonl --threads 2 --output outputs/runs/final-eval
.\.venv\Scripts\python.exe -m streamlit run app.py -- --faq data/faq.json --model outputs/runs/gpu-train/best_model --threshold outputs/runs/final-eval/threshold-BGE-tuned.json
```

每次评估用新的输出目录。还没有微调权重时，省略 --fine-tuned 和 --training-log 可跑三组基线，用 threshold-BGE.json 与原始模型演示拒答。只有词法模型时可用 --lexical-only。拒答阈值绑定候选库与模型指纹，变更后须重新评估。

- ranking.csv 与 summary.json 给出四组 Top-1、Recall@3、MRR、分组统计和时延。时延统计包含有答案与库外查询，使用 CPU 单条查询，计算区间为预处理、打分和排序。
- predictions.json、validation_thresholds.json 和 error_cases.json 可用于答辩抽查。阈值仅在验证集确定，测试集报告覆盖率、已知错答率和近域及域外误接受率。
- ranking.png、thresholds.png 和 training.png 分别用于展示排序指标、阈值取舍和训练曲线。训练图需要真实训练日志。

## 数据来源与切分

自编模拟数据由 AI 草拟。规则和问答用于课程演示。每个 FAQ 代表一个具体问题，业务类别是标签。训练仅从训练切分取用户问法并与标准问组成正对，挑选 checkpoint 时用 90 条候选，最终四组使用相同的 100 条标准问。自编评估数据用于比较当前样本上的表现。

| 查询 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|
| 库内 | 320 | 150 | 230 |
| 库外近域 | 0 | 30 | 30 |
| 库外域外 | 0 | 30 | 30 |

测试集的 230 条库内问法中有 160 条来自训练见过的意图，70 条来自 10 个训练未见意图。最终报告注明训练资源、数据版本、各组样本数及近域拒答案例。
