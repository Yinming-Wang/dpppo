# Reddit 策略阶段 DP-PPO 基线

这份实现以本地 Reddit 工程的 GPT-2 SFT 权重和固定奖励模型起步，复用相同的 D3 训练分区和摘要评估程序。PPO 用带价值头的策略、GAE、概率比裁剪及参考策略 KL 惩罚。训练对每条提示独立计算损失和梯度，联合裁剪策略与价值头的梯度，对梯度和加高斯噪声，再使用 AdamW 更新。采样为每步独立的 Poisson 抽样。旧策略快照每隔固定步数刷新，每批抽中的样本只做一次更新。算法结构参考 [Wu 等人的 DP-PPO 伪代码](https://arxiv.org/html/2310.16960#A6)。

## 环境

在目前可以运行 `reddit/scripts/evaluation.py` 的 Python 环境中运行。使用 GPU 训练时，应先确认该环境的 PyTorch 能识别 CUDA。缺少 Opacus 时，安装 `requirements.txt`。首次加载基础模型及数据可能需要本地 Hugging Face 缓存或网络。脚本会在 `HF_HOME` 未设置时尝试使用 `../imdb/.hf_cache`。

以下命令以 PowerShell 为例。

```powershell
Set-Location 'H:\毕业设计\最终源代码\dpppo'
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

## 训练

先用两个更新验证环境、模型加载和保存。这个检查点仅供流程检查。

```powershell
python -B train.py --device cuda --target-epsilon 8 --steps 2 --max-prompt-tokens 96 --max-new-tokens 8 --output-dir checkpoints/smoke
```

正式基线使用 GPT-2，执行 2,000 次策略更新，保存每 500 步及最终检查点。调整步数或采样率时应使用新的输出目录，脚本会重新标定噪声。

```powershell
python -B train.py --device cuda --target-epsilon 8 --delta 1e-5 --steps 2000 --output-dir checkpoints/gpt2_dpppo_eps8
```

最终 LoRA 策略、分词器和 `training_summary.json` 位于 `checkpoints/gpt2_dpppo_eps8/final/`。训练中只打印更新步数及隐私会计结果。`--target-epsilon` 约束整个 PPO 阶段，最终应以 `training_summary.json` 中的 `accounted_epsilon` 为准。

## 使用相同的 200 条样本评估

```powershell
python -B evaluate.py --model-path checkpoints/gpt2_dpppo_eps8/final --out-jsonl results/gpt2_dpppo_eps8.jsonl
```

默认参考对象为 Reddit 去重评估批次中 GPT-2、ε=8、2,000 步的汇总文件。包装脚本沿用其数据分区、抽样种子、抽样方式、样本数量和解码长度，并调用原 Reddit 评估脚本。完成后校验 200 条提示及参考摘要的指纹。`*.comparison.json` 的 `protocol_verified` 为 `true` 时，该次评估通过指纹检查。重跑时请指定新输出文件名。

如果要连续运行正式训练和评估，可以执行 `./run_train_and_eval.ps1`。训练成功才会进入评估，启动前会检查正式输出路径是否已存在。加 `-DryRun` 可以查看两条命令。

## 按模型规格训练与评估（Bash）

在 `dpppo` 目录下按规格运行。Windows 可使用 Git Bash。脚本复用 Reddit 工程的 Python 环境、SFT 和奖励模型。

| 模型 | 训练并自动评估 | 只训练 | 只评估 |
| --- | --- | --- | --- |
| GPT-2 Small | `bash scripts/small/run.sh` | `bash scripts/small/train.sh` | `bash scripts/small/eval.sh` |
| GPT-2 Medium | `bash scripts/medium/run.sh` | `bash scripts/medium/train.sh` | `bash scripts/medium/eval.sh` |
| GPT-2 Large | `bash scripts/large/run.sh` | `bash scripts/large/train.sh` | `bash scripts/large/eval.sh` |

`run.sh` 先检查评估步数、参考汇总和输出路径，再开始训练。训练成功后自动评估。如果训练已完成，可以用同规格的 `eval.sh` 运行评估。

默认在 CUDA 上训练 2,000 步，策略阶段目标 ε=8、δ=1e-5，每 500 步保存一次。评估逐个处理第 500、1,000、1,500 和 2,000 步，最后一步读取 `final/`。三种规格沿用同一批 200 条 Reddit 验证样本，每种规格用各自的奖励模型打分。Large 使用 Small 已保存的样本协议，之后可用 `REFERENCE_SUMMARY` 指定 Large GRPO 的评估汇总。

- 检查点在 `checkpoints/<small|medium|large>/eps8/`。
- ROUGE、平均奖励、逐样本输出及样本一致性校验在 `results/<small|medium|large>/eps8/step_<步数>/`。
- `--dry-run` 预览命令。用 `EVAL_STEPS="1000 2000"` 只评估指定步数。
- `STEPS`、`SAVE_EVERY` 和 `TARGET_EPSILON` 可覆盖默认设置。训练和评估时使用相同的值。可设置新的 `RUN_NAME` 区分重跑，例如 `RUN_NAME=eps8_repeat`。
- `DEVICE=cpu` 可在训练或评估时使用 CPU。Large 训练同时持有策略、采样策略、参考策略和奖励模型，FP32 权重就超过 8 GiB。

从 PowerShell 调用 Git Bash 的示例

```powershell
Set-Location 'H:\毕业设计\最终源代码\dpppo'
$env:PYTHON_BIN = 'E:/anaconda_envs/envs/reddit-gpt2/python.exe'
& 'E:/Git/Git/bin/bash.exe' scripts/small/run.sh --dry-run
& 'E:/Git/Git/bin/bash.exe' scripts/small/run.sh
```

## 论文中的隐私口径

在已经划分且固定的 D3 中，以增删一行提示定义相邻数据，固定上游 SFT 和奖励模型，仅核算 PPO 更新。脚本用 Opacus RDP 会计核算 Poisson 抽样的高斯机制，输出实际 ε、δ 与噪声倍率。这里的 ε 覆盖 D3 策略训练，论文中的 DP-Rank-GRPO ε 则按单次排序报告。上游模型如果也接触了某个需要保护的数据来源，那部分的隐私需要另行分析。若发布同一批训练数据上的多次独立训练结果，还需对这些训练进行组合分析。训练采用标准 PyTorch 浮点高斯采样，抽样、策略生成和梯度加噪分别使用独立随机性。

论文可将本地结果称为“策略阶段 DP-PPO 基线”，训练与评估细节以本地产物为准。

## Infinite-budget control

`TARGET_EPSILON=inf` uses zero gradient noise while retaining the same Poisson
sampling, per-record gradient clipping, normalization, and PPO updates.
It has no finite differential privacy guarantee. Finite budgets retain their
existing calibrated Gaussian noise and RDP accounting. Optional
`--noise-multiplier 0` is accepted only for the infinite-budget run; a positive
override is rejected for this zero-noise control.

Use `TARGET_EPSILON=inf RUN_NAME=epsinf bash scripts/small/train.sh` from Git
Bash. Steps and saving intervals still follow `STEPS` and `SAVE_EVERY`.
Checkpoints record `target_epsilon` and `accounted_epsilon` as the JSON string
`"inf"`, with `accounted_noise_multiplier=0` and an explicit zero-noise method
label. No bare nonstandard JSON Infinity constants are written.
