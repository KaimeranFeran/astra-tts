<img src="assets/astra-banner.gif" alt="Astra TTS 像素星空动效横幅" width="1152">

<p>
  <a href="docs/Astra_TTS_S1_DPO_技术报告.md"><img src="assets/links/technical-report.png" alt="技术报告" width="214" height="46"></a>
</p>
<p>
  <a href="https://github.com/KaimeranFeran/astra-tts/releases/tag/astra-tts"><img src="assets/links/download.png" alt="下载 S1 权重" width="130" height="32"></a>
  <a href="docs/reproduce.md"><img src="assets/links/reproduce.png" alt="推理与训练" width="115" height="32"></a>
  <a href="MODEL_CARD.md"><img src="assets/links/model-card.png" alt="模型卡" width="85" height="32"></a>
  <a href="benchmarks/README.md"><img src="assets/links/benchmarks.png" alt="逐句评测数据" width="130" height="32"></a>
</p>

# Astra TTS

Astra TTS 是基于 GPT-SoVITS V5 Turbo 的中文第一阶段（S1）进行后训练的权重。它从官方 S1 出发，用 553 对合成语音做离线 DPO 训练，推理时继续沿用官方 S2 和声码器。

![Astra TTS、GSV V5 Turbo、F5-TTS 与 CosyVoice 3 横向对比表](assets/benchmarks/comparison-table.png)

## 训练动机与 Loss

用官方 V5 Turbo 做中文配音时，哪怕音色已经很像参考音了，只要台词里读错或漏掉一个字，整句还是得重新生成。我们做这次后训练，就是想在保住原版音色的前提下，让一句台词第一次生成就能把字读对、把话读完。评测时，两个版本在每句话上都固定同一段参考音和同一个随机种子，各自只生成一次来对比。

第一轮全量训练直接用上了初筛出的 1,312 对样本。虽然两个 epoch 的总 Loss 均值从 **0.96099 降到了 0.95429**（其中 DPO 项从 **0.69305 降到 0.69186**），内部开发集的字错率也有所下降，但跑到 SeedTTS 全榜时，字错率超过 50% 的崩溃样本反而从原版的 8 句增加到了 18 句。排查 token 轨迹后发现，不少负例其实和原文读音一模一样，模型在压低这些序列概率的同时，也在部分句子上陷入了连续重复同一个语义 token 并提前结束的死循环。

后来我们重新清理了配对数据，只保留回读拼音或字数确实与原文有出入的 **553 对**，从官方 S1 重新起训，超参设为 β=2.0、正例 NLL 权重 0.02、学习率 5e-6，共跑 2 个 epoch（36 个优化步）。按每步样本数加权，第一轮 DPO Loss 的前、后半段均值从 **0.6925 降到 0.6913**，第二轮进一步降到 **0.6580 → 0.6493**。虽然第一轮的 18 步都没有跌破原先按经验预设的 0.65 阈值，但实际合成的改善非常明显：SeedTTS 中文主榜字错率从 **1.9815% 降到了 1.4717%**，严重错句也从 **8 句压到了 4 句**。详细的配对筛选与排障过程见 [技术报告](docs/Astra_TTS_S1_DPO_技术报告.md)，训练曲线与逐步记录见 [Loss 曲线](training/dpo_loss.png) 和 [36 步日志](training/train_steps.csv)。

## 测评结果

| 测试集 | 指标 | 官方 V5 Turbo | Astra TTS |
| --- | --- | ---: | ---: |
| SeedTTS 中文主榜（2,020 句） | Paraformer 字错率 ↓ | 1.9815% | **1.4717%** |
| SeedTTS 中文主榜（2,020 句） | WavLM 音色相似度 ↑ | 0.77905 | 0.78048 |
| SeedTTS 中文主榜（2,020 句） | 字错率 >50% 的句数 ↓ | 8 | **4** |
| SeedTTS 400∶2,020 加权 | Paraformer 字错率 ↓ | 1.9452% | **1.4017%** |
| SeedTTS 400∶2,020 加权 | WavLM 音色相似度 ↑ | 0.77806 | 0.78037 |
| 游戏独立留出集（400 句） | Paraformer 字错率 ↓ | 5.4783% | **4.7489%** |
| 游戏独立留出集（400 句） | SenseVoice 字错率 ↓ | 5.9431% | **5.5103%** |
| 游戏独立留出集（400 句） | CAM++ 音色相似度 ↑ | 0.82415 | **0.82903** |

表中两版 GPT-SoVITS 采用相同的参考音、逐句随机种子和 8 步推理，字错率取所有句子的算术均值。主榜 WavLM 音色相似度比原版高 0.00143（按说话人配对的 95% 置信区间为 −0.00030 至 +0.00333），基本保持在同一水平。图中展示的「400∶2,020 加权」是把前期固定抽样的 400 句与全量 2,020 句合并计权，相当于这 400 句算了两次；与其他开源模型横向对比时，建议直接看 2,020 句全量主榜。各评分器配置与外部模型出处见 [评测数据说明](benchmarks/README.md)。

### 人工盲听

我们从 SeedTTS 固定随机 400 句里按顺序盲听了前 **72 句**，每句都把官方原版、第一轮 DPO 和 Astra TTS 打乱排列。填了总体偏好的 69 句里，有 **33 句听不出明显差别，26 句认为两个版本并列**；真正能单选出唯一胜出者的只有 10 句，揭盲后 Astra TTS 和第一轮 DPO 各占 4 票，官方原版 2 票。

盲听时比较直观的一个变化是电音变少了：这 72 句里被记下有电音的样本，官方原版有 **11 句**，第一轮 DPO 有 **7 句**，Astra TTS 只有 **4 句**。另外有几句台词听感上比原版略慢一点，不过把整个随机 400 句的时长算下来，原版平均 **5.713 秒**，Astra TTS 平均 **5.710 秒**，整体语速其实没有拉长。由于前 72 句恰好没碰上字错率超过 50% 的严重错句，这轮盲听反映的主要是常规样本下的日常听感。完整的揭盲统计与特殊样本复听见 [技术报告中的盲听章节](docs/Astra_TTS_S1_DPO_技术报告.md#我们的盲听记录400-句里实际听了-72-句)。

![SeedTTS 中文八模型字错率与相似度](assets/benchmarks/seedtts-models.png)

![400 句独立游戏台词双模型评测](assets/benchmarks/game400.png)

![模型参数量与 SeedTTS 音色相似度](assets/benchmarks/model-size-sim.png)

## 使用权重

去 [Astra TTS Release](https://github.com/KaimeranFeran/astra-tts/releases/tag/astra-tts) 下载 `astra-tts-s1.ckpt`，在 GPT-SoVITS V5 Turbo 中将它选为 GPT（S1）权重即可，SoVITS（S2）依然使用官方的 `s2Gv5turbo.pth`。完整的命令行与 API 配置见 [推理与训练指南](docs/reproduce.md)。

目前所有测试都是给一段参考音直接做零样本合成，还没有测试在这个权重基础上拿特定说话人的录音继续微调，微调后的音色表现还有待实测。我们后续还会继续更新优化版本，进一步改善中文读音和合成听感。

## 代码与数据

| 路径 | 说明 |
| --- | --- |
| [`train_s1_dpo.py`](train_s1_dpo.py) | 原生 S1 前向计算、参考模型对数概率缓存、DPO 训练与官方兼容权重导出 |
| [`rollout_funnel.py`](rollout_funnel.py)、[`build_dpo_pairs.py`](build_dpo_pairs.py)、[`filter_pairs.py`](filter_pairs.py) | 候选采样、音频渲染、ASR 回读打分、正负例配对及 553 对二次过滤 |
| [`training/`](training/) | 553 对样本的筛选记录、训练配置、36 步日志与 Loss 曲线 |
| [`eval_benchmark.py`](eval_benchmark.py)、[`benchmarks/`](benchmarks/) | 批量评测脚本、逐句测试得分、配对统计结果与外部基线出处 |

本仓库代码与 Astra S1 权重遵循 [MIT 许可证](LICENSE)，上游组件与数据集的来源及使用说明见 [NOTICE](NOTICE.md)。
