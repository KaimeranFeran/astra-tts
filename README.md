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

Astra TTS 是基于 GPT-SoVITS V5 Turbo 中文第一阶段（S1）后训练得到的权重。我们从官方 S1 出发，用 553 对合成语音做离线 DPO 训练。推理沿用官方 S2 和声码器。

![Astra TTS、GSV V5 Turbo、F5-TTS 与 CosyVoice 3 横向对比表](assets/benchmarks/comparison-table.png)

## 训练动机与 Loss

用官方 V5 Turbo 做中文配音，音色已经像参考音了，台词里一个字读错或漏掉，还是得重新生成。我们希望保住原版的音色，让台词第一次生成就更容易读对、读完。评测时，两版对每句使用同一参考音和随机种子，各生成一次。

第一次全量训练用了 1,312 对。两个 epoch 的总 Loss 均值从 **0.96099 降到 0.95429**，DPO 项从 **0.69305 降到 0.69186**。中文开发集的字错率也下降了，但 SeedTTS 全榜字错率超过 50% 的句子从原版的 8 句增至 18 句。追查发现，部分句子的 S1 在连续重复同一个语义 token 后提前结束。我们重新检查负例，留下回读拼音或字数与原文有差异的 **553 对**，从官方 S1 重新起训。发布版使用 β=2.0、正例 NLL 权重 0.02、学习率 5e-6，共 2 个 epoch、36 个优化步。[配对、故障诊断与训练设置](docs/Astra_TTS_S1_DPO_技术报告.md)

按每步样本数加权，发布版第一轮 DPO Loss 的前、后半段均值为 **0.6925 → 0.6913**，第二轮为 **0.6580 → 0.6493**。第一轮 18 步都高于原先设定的 0.65。我们按固定条件下的实际合成结果验收，SeedTTS 中文主榜字错率从 **1.9815% 降至 1.4717%**，严重错误从 **8 句降至 4 句**。[Loss 曲线](training/dpo_loss.png) · [36 步日志](training/train_steps.csv)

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

团队两版使用相同参考音、逐句 seed 和 8 步推理，字错率取逐句均值。SeedTTS 的加权图把全量中的固定 400 句各计两次。外部模型来自公开评测，采用其全量成绩。统一对比以 2,020 句主榜口径为准。主榜 WavLM 相似度差值为 +0.00143，按说话人配对的 95% 区间为 −0.00030 至 +0.00333。评分器、推理设置和外部来源见 [评测说明](benchmarks/README.md)。

### 人工盲听

我们按包内顺序听了 SeedTTS 固定随机 400 句中的前 **72 句**。每句随机排列官方原版、第一轮 DPO 和 Astra TTS。69 句填了总体偏好，其中 **33 句无明显区别、26 句两版并列**。剩下 10 句有唯一首选，Astra TTS 与第一轮 DPO 各 4 票，官方原版 2 票。

听审里，Astra TTS 被标有电音的句子更少。官方原版有 **11 句**，第一轮 DPO 有 **7 句**，Astra TTS 有 **4 句**。部分台词听起来略慢，但放到整个随机 400 句，原版与 Astra TTS 的平均音频时长分别为 **5.713 秒和 5.710 秒**。这次盲听没有覆盖字错率超过 50% 的句子，主要反映普通样本的听感。[听审记录与时长对照](docs/Astra_TTS_S1_DPO_技术报告.md#我们的盲听记录400-句里实际听了-72-句)

![SeedTTS 中文八模型字错率与相似度](assets/benchmarks/seedtts-models.png)

![400 句独立游戏台词双模型评测](assets/benchmarks/game400.png)

![模型参数量与 SeedTTS 音色相似度](assets/benchmarks/model-size-sim.png)

## 使用权重

从 [Astra TTS Release](https://github.com/KaimeranFeran/astra-tts/releases/tag/astra-tts) 下载 `astra-tts-s1.ckpt`。在 GPT-SoVITS V5 Turbo 中将它选为 GPT 权重，SoVITS 选择 `s2Gv5turbo.pth`。[API 配置和复现步骤](docs/reproduce.md)

这次评测用参考音直接合成。我们还没试过用特定说话人的录音继续微调，因此微调后能把音色还原到什么程度，还需要实测。后续还会发布优化版本，继续改善中文读音和合成听感。

## 代码与数据

| 文件 | 用途 |
| --- | --- |
| [`train_s1_dpo.py`](train_s1_dpo.py) | 原生 S1 前向、冻结参考对数概率缓存、DPO 训练及兼容 checkpoint 导出 |
| [`rollout_funnel.py`](rollout_funnel.py)、[`build_dpo_pairs.py`](build_dpo_pairs.py)、[`filter_pairs.py`](filter_pairs.py) | 采样、解码、ASR 打分、正负例配对和二次筛选 |
| [`training/`](training/) | 553 对的选择索引、运行配置、36 步训练日志和损失曲线 |
| [`eval_benchmark.py`](eval_benchmark.py)、[`benchmarks/`](benchmarks/) | 推理评分入口、团队逐句数值、成对统计和公开模型出处 |

项目代码及 Astra S1 权重采用 [MIT](LICENSE)。上游依赖、数据来源和发布材料的使用范围见 [NOTICE](NOTICE.md)。
