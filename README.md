<img src="assets/astra-banner.gif" alt="Astra TTS 像素星空动效横幅" width="1152">

# Astra TTS

Astra TTS 是 GPT-SoVITS V5 Turbo 的中文第一阶段（S1）后训练权重。它从官方 S1 出发，用 553 对合成语音做离线 DPO。推理继续使用官方 S2 和声码器。

[下载 S1 权重](https://github.com/KaimeranFeran/astra-tts/releases/tag/v0.1.0) · [推理与训练](docs/reproduce.md) · [模型卡](MODEL_CARD.md) · [逐句评测数据](benchmarks/README.md)

## 测评结果

![Astra TTS、GSV V5 Turbo、F5-TTS 与 CosyVoice 3 横向对比表](assets/benchmarks/comparison-table.png)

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

![SeedTTS 中文八模型字错率与相似度](assets/benchmarks/seedtts-models.png)

![400 句独立游戏台词双模型评测](assets/benchmarks/game400.png)

![模型参数量与 SeedTTS 音色相似度](assets/benchmarks/model-size-sim.png)

## 使用权重

从 [v0.1.0](https://github.com/KaimeranFeran/astra-tts/releases/tag/v0.1.0) 下载 `astra-tts-v0.1.0-s1.ckpt`。在 GPT-SoVITS V5 Turbo 中将它选为 GPT 权重，SoVITS 选择 `s2Gv5turbo.pth`。API 配置样例、上游代码版本及复核命令在 [推理与训练](docs/reproduce.md)。

## 代码与数据

| 文件 | 用途 |
| --- | --- |
| [`train_s1_dpo.py`](train_s1_dpo.py) | 原生 S1 前向、冻结参考对数概率缓存、DPO 训练及兼容 checkpoint 导出 |
| [`rollout_funnel.py`](rollout_funnel.py)、[`build_dpo_pairs.py`](build_dpo_pairs.py)、[`filter_pairs.py`](filter_pairs.py) | 采样、解码、ASR 打分、正负例配对和二次筛选 |
| [`training/`](training/) | 553 对的选择索引、运行配置、36 步训练日志、损失曲线和权重哈希 |
| [`eval_benchmark.py`](eval_benchmark.py)、[`benchmarks/`](benchmarks/) | 推理评分入口、团队逐句数值、成对统计和公开模型出处 |

项目代码及 Astra S1 权重采用 [MIT](LICENSE)。上游依赖、数据来源和发布材料的使用范围见 [NOTICE](NOTICE.md)。
