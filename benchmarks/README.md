# 评测数据说明

本目录保存了官方 V5 Turbo 与 Astra TTS 在同一台机器、相同推理参数下的逐句评测结果：

- [`seedtts_zh.csv`](seedtts_zh.csv)：SeedTTS 中文主榜（`test-zh`）全量 2,020 句的逐句得分，其中 `random400` 列标记了前期快筛所用的固定随机 400 句。
- [`game400.csv`](game400.csv)：独立游戏台词留出集（400 句）的逐句得分与分组标签。
- [`dev200.csv`](dev200.csv)：内部开发集（200 句）的对比得分，用于训练方案选型。
- [`regression11.csv`](regression11.csv)：针对第一轮 DPO 出现过严重提前结束的 11 个句子做的专项回归记录（其中 2 句已包含在固定随机 400 句内）。

| 测试集 | 字错率（CER / WER） | 音色相似度（SIM） | 置信区间重采样方式 |
| --- | --- | --- | --- |
| SeedTTS 中文主榜 | Paraformer 字符编辑距离（按榜单惯例称作 WER） | WavLM 余弦相似度 | 按参考说话人整群重采样 |
| 游戏独立留出集 | Paraformer、SenseVoice 双模型回读 | CAM++ 余弦相似度 | 按游戏来源 × 句长 × 考点分层重采样 |
| 内部开发集 | Paraformer、SenseVoice 双模型回读 | CAM++ 余弦相似度 | 逐句配对重采样 |

## 计分与推理口径

CSV 中的 `cer` 列均为 0 到 1 之间的比例值，汇总时先计算每句的字符错误率，再对全集取算术平均；`sim` 列为模型输出的余弦相似度原值。推理统一固定 `temperature=0.7`、`top_p=0.85`、`top_k=1025`、`repetition_penalty=1.35`、`cfg_rate=0`、S2 采样 8 步，并为每句绑定固定的随机种子，输出 48 kHz 音频。两次评测只替换 S1 权重。SeedTTS 中有一段参考音频略超 10 秒，推理时按前端规则裁掉了边缘静音，算音色相似度时仍与原始参考音频比对。

运行以下命令可以从 CSV 重新核对所有汇总指标：

```bash
python tools/summarize_results.py
```

## 关于主榜全量与加权口径

汇总脚本会输出两组 SeedTTS 数字：`seedtts_zh/full` 是 2,020 句全量主榜的正式成绩；`seedtts_zh/weighted_with_overlap` 则按 `(400 × 固定子集均值 + 2020 × 全量均值) / 2420` 计算，由于固定 400 句本身就抽自主榜，这个加权算法会把这 400 句计算两次。README 中的横向对比表和柱状图展示了这组加权成绩。与其他开源模型在同一基准下做严格对比时，请以 2,020 句全量主榜为准。

外部基线模型的公开成绩与出处整理在 [`external_seedtts_zh.csv`](external_seedtts_zh.csv) 中：

- **Qwen3-TTS、VoxCPM2、CosyVoice 3**：引用自 UltraEval-Audio 的公开复测结果（原表中的百分制 SIM 已折算为 0～1 小数）。
- **F5-TTS、MaskGCT、ZipVoice**：引用自 [ZipVoice 论文表 I](https://arxiv.org/html/2506.13053#S2.T1)。
- **参数量统计**：散点图中两版 GPT-SoVITS 均按推理主干 S1 + S2 合计（约 0.459B 参数），未计入前端编码器与声码器；外部模型则采用各自论文或模型卡公布的标称参数量。

## 游戏独立留出集构成

游戏留出集的 400 句台词从《原神》6.3 与《崩坏：星穹铁道》4.2 的中文文本里各抽 200 句，按 5 个句长区间和 4 类发音难点（专有名词、多音字、情绪语气、常规叙述）均衡配额，并排除了与训练集、开发集、SeedTTS 精确重复或字符 5-gram 近重复的句子。合成所使用的参考音来自 8 位未出现在训练集中的 AISHELL-3 说话人，台词原本所属的游戏角色与合成所用的参考音色之间没有对应关系。详细的抽样参数见 [`game400_sampling.json`](game400_sampling.json)，各分组对比数据见 [`game400_report.json`](game400_report.json) 与 [`game400_groups.csv`](game400_groups.csv)。
