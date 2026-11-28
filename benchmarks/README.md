# 评测数据

[`seedtts_zh.csv`](seedtts_zh.csv) 含 SeedTTS `test-zh` 全量 2,020 句的逐句分数。`random400` 为历史固定抽样标记。[`game400.csv`](game400.csv) 含独立游戏留出集的 400 条配对分数。[`dev200.csv`](dev200.csv) 是开发阶段的 200 条快筛。[`regression11.csv`](regression11.csv) 记录有针对性抽选的 11 句回归测试，其中两句与固定随机 400 重合。

| 数据集 | 内容准确率 | 说话人相似度 | 配对区间 |
| --- | --- | --- | --- |
| SeedTTS 中文 | Paraformer，按字符编辑距离计分，报告沿用 WER 名称 | WavLM 余弦相似度 | 按参考说话人重采样 |
| 游戏留出集 | Paraformer、SenseVoice | CAM++ 余弦相似度 | 按游戏、句长、考点分层重采样 |
| 开发集 | Paraformer、SenseVoice | CAM++ 余弦相似度 | 逐句配对重采样 |

CSV 的 `cer` 以比例存储。原实验先对每句算错字率，再对所有句做算术平均。两套 ASR 对专名和同音字的识别可能不同。`sim` 按余弦相似度保留原尺度。推理时固定 `temperature=.7`、`top_p=.85`、`top_k=1025`、`repetition_penalty=1.35`、`cfg_rate=0`、S2 8 步和逐句 seed，生成音频为 48 kHz。团队比较只替换 S1。SeedTTS 有一段略超 10 秒的参考音在推理时裁去边缘静音，相似度评分使用原音。

```bash
python tools/summarize_results.py
```

`seedtts_zh/full` 是主榜正式成绩。`seedtts_zh/weighted_with_overlap` 用 `(400 × 固定子集均值 + 2020 × 主榜均值) / 2420`，固定 400 句同时属于主榜，所以各计两次。用户提供的展示图采用这组团队成绩。外部模型的公开值采用各自的全量口径，可在 [`external_seedtts_zh.csv`](external_seedtts_zh.csv) 查看来源和推理设置。

- Qwen3-TTS、VoxCPM2、CosyVoice 3 使用 UltraEval-Audio 公开复测。其 SIM 百分制数值除以 100。
- F5-TTS、MaskGCT、ZipVoice 取 [ZipVoice 论文表 I](https://arxiv.org/html/2506.13053#S2.T1)。
- 参数散点图中两版 GPT-SoVITS 均统计 S1 + S2（459,114,698 参数）。另有声码器和前端编码器。外部模型按论文或模型卡标称规模，各来源的模块统计范围可能不同。

游戏留出集的 400 句来自原神 6.3 和崩铁 4.2 中文台词，两款各 200 句。参考音为 8 名训练未见 AISHELL-3 说话人。台词角色和合成参考说话人彼此独立。留出集与训练、开发和 SeedTTS 清单经过归一化精确匹配及近重复检查。抽样元数据见 [`game400_sampling.json`](game400_sampling.json)，分组结果见 [`game400_report.json`](game400_report.json)。
