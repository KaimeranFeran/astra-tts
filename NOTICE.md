# 来源和许可

本仓库的项目代码、文档、图表和 Astra S1 checkpoint 按 [MIT](LICENSE) 发布。上游 GPT-SoVITS 版权归 RVC-Boss 及其贡献者。官方预训练模型发布页标注 MIT。第三方依赖和数据仍按各自来源的条款使用。

| 组件 | 来源 |
| --- | --- |
| GPT-SoVITS 及原始权重 | [源码与许可](https://github.com/RVC-Boss/GPT-SoVITS/blob/b4570b876f5c086819ba84e3215472733c6a7b70/LICENSE) · [预训练权重](https://huggingface.co/lj1995/GPT-SoVITS) |
| 合成参考语音 | [AISHELL-3](https://www.openslr.org/93/) |
| 训练及独立游戏集目标文本 | [Genshin_Dataset](https://modelscope.cn/datasets/aihobbyist/Genshin_Dataset) · [StarRail_Dataset](https://modelscope.cn/datasets/aihobbyist/StarRail_Dataset) |
| SeedTTS 数据与评分 | [官方评测实现](https://github.com/BytedanceSpeech/seed-tts-eval) · [中文数据镜像](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval) |
| 评测器 | [FunASR](https://github.com/modelscope/FunASR) · [WavLM 说话人相似度权重](https://huggingface.co/k2-fsa/TTS_eval_models) |

发布的逐句数据来自本项目运行，包含样本编号、数字指标和部分分层字段。训练发布材料包含筛选索引和复现代码。游戏原台词、参考语音、合成训练音频及含其特征的缓存由各自来源的条款约束，保存在原项目中。复现实验需从来源取得有权使用的输入。
