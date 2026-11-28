# 来源与许可说明

本仓库的训练与评测代码、文档、图表以及 Astra S1 权重均按 [MIT 许可证](LICENSE) 发布。上游 GPT-SoVITS 的版权归 RVC-Boss 及其贡献者所有，官方预训练模型仓库同样标注为 MIT 许可。项目中涉及的第三方依赖与数据集，仍分别遵循各自原有的许可条款。

| 组件 | 来源与说明 |
| --- | --- |
| GPT-SoVITS 与基础权重 | [上游源码及 MIT 许可](https://github.com/RVC-Boss/GPT-SoVITS/blob/b4570b876f5c086819ba84e3215472733c6a7b70/LICENSE) · [官方预训练模型仓库](https://huggingface.co/lj1995/GPT-SoVITS) |
| 合成参考音频 | [AISHELL-3 普通话语料库](https://www.openslr.org/93/)（Apache-2.0） |
| 训练与游戏留出集台词文本 | [Genshin_Dataset](https://modelscope.cn/datasets/aihobbyist/Genshin_Dataset) · [StarRail_Dataset](https://modelscope.cn/datasets/aihobbyist/StarRail_Dataset) |
| SeedTTS 评测集与脚本 | [seed-tts-eval 官方仓库](https://github.com/BytedanceSpeech/seed-tts-eval) · [中文测试集镜像](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval) |
| 自动评测模型 | [FunASR (Paraformer / SenseVoice / CAM++)](https://github.com/modelscope/FunASR) · [WavLM 说话人验证权重](https://huggingface.co/k2-fsa/TTS_eval_models) |

为遵守各数据源的分发条款，本仓库仅上传了代码、553 对样本的筛选记录，以及包含样本编号和数值指标的评测表，不包含游戏原始台词文本、参考录音、合成训练音频或带有原始特征的缓存文件。如果需要从头复现采样与训练流程，请从上表列出的原始渠道自行获取相应数据。
