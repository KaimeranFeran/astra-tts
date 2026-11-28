# 推理与训练

## 运行环境

原实验为 Linux、Python 3.10、PyTorch 2.6.0+cu124、FFmpeg、RTX 4090 24 GB。推荐先在独立虚拟环境安装 CUDA 版 PyTorch，再安装其余依赖。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 torchaudio==2.6.0
python -m pip install -r requirements.lock.txt

git clone https://github.com/RVC-Boss/GPT-SoVITS.git
git -C GPT-SoVITS checkout b4570b876f5c086819ba84e3215472733c6a7b70
python fetch_assets.py gsv
python -m nltk.downloader -d models/nltk_data averaged_perceptron_tagger_eng
```

如已有 GPT-SoVITS V5 Turbo 环境，可以直接加载发布权重。依赖锁用于还原训练与评测环境。预训练模型下载脚本会访问其上游镜像，文件来源见 [NOTICE](../NOTICE.md)。

## 推理

从 [GitHub Release](https://github.com/KaimeranFeran/astra-tts/releases/tag/v0.1.0) 将 `astra-tts-v0.1.0-s1.ckpt` 下载到仓库下的 `weights/`。完整性校验值在 [`training/checkpoint.json`](../training/checkpoint.json)。

```bash
sha256sum weights/astra-tts-v0.1.0-s1.ckpt
cd GPT-SoVITS
python api_v2.py -a 127.0.0.1 -p 9880 -c ../configs/tts_infer_astra.yaml
```

也可以在 V5 Turbo WebUI 选择相同的 S1 文件和官方 S2 `s2Gv5turbo.pth`。用 WebUI 选取权重前，可先把权重放进该安装使用的 GPT 权重目录。复核评测时使用下文脚本。它会固定 8 步推理和逐句 seed。

## 准备并训练偏好对

`rollout_funnel.py` 接受 JSONL 清单。每行至少提供 `utt_id`、`speaker`、`text`、`ref_text`、`ref_audio`、`seed`。训练清单还使用 `stratum` 和 `f0_band` 控制重采样和筛选。可参考 [`configs/manifest.example.jsonl`](../configs/manifest.example.jsonl)，把 `ref_audio` 替换成实际绝对路径。多音词分组应提供 `readings`。`prepare_refs.py` 和 `prepare_manifests.py` 提供本项目的参考音、分层抽样和去重实现。

在仓库根目录运行。以下命令用已有目标清单合成候选，再对候选评分和过滤。数据量变化时，保留的配对数会随之变化。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NLTK_DATA="$PWD/models/nltk_data"
python fetch_assets.py eval
python rollout_funnel.py audit --manifest data/train.jsonl --output runs/frontend-audit

for action in sample render score; do
  python rollout_funnel.py "$action" --manifest data/train.jsonl --output runs/candidates --steps 8 \
    --frontend-audit runs/frontend-audit/audit
done
python build_dpo_pairs.py initial --output runs/candidates --steps 8 --retry-count 2
for action in sample render score; do
  python rollout_funnel.py "$action" --manifest runs/candidates/retry.jsonl --output runs/candidates --steps 8 \
    --frontend-audit runs/frontend-audit/audit --round retry --retry-count 2
done
python build_dpo_pairs.py full --output runs/candidates --steps 8 --retry-count 2
python filter_pairs.py --pairs runs/candidates/pairs.jsonl --scores runs/candidates/scores_8 \
  --output runs/astra/pairs.jsonl --audit runs/astra/selection.jsonl
python train_s1_dpo.py cache --pairs runs/astra/pairs.jsonl --output runs/astra/cache.pt
python train_s1_dpo.py train --group C --beta 2.0 --nll-weight 0.02 --effective-batch 32 \
  --epochs 2 --max-tokens 12000 --allow-small --cache runs/astra/cache.pt --output runs/astra/s1.ckpt
```

正式训练最终采用 553 对。训练前验证缓存与官方 S1 的 SHA-256 相符。`train` 只加载并更新 S1，缓存从冻结的官方 S1 得到每个正负例的对数概率。项目提供重新构建流程及 [筛选记录](../training/selected_pairs.csv)，而准确复跑原始样本需分别取得 [原始输入](../NOTICE.md)。

## SeedTTS 中文评测

```bash
git clone --recursive https://github.com/BytedanceSpeech/seed-tts-eval.git
git -C seed-tts-eval checkout 752f4297f090c46bb1a55a1f7439e5944ddefe8d
git -C seed-tts-eval submodule update --init --recursive
export NLTK_DATA="$PWD/models/nltk_data"
python fetch_assets.py eval
python fetch_assets.py seedtts

python eval_benchmark.py run --manifest seedtts_data/zh/meta.lst --steps 8 --synth-workers 3 \
  --metrics paraformer wavlm --output runs/seedtts-official
python eval_benchmark.py run --manifest seedtts_data/zh/meta.lst --steps 8 --synth-workers 3 \
  --metrics paraformer wavlm --weights weights/astra-tts-v0.1.0-s1.ckpt --output runs/seedtts-astra
python eval_benchmark.py compare --base runs/seedtts-official/metrics.jsonl \
  --candidate runs/seedtts-astra/metrics.jsonl --output runs/seedtts-compare
```

显存较小时可降低 `--synth-workers`。两次运行应使用相同清单和推理参数。已有输出可通过逐句 seed、参考音和权重哈希核验后复用。[评测说明](../benchmarks/README.md)给出了两种 SeedTTS 汇总口径。
