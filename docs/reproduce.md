# 推理与训练指南

如果你手头已经有能跑 GPT-SoVITS V5 Turbo 的环境，只需要去 [Astra TTS Release](https://github.com/KaimeranFeran/astra-tts/releases/tag/astra-tts) 下载 `astra-tts-s1.ckpt`，在 WebUI 或配置文件里把它选作 GPT（S1）权重，SoVITS（S2）继续用官方的 `s2Gv5turbo.pth` 就可以直接推理。下面的步骤主要用于从头搭建相同的评测与训练环境。

## 1. 环境准备

原始实验运行在 Linux、Python 3.10、PyTorch 2.6.0+cu124、FFmpeg 与单张 RTX 4090（24 GB）上。建议先创建虚拟环境并安装对应 CUDA 版本的 PyTorch，再按锁定文件安装其余依赖：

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

`fetch_assets.py` 会从上游仓库拉取官方预训练模型和前端依赖，各文件的来源说明见 [NOTICE](../NOTICE.md)。

## 2. 加载权重推理

将下载好的 `astra-tts-s1.ckpt` 放到本仓库的 `weights/` 目录下，即可用配套的配置文件启动 GPT-SoVITS API：

```bash
cd GPT-SoVITS
python api_v2.py -a 127.0.0.1 -p 9880 -c ../configs/tts_infer_astra.yaml
```

如果习惯用 WebUI，把 `astra-tts-s1.ckpt` 复制到 GPT-SoVITS 存放 GPT 权重的目录，刷新列表后选中它，SoVITS 权重选 `s2Gv5turbo.pth` 即可。

## 3. 采样、配对与 DPO 训练

采样脚本 `rollout_funnel.py` 读取 JSONL 格式的数据清单，每条记录至少包含 `utt_id`、`speaker`、`text`、`ref_text`、`ref_audio` 和 `seed`。训练清单还会用到 `stratum`（类别分层）和 `f0_band`（参考说话人的音高区间），多音字条目需要附上 `readings` 字段。你可以参考 [`configs/manifest.example.jsonl`](../configs/manifest.example.jsonl) 的格式，把 `ref_audio` 改成实际的本地音频路径；参考音清洗与文本抽样去重逻辑分别在 `prepare_refs.py` 和 `prepare_manifests.py` 中。

准备好 `data/train.jsonl` 后，在仓库根目录依次执行以下命令，即可完成首轮采样、错题补采、ASR 打分、二次过滤、参考概率缓存和最终的 DPO 训练：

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

`cache` 阶段会用冻结的官方 S1 预先算出正负序列的对数概率；`train` 阶段只加载并更新 S1，因此单卡几十秒就能跑完。我们正式训练筛出的 553 对样本编号记录在 [`training/selected_pairs.csv`](../training/selected_pairs.csv)，若要完全复现当时的合成样本，需要先按 [NOTICE](../NOTICE.md) 中的说明获取原始语料。

## 4. 复核 SeedTTS 中文主榜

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
  --metrics paraformer wavlm --weights weights/astra-tts-s1.ckpt --output runs/seedtts-astra
python eval_benchmark.py compare --base runs/seedtts-official/metrics.jsonl \
  --candidate runs/seedtts-astra/metrics.jsonl --output runs/seedtts-compare
```

评测脚本会固定 8 步推理和每句的随机种子。如果显卡显存较小，可以把 `--synth-workers 3` 调小。关于全量主榜与加权口径的差异，请参见 [评测数据说明](../benchmarks/README.md)。
