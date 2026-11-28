"""Prepare a balanced, text-aligned AISHELL-3 reference pool from individual clips."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import warnings

from fetch_assets import ROOT, HF, fetch, get_json, hf_file

REPO = 'shenyunhang/AISHELL-3'
REV = 'e1af0fa23933585f1844b3c07b71006f86589bab'
BASE = ROOT / 'data/aishell3'
TRAIN_PER_GENDER = 20
DEV_PER_GENDER = 4
TOTAL_PER_GENDER = TRAIN_PER_GENDER + DEV_PER_GENDER


def contents():
    for file in ('README.md', 'spk-info.txt', 'train/content.txt', 'test/content.txt'):
        hf_file(REPO, REV, file, BASE / file, datasets=True)
    transcripts = {}
    for split in ('train', 'test'):
        for line in (BASE / split / 'content.txt').read_text(encoding='utf-8').splitlines():
            name, *words = line.split()
            text = ''.join(words[::2])
            if re.fullmatch(r'[\u3400-\u9fff]{12,50}', text):
                transcripts[(split, name)] = text + '。'
    return transcripts


def candidates(speaker, texts, limit):
    clips = []
    for split in ('train', 'test'):
        prefix = f'{split}/wav/{speaker}'
        try:
            entries = get_json(f'{HF}/api/datasets/{REPO}/tree/{REV}/{prefix}?limit=1000')
        except OSError:
            continue
        clips.extend(row for row in entries if 447_000 <= row['size'] <= 890_000
                     and (split, Path(row['path']).name) in texts)
    random.Random(speaker).shuffle(clips)
    out = []
    for row in clips[:limit]:
        path = BASE / 'raw' / Path(row['path']).name
        suffix = f'/datasets/{REPO}/resolve/{REV}/{row["path"]}'
        fetch(HF + suffix, path, row['size'], row['lfs']['oid'],
              mirrors=('https://huggingface.co' + suffix,))
        split = row['path'].split('/')[0]
        out.append({'speaker': speaker, 'source': row['path'], 'transcript': texts[(split, path.name)],
                    'audio': str(path), 'source_sha256': row['lfs']['oid']})
    return out


def download():
    texts = contents()
    text_speakers = {name[:7] for _, name in texts}
    groups = defaultdict(list)
    for line in (BASE / 'spk-info.txt').read_text(encoding='utf-8').splitlines():
        if line.startswith('SSB'):
            speaker, age, gender, accent = line.split()
            if age != 'A' and speaker in text_speakers:
                groups[gender].append((speaker, gender, accent))
    rng = random.Random(42)
    speakers = []
    for gender in ('female', 'male'):
        rng.shuffle(groups[gender])
        speakers.extend(groups[gender][:44])

    def get(item):
        speaker, gender, accent = item
        try:
            return [dict(row, gender=gender, accent=accent) for row in candidates(speaker, texts, 6)]
        except (OSError, RuntimeError) as error:
            print(f'{speaker}: {error}', flush=True)
            return []

    with ThreadPoolExecutor(12) as pool, (BASE / 'candidates.jsonl').open('w', encoding='utf-8') as stream:
        for rows in pool.map(get, speakers):
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)


def prepare():
    import librosa
    import numpy as np
    import pyloudnorm
    import soundfile as sf
    from eval_benchmark import f0sd

    selected = defaultdict(dict)
    out = ROOT / 'data/refs'
    out.mkdir(parents=True, exist_ok=True)
    for line in (BASE / 'candidates.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        speaker = row['speaker']
        group = selected[row['gender']]
        if len(group.get(speaker, [])) >= 2 or (len(group) >= TOTAL_PER_GENDER and speaker not in group):
            continue
        source_audio, rate = sf.read(row['audio'], dtype='float32', always_2d=True)
        if np.max(np.abs(source_audio)) >= .9999:
            continue
        audio = librosa.resample(source_audio.mean(axis=1), orig_sr=rate, target_sr=16000)
        intervals = librosa.effects.split(audio, top_db=32, frame_length=320, hop_length=80)
        if not len(intervals) or not 80000 <= intervals[-1, 1] - intervals[0, 0] + 1600 <= 152000:
            continue
        if len(intervals) > 1 and max(intervals[1:, 0] - intervals[:-1, 1]) > 14400:
            continue
        left, right = int(intervals[0, 0]), int(intervals[-1, 1])
        audio = np.pad(audio[left:right], (800, 800))
        meter = pyloudnorm.Meter(16000)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            audio = pyloudnorm.normalize.loudness(audio, meter.integrated_loudness(audio), -18)
        if not np.isfinite(audio).all() or np.max(np.abs(audio)) > .999:
            continue
        dest = out / Path(row['audio']).name
        sf.write(dest, audio, 16000, subtype='PCM_16')
        tone = f0sd(audio, 16000)
        if tone is None:
            dest.unlink()
            continue
        group.setdefault(speaker, []).append(dict(row, audio=str(dest), duration=len(audio)/16000, f0sd=tone))
    if any(len(selected[gender]) < TOTAL_PER_GENDER for gender in ('male', 'female')):
        counts = {gender: len(group) for gender, group in selected.items()}
        raise RuntimeError(f'Need {TOTAL_PER_GENDER} qualified speakers per gender, got {counts}')
    rows = []
    for group in selected.values():
        for n, clips in enumerate(group.values()):
            tones = [row['f0sd'] for row in clips]
            low, high = np.quantile(tones, [0.35, 0.85])
            for row in clips:
                rows.append(dict(row, partition='train' if n < TRAIN_PER_GENDER else 'dev',
                                 f0_band=[max(0.35, float(low)*.65), float(high)*1.55]))
    with (ROOT / 'data/reference_pool.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print({gender: len(group) for gender, group in selected.items()}, len(rows), 'clips')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['download', 'prepare'])
    {'download': download, 'prepare': prepare}[parser.parse_args().stage]()
