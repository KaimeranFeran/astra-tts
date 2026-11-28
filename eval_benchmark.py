"""Official SeedTTS zh inference and Paraformer/WavLM plus internal metrics."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import shutil
import string
from unittest.mock import patch

from common import ROOT, S1, file_hash, pipeline, quiet, rows, seed_manifest, utt_seed, write_rows

MODELS = ROOT / 'models'


def f0sd(audio, sample_rate):
    import numpy as np
    import parselmouth

    pitch = parselmouth.Sound(audio, sampling_frequency=sample_rate).to_pitch(
        time_step=.01, pitch_floor=65, pitch_ceiling=550)
    voiced = pitch.selected_array['frequency']
    voiced = voiced[voiced > 0]
    if len(voiced) < 12:
        return None
    return float(np.std(12 * np.log2(voiced / 100)))


def zh_normal(text):
    import zhconv
    return ''.join(ch for ch in zhconv.convert(text, 'zh-cn').lower() if ch.isalnum())


def distance(target, hypothesis):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(target, hypothesis)


def official_cer(text, transcription):
    from jiwer import compute_measures
    from zhon.hanzi import punctuation
    import zhconv

    drop = str.maketrans('', '', (punctuation + string.punctuation).replace("'", ''))
    text = text.translate(drop).replace('  ', ' ')
    transcription = zhconv.convert(transcription, 'zh-cn').translate(drop).replace('  ', ' ')
    result = compute_measures(' '.join(text), ' '.join(transcription))
    return float(result['wer'])


def asr(name, device):
    from funasr import AutoModel
    return AutoModel(model=str(MODELS / name), device=device, disable_update=True, disable_pbar=True)


def transcribe(model, audio, name):
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    options = dict(language='zh', use_itn=True) if name == 'sensevoice' else {}
    result = model.generate(input=str(audio), batch_size_s=300, **options)
    text = result[0]['text']
    return rich_transcription_postprocess(text) if name == 'sensevoice' else text


def campp(device):
    import torch
    model = asr('campp', device)

    @lru_cache(maxsize=2048)
    def embedding(audio):
        with torch.inference_mode():
            value = model.generate(input=audio)[0]['spk_embedding'].float().cpu()
        return torch.nn.functional.normalize(value).flatten()

    return embedding


def campp_sim(model, audio, reference):
    return float(model(str(reference)) @ model(str(audio)))


def wavlm(device):
    import sys
    import torch
    from s3prl.upstream.wavlm.expert import UpstreamExpert

    upstream = ROOT / 'seed-tts-eval/thirdparty/UniSpeech/downstreams/speaker_verification'
    sys.path.insert(0, str(upstream))
    from models.ecapa_tdnn import ECAPA_TDNN_SMALL

    with patch.object(torch.hub, 'load', wraps=lambda *_, **__: UpstreamExpert(str(MODELS / 'wavlm_large.pt'))):
        model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type='wavlm_large')
    checkpoint = torch.load(MODELS / 'wavlm_large_finetune.pth', map_location='cpu', weights_only=False, mmap=True)
    incompatible = model.load_state_dict(checkpoint['model'], strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith('feature_extract.')]
    if missing:
        raise ValueError(f'WavLM speaker head is missing parameters: {missing}')
    return model.to(device).eval()


def wavlm_embed(model, audio, device):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    sound, rate = sf.read(audio, dtype='float32', always_2d=True)
    waveform = torch.from_numpy(np.ascontiguousarray(sound[:, 0])).unsqueeze(0).to(device)
    if rate != 16000:
        waveform = torchaudio.functional.resample(waveform, rate, 16000)
    with torch.inference_mode():
        return torch.nn.functional.normalize(model(waveform)).flatten()


def adjusted_reference(path, output):
    import librosa
    import soundfile as sf

    info = sf.info(path)
    if 3 <= info.duration <= 10:
        return path
    if info.duration < 3:
        raise ValueError(f'SeedTTS reference shorter than three seconds: {path}')
    source = Path(path).resolve()
    ref_id = hashlib.sha256(str(source).encode('utf-8')).hexdigest()[:16]
    dest = output / 'refs_adjusted' / ref_id / source.name
    if not dest.exists():
        audio, rate = sf.read(path, always_2d=True)
        regions = librosa.effects.split(audio.mean(axis=1), top_db=36, frame_length=320, hop_length=80)
        start = max(0, int(regions[0, 0]) - int(.02 * rate))
        end = min(len(audio), int(regions[-1, 1]) + int(.02 * rate))
        if not 3 <= (end - start) / rate <= 10:
            raise ValueError(f'Cannot fit reference without cutting speech: {path}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dest, audio[start:end], rate, subtype='PCM_16')
        print(f'Reference boundary trim {Path(path).name}: {info.duration:.3f}s to {(end-start)/rate:.3f}s', flush=True)
    return str(dest)


def synthesize(records, output, weights, device, steps, workers=1):
    if workers < 1:
        raise ValueError('Synthesis workers must be positive')
    if len({row['utt_id'] for row in records}) != len(records):
        raise ValueError('Expected unique evaluation utterance IDs')
    output.mkdir(parents=True, exist_ok=True)
    wavdir = output / 'wavs'
    wavdir.mkdir(exist_ok=True)
    contract_path = output / 'run.json'
    contract = dict(s1_sha256=file_hash(weights), steps=steps, device=device, temperature=.7,
                    top_p=.85, top_k=1025, repetition_penalty=1.35, cfg_rate=0,
                    manifest_sha256=hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError(f'Existing run has different inputs: {output}')
    contract_path.write_text(json.dumps(contract, indent=2))
    targets = [row for row in records if not (wavdir / f'{row["utt_id"]}.wav').exists()]
    if not targets:
        return
    # The native backend's first two calls can differ from steady-state even with fixed seeds.
    # Replay the same manifest prefix in each fresh process, including on resume.
    warmup = records[:2]
    prefix_ids = {r['utt_id'] for r in warmup}
    pending_ids = {r['utt_id'] for r in targets}
    tail = [r for r in targets if r['utt_id'] not in prefix_ids]
    paths = dict.fromkeys(r['ref_audio'] for r in warmup + tail)
    references = {path: adjusted_reference(path, output) for path in paths}
    workers = min(workers, max(1, len(tail)))
    if workers == 1:
        synthesize_shard(warmup + tail, pending_ids, wavdir, references, weights, device, steps)
        return
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        futures = [pool.submit(synthesize_shard, warmup + tail[i::workers], pending_ids if i == 0 else pending_ids - prefix_ids,
                               wavdir, references, weights, device, steps) for i in range(workers)]
        for future in futures:
            future.result()


def synthesize_shard(targets, write_ids, wavdir, references, weights, device, steps):
    import numpy as np
    import soundfile as sf

    model = pipeline(device, weights)
    for index, row in enumerate(targets, 1):
        path = wavdir / f'{row["utt_id"]}.wav'
        ref_path = references[row['ref_audio']]
        with quiet():
            generated = model.run(dict(text=row['text'], prompt_text=row['ref_text'], ref_audio_path=ref_path,
                text_lang='all_zh', prompt_lang='all_zh', text_split_method='cut0', batch_size=1,
                seed=row['seed'], sample_steps=steps, cfg_rate=0., temperature=.70, top_p=.85,
                repetition_penalty=1.35, top_k=1025, parallel_infer=False, use_cuda_graph=False))
            sample_rate, audio = next(generated)
            generated.close()
        if sample_rate != 48000 or not np.isfinite(audio).all() or np.max(np.abs(audio.astype('float32'))) < 3:
            raise RuntimeError(f'Invalid v5turbo audio for {row["utt_id"]}: {sample_rate} Hz')
        if row['utt_id'] not in write_ids:
            continue
        tmp = path.with_suffix('.tmp.wav')
        sf.write(tmp, audio, sample_rate, subtype='PCM_16')
        tmp.replace(path)
        if index == 1 or index % 50 == 0:
            print(f'synthesized {index}/{len(targets)}', flush=True)


def score(records, output, device, selected):
    import gc
    import numpy as np
    import soundfile as sf
    import torch

    wavdir = output / 'wavs'
    paths = [wavdir / f'{row["utt_id"]}.wav' for row in records]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError('Missing synthesized audio')
    result = [dict(row, wav=str(path)) for row, path in zip(records, paths)]
    for row in result:
        audio, sr = sf.read(row['wav'], dtype='float32')
        row['speed'] = len(zh_normal(row['text'])) / (len(audio) / sr)
        row['f0sd'] = f0sd(audio, sr)
    for name in selected:
        cache = output / f'{name}.jsonl'
        done = {row['utt_id']: row for row in rows(cache)} if cache.exists() else {}
        pending = [row for row in result if row['utt_id'] not in done]
        if pending:
            model = asr(name, device) if name in ('paraformer', 'sensevoice') else (
                campp(device) if name == 'campp' else wavlm(device))
            ref_embeddings = {}
            with cache.open('a', encoding='utf-8') as stream:
                for row in pending:
                    audio, reference = row['wav'], row['ref_audio']
                    values = {'utt_id': row['utt_id']}
                    with quiet():
                        if name in ('paraformer', 'sensevoice'):
                            hypothesis = transcribe(model, audio, name)
                            truth, normalized = zh_normal(row['text']), zh_normal(hypothesis)
                            cer = official_cer(row['text'], hypothesis) if name == 'paraformer' else distance(truth, normalized)/len(truth)
                            values.update({name + '_text': hypothesis, name + '_cer': cer})
                        elif name == 'campp':
                            values['campp_sim'] = campp_sim(model, audio, reference)
                        else:
                            if reference not in ref_embeddings:
                                ref_embeddings[reference] = wavlm_embed(model, reference, device).cpu()
                            embedding = wavlm_embed(model, audio, device).cpu()
                            values['wavlm_sim'] = float(embedding @ ref_embeddings[reference])
                    print(json.dumps(values, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
                    done[row['utt_id']] = values
            del model
            gc.collect()
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
        for row in result:
            row.update(done[row['utt_id']])
    write_rows(output / 'metrics.jsonl', result)
    report = {'count': len(result)}
    for metric in ['paraformer_cer', 'sensevoice_cer', 'wavlm_sim', 'campp_sim', 'speed', 'f0sd']:
        values = [row[metric] for row in result if row.get(metric) is not None]
        if values:
            report[metric] = dict(mean=float(np.mean(values)), p90=float(np.quantile(values, .90)), count=len(values))
            if metric.endswith('_cer'):
                report[metric]['over_50pct'] = sum(x > .5 for x in values)
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def compare(base, candidate, output, listening):
    import numpy as np

    base = {row['utt_id']: row for row in rows(base)}
    candidate = {row['utt_id']: row for row in rows(candidate)}
    if base.keys() != candidate.keys():
        raise ValueError('Baseline and candidate must cover the same utterances')
    pairs = [(a, candidate[a['utt_id']]) for a in base.values()]
    for a, b in pairs:
        for key in ('text', 'speaker', 'ref_audio', 'seed'):
            if a[key] != b[key]:
                raise ValueError(f'Mismatch for {a["utt_id"]} in {key}')
    report = dict(count=len(pairs))
    for asr_name in ['paraformer', 'sensevoice']:
        key = asr_name + '_cer'
        if key not in pairs[0][0] or key not in pairs[0][1]:
            continue
        a = np.asarray([i[key] for i, _ in pairs])
        b = np.asarray([j[key] for _, j in pairs])
        report[asr_name] = dict(base_cer=float(a.mean()), candidate_cer=float(b.mean()),
            improvement_pp=float((a.mean() - b.mean()) * 100), p90_base=float(np.quantile(a, .9)),
            p90_candidate=float(np.quantile(b, .9)), wrong_to_correct=int(np.sum((a > 0) & (b == 0))),
            correct_to_wrong=int(np.sum((a == 0) & (b > 0))),
            base_over_half=int(np.sum(a > .5)), candidate_over_half=int(np.sum(b > .5)))
    for key in ('campp_sim', 'wavlm_sim', 'speed', 'f0sd'):
        values = [(a[key], b[key], a['speaker']) for a, b in pairs if a.get(key) is not None and b.get(key) is not None]
        if values:
            speakers = defaultdict(list)
            for a, b, spk in values:
                speakers[spk].append(b - a)
            report[key] = dict(base=float(np.mean([a for a, _, _ in values])),
                candidate=float(np.mean([b for _, b, _ in values])),
                delta_by_speaker={spk: float(np.mean(vals)) for spk, vals in sorted(speakers.items())})
    output.mkdir(parents=True, exist_ok=True)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if listening:
        key = 'paraformer_cer' if 'paraformer' in report else 'sensevoice_cer'
        improved = [pair for pair in pairs if pair[0][key] > 0 and pair[1][key] == 0]
        everyday = [pair for pair in pairs if pair[0][key] == 0]
        rng = random.Random(42)
        rng.shuffle(improved)
        rng.shuffle(everyday)
        picks = improved[:10] + everyday[:min(10, 20-min(10, len(improved)))]
        rng.shuffle(picks)
        mapping, descriptions = [], []
        directory = output / 'blind_listening'
        directory.mkdir(exist_ok=True)
        for i, (base_row, cand_row) in enumerate(picks, 1):
            indices = ['A', 'B']
            rng.shuffle(indices)
            for label, row in zip(indices, (base_row, cand_row)):
                shutil.copyfile(row['wav'], directory / f'{i:02d}_{label}.wav')
            descriptions.append(f'{i:02d} {base_row["text"]}')
            mapping.append(dict(index=i, base=indices[0], candidate=indices[1], utt_id=base_row['utt_id']))
        (directory / 'texts.txt').write_text('\n'.join(descriptions) + '\n', encoding='utf-8')
        write_rows(output / 'blind_key.jsonl', mapping)
    return report


def rank_dev(baseline, candidates, output):
    table = []
    for label, path in candidates:
        report = compare(baseline, path, output / label, False)
        if report['count'] != 200:
            raise ValueError(f'{label}: expected exactly 200 evaluation rows')
        cer, timbre = report['sensevoice'], report['campp_sim']
        speed, tone = report['speed'], report['f0sd']
        speed_shift = speed['candidate'] / speed['base'] - 1
        eligible = (cer['improvement_pp'] > 0 and timbre['candidate'] - timbre['base'] > -.01
                    and abs(speed_shift) <= .05 and tone['candidate'] >= tone['base'])
        table.append(dict(group=label, eligible=eligible, cer=cer['candidate_cer'],
                          improved=cer['wrong_to_correct'], regressed=cer['correct_to_wrong'],
                          campp_sim=timbre['candidate'], speed_shift=speed_shift))
    table.sort(key=lambda item: (not item['eligible'], item['cer'], item['regressed'], -item['campp_sim']))
    report = {'winner': table[0]['group'] if table[0]['eligible'] else None, 'candidates': table}
    (output / 'ranking.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    cli = sub.add_parser('run')
    cli.add_argument('--manifest', required=True, type=Path)
    cli.add_argument('--weights', type=Path, default=S1)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--steps', type=int, choices=(4, 8), default=4)
    cli.add_argument('--limit', type=int)
    cli.add_argument('--seed-base', type=int, default=42)
    cli.add_argument('--stage', choices=['all', 'synthesize', 'score'], default='all')
    cli.add_argument('--synth-workers', type=int, default=1, help='Independent per-utterance synthesis processes on this device')
    cli.add_argument('--metrics', nargs='+', choices=('paraformer', 'sensevoice', 'campp', 'wavlm'),
                     default=['paraformer', 'sensevoice', 'campp', 'wavlm'])
    cli = sub.add_parser('compare')
    cli.add_argument('--base', required=True, type=Path)
    cli.add_argument('--candidate', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--blind', action='store_true')
    cli = sub.add_parser('rank-dev')
    cli.add_argument('--base', required=True, type=Path)
    cli.add_argument('--candidate', nargs=2, action='append', required=True, metavar=('LABEL', 'METRICS'))
    cli.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'compare':
        print(json.dumps(compare(args.base, args.candidate, args.output, args.blind), indent=2))
    elif args.command == 'rank-dev':
        report = rank_dev(args.base, args.candidate, args.output)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report['winner'] else 3)
    else:
        output = args.output.resolve()
        records = (seed_manifest(args.manifest) if args.manifest.suffix == '.lst' else rows(args.manifest))[:args.limit]
        if not records:
            raise ValueError('Empty evaluation set')
        if args.seed_base != 42:
            for row in records:
                row['seed'] = utt_seed(row['speaker'], row['utt_id'], args.seed_base)
        if args.stage != 'score':
            synthesize(records, output, args.weights.resolve(), args.device, args.steps, args.synth_workers)
        if args.stage != 'synthesize':
            print(json.dumps(score(records, output, args.device, args.metrics), indent=2))
