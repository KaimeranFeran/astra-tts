"""Reproducible frozen S1 semantic rollouts with separate waveform and scoring stages."""
import argparse
from itertools import groupby
from pathlib import Path
import re
import time

from common import S1, pipeline, quiet, rows, seed_manifest, utt_seed, write_rows

SAMPLING = dict(temperature=.70, top_p=.85, repetition_penalty=1.35)
MAX_TOKENS = 1500


NEUTRAL_WORDS = {'获得', '值得', '关系', '商量', '答应', '头发', '脑袋', '难得', '觉得'}


def reading_match(item, text):
    from text.chinese2 import pinyin_to_symbol_map

    word, reading, actual = item['word'], item['reading'], item['actual']
    if word in {'同行', '教会'}:
        return True, 'ambiguous_context'
    if word == '何处' and text[item['index']:].startswith('处置'):
        reading = 'chu3'
    if word == '生长在':
        reading = 'zhang3'
    if reading[:-1] not in pinyin_to_symbol_map:
        return False, 'unmapped_reading'
    onset, rime = pinyin_to_symbol_map[reading[:-1]].split()
    tones = {reading[-1]}
    if reading.endswith('3'):
        tones.add('2')
    if word in NEUTRAL_WORDS:
        tones.add('5')
    return any(actual == [onset, rime + tone] for tone in tones), 'compared'


def review_audit(entry, text):
    for reading in entry['readings']:
        reading['matches'], reading['status'] = reading_match(reading, text)
    entry['frontend_error'] = any(not reading['matches'] for reading in entry['readings'])
    return entry


def diagnose(text, normalized, phonemes, per_char, readings):
    positions = [i for i, character in enumerate(normalized) if '\u3400' <= character <= '\u9fff']
    offsets = [0]
    for count in per_char:
        offsets.append(offsets[-1] + count)
    audits = []
    for item in readings:
        character = item['character']
        order = len(re.findall(r'[\u3400-\u9fff]', text[:item['index']]))
        if order >= len(positions) or normalized[positions[order]] != character:
            audits.append(dict(item, actual=[]))
            continue
        index = positions[order]
        actual = phonemes[offsets[index]:offsets[index+1]]
        audits.append(dict(item, actual=actual))
    return review_audit(dict(phonemes=phonemes, norm_text=normalized, readings=audits), text)


def frontend(model, row):
    import torch
    from text import cleaned_text_to_sequence
    from text.cleaner import clean_text
    from TTS_infer_pack.text_segmentation_method import splits

    text = row['text']
    reference = row['ref_text'].strip()
    if reference[-1] not in splits:
        reference += '。'
    pre = model.text_preprocessor
    with quiet():
        if model.prompt_cache['ref_audio_path'] != row['ref_audio']:
            model.set_ref_audio(row['ref_audio'])
        cache = model.prompt_cache
        if cache.get('prompt_text') != reference:
            ref_phones, ref_bert, norm = pre.segment_and_extract_feature_for_text(reference, 'all_zh', 'v5turbo')
            cache.update(phones=ref_phones, bert_features=ref_bert, prompt_text=reference, norm_text=norm)
        target = pre.preprocess(text, 'all_zh', 'cut0', 'v5turbo')
        if len(target) != 1:
            raise ValueError(f'{row["utt_id"]}: expected one target sequence, found {len(target)}')
        segment = target[0]
        phonemes, per_char, normalized = clean_text(segment['norm_text'], 'zh', 'v5turbo')
    target_phones = segment['phones']
    if target_phones != cleaned_text_to_sequence(phonemes, 'v5turbo'):
        raise ValueError(f'{row["utt_id"]}: G2PW audit does not match synthesized phonemes')
    expected = row['readings'] if row.get('stratum') == 'polyphone' else []
    features = dict(phones=torch.tensor(cache['phones'] + target_phones),
        bert=torch.cat([cache['bert_features'], segment['bert_features']], dim=1).cpu(),
        prefix=cache['prompt_semantic'].long().cpu().clone(), target_phones=torch.tensor(target_phones))
    return features, diagnose(text, normalized, phonemes, per_char, expected)


def audit(rows_in, output):
    from text.cleaner import clean_text
    from TTS_infer_pack.TextPreprocessor import TextPreprocessor

    out = output / 'audit'
    out.mkdir(parents=True, exist_ok=True)
    pre = TextPreprocessor(None, None, 'cpu')
    faults = 0
    for row in rows_in:
        identifier = row['utt_id']
        destination = out / f'{identifier}.jsonl'
        if destination.exists():
            entry = review_audit(rows(destination)[0], row['text'])
            faults += int(entry['frontend_error'])
            write_rows(destination, [entry])
            continue
        with quiet():
            text, = pre.pre_seg_text(pre.replace_consecutive_punctuation(row['text']), 'all_zh', 'cut0')
            phonemes, counts, normalized = clean_text(text, 'zh', 'v5turbo')
        expected = row['readings'] if row.get('stratum') == 'polyphone' else []
        entry = diagnose(row['text'], normalized, phonemes, counts, expected)
        write_rows(destination, [dict(utt_id=identifier, **entry)])
        faults += int(entry['frontend_error'])
    return dict(manifest_rows=len(rows_in), frontend_errors=faults)


def longest_run(tokens):
    return max((sum(1 for _ in group) for _, group in groupby(tokens)), default=0)


def sample_batch(model, items, seeds, limit):
    import torch
    from torch.nn import functional as F
    from AR.models.utils import logits_to_probs

    with torch.no_grad():
        device = next(model.parameters()).device
        dtype = model.bert_proj.weight.dtype
        full = [item['prefix'].to(device) for item in items]
        token_count = max(item.numel() for item in full)
        text_count = max(item['phones'].numel() for item in items)
        gens = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
        text_features, prefix, previous, padding = [], [], [], []
        for item, prefix_tokens in zip(items, full):
            phone = item['phones'].unsqueeze(0).to(device)
            bert = item['bert'].T.unsqueeze(0).to(device=device, dtype=dtype)
            encoded = model.ar_text_position(model.ar_text_embedding(phone) + model.bert_proj(bert))
            left = text_count - encoded.size(1)
            text_features.append(F.pad(encoded, (0, 0, left, 0)))
            embedded = model.ar_audio_position(model.ar_audio_embedding(prefix_tokens.unsqueeze(0)))
            prefix_left = token_count - prefix_tokens.numel()
            prefix.append(F.pad(embedded, (0, 0, prefix_left, 0)))
            previous.append(torch.cat([prefix_tokens[:1].expand(prefix_left), prefix_tokens]))
            padding.append(torch.cat([torch.arange(text_count, device=device) < left,
                                      torch.arange(token_count, device=device) < prefix_left]))
        x = torch.cat([torch.cat(text_features), torch.cat(prefix)], dim=1)
        key_pad = torch.stack(padding)
        length = text_count + token_count
        causal = torch.zeros(length, length, device=device, dtype=torch.bool)
        causal[:text_count, text_count:] = True
        causal[text_count:, text_count:] = torch.ones(token_count, token_count, device=device,
                                                     dtype=torch.bool).triu(1)
        mask = causal[None, None] | key_pad[:, None, None, :]
        hidden, keys, values = model.t2s_transformer.process_prompt(x, mask)
        audio_pos = model.ar_audio_position
        # Only the prefix was embedded above. Ensure position storage covers the limit.
        audio_pos.extend_pe(torch.empty(1, token_count + limit + 1, model.model_dim, device=device, dtype=dtype))
        positions = torch.tensor([tokens.numel() for tokens in full], device=device)
        history = torch.stack(previous)
        generated = []
        alive = torch.ones(len(items), dtype=torch.bool, device=device)
        for step in range(limit):
            logits = model.ar_predict_layer(hidden[:, -1]).clone()
            if step < 11:
                logits = logits[:, :model.EOS]
            probs = logits_to_probs(logits, history, **SAMPLING)
            noise = torch.stack([torch.empty_like(probs[0]).exponential_(1, generator=g) for g in gens])
            token = (probs / noise).argmax(dim=-1)
            ended = (token == model.EOS) | (logits.argmax(dim=-1) == model.EOS)
            alive = alive & ~ended
            generated.append(torch.where(alive, token, model.EOS))
            if not bool(alive.any()):
                break
            token = torch.where(alive, token, 0)
            history = torch.cat([history, token[:, None]], dim=1)
            embedded = model.ar_audio_embedding(token[:, None])
            position = audio_pos.pe[0, positions + step].unsqueeze(1)
            x = embedded * audio_pos.x_scale + audio_pos.alpha * position
            key_pad = F.pad(key_pad, (0, 1), value=False)
            hidden, keys, values = model.t2s_transformer.decode_next_token(x, keys, values, key_pad[:, None, None, :])
        sequences = torch.stack(generated, dim=1).tolist()
    return [(seq[:seq.index(model.EOS)], True) if model.EOS in seq else (seq, False) for seq in sequences]


def sample(rows_in, output, args):
    import torch
    from train_s1_dpo import atomic_save, load_model

    diag_dir = output / 'features'
    diag_dir.mkdir(parents=True, exist_ok=True)
    features_dir = args.feature_cache.resolve() if args.feature_cache else diag_dir
    features_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output / 'candidates'
    raw_dir.mkdir(exist_ok=True)
    repeat = range(1, args.retry_count + 1) if args.round == 'retry' else range(1)
    model = None
    by_reference = sorted(rows_in, key=lambda row: (row['ref_audio'], len(row['text'])))
    pending = []
    audits = []
    from eval_benchmark import adjusted_reference
    for row in by_reference:
        file = features_dir / f'{row["utt_id"]}.pt'
        audit = features_dir / f'{row["utt_id"]}.jsonl'
        if args.frontend_audit:
            prior = args.frontend_audit / f'{row["utt_id"]}.jsonl'
            if prior.is_file():
                diagnosis = review_audit(rows(prior)[0], row['text'])
                if diagnosis['frontend_error']:
                    meta = dict(row, **diagnosis)
                    write_rows(diag_dir / audit.name, [meta])
                    audits.append(meta)
                    continue
        if file.exists() and audit.exists():
            meta = rows(audit)[0]
        else:
            if model is None:
                model = pipeline(args.device, phase='frontend')
            ref = adjusted_reference(row['ref_audio'], output)
            feat, diagnosis = frontend(model, dict(row, ref_audio=ref))
            atomic_save(feat, file)
            meta = dict(row, features=str(file), **diagnosis)
            write_rows(audit, [meta])
        if features_dir != diag_dir:
            write_rows(diag_dir / audit.name, [meta])
        audits.append(meta)
        if meta['frontend_error']:
            continue
        for k in repeat:
            dest = raw_dir / f'{row["utt_id"]}_{k}.jsonl'
            if not dest.exists():
                pending.append((meta, k, dest))
    summary = {'manifest_rows': len(rows_in), 'frontend_errors': sum(r['frontend_error'] for r in audits),
               'new_candidates': len(pending)}
    if not pending:
        return summary
    if model is None:
        native, _ = load_model(S1, args.device)
        decoder = native.model
        if args.device.startswith('cuda'):
            decoder.half()
    else:
        decoder = model.t2s_model.model
        del model
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
    pending.sort(key=lambda job: len(job[0]['text']))
    for offset in range(0, len(pending), args.batch):
        batch = pending[offset:offset + args.batch]
        paths = [row['features'] for row, _, _ in batch]
        features = {path: torch.load(path, map_location='cpu', weights_only=True) for path in dict.fromkeys(paths)}
        inputs = [features[path] for path in paths]
        seeds = [row['seed'] if k == 0 else utt_seed(row['speaker'], f'{row["utt_id"]}_retry{k}') for row, k, _ in batch]
        sequences = sample_batch(decoder, inputs, seeds, args.max_tokens)
        for (row, k, path), seed, (tokens, eos) in zip(batch, seeds, sequences):
            count = len(row.get('normalized', '')) or len(row['text'])
            ratio = len(tokens)/count
            run = longest_run(tokens)
            write_rows(path, [dict(row, candidate=k, candidate_seed=seed, tokens=tokens, eos=eos,
                                   token_per_char=ratio, longest_run=run,
                                   extreme=ratio < 1.8 or ratio > 12 or run >= 15)])
        if offset % 25 == 0:
            print(f'{offset + len(batch)}/{len(pending)} sampled', flush=True)
    return summary


def candidate_rows(output, keys=None):
    raw = sorted((output / 'candidates').glob('*.jsonl'))
    for filename in raw:
        if keys is not None and filename.stem.rpartition('_')[0] not in keys:
            continue
        yield rows(filename)[0]


def render(output, records, args):
    import numpy as np
    import soundfile as sf
    import torch
    from eval_benchmark import adjusted_reference
    from TTS_infer_pack.TTS import set_seed

    out = output / f'wavs_{args.steps}'
    out.mkdir(parents=True, exist_ok=True)
    pending = []
    for row in sorted(records, key=lambda row: row['ref_audio']):
        path = out / f'{row["utt_id"]}_{row["candidate"]}.wav'
        if row['tokens'] and not path.exists():
            pending.append((row, path))
    if pending:
        model = pipeline(args.device, phase='render')
    last_features = None
    for row, path in pending:
        ref = adjusted_reference(row['ref_audio'], output)
        if row['features'] != last_features:
            raw = torch.load(row['features'], map_location='cpu', weights_only=True)
            target_phones = raw['target_phones']
            count = raw['phones'].numel() - target_phones.numel()
            ref_phones = raw['phones'][:count].tolist()
            phones = target_phones.to(args.device)[None]
            last_features = row['features']
        with quiet(), torch.inference_mode():
            set_seed(row['candidate_seed'])
            if model.prompt_cache['ref_audio_path'] != ref:
                model.set_ref_audio(ref)
            model.prompt_cache['phones'] = ref_phones
            tokens = torch.tensor(row['tokens'], device=args.device)[None, None]
            sound = model.using_vocoder_synthesis(tokens, phones, sample_steps=args.steps, cfg_rate=0.)
        sound = sound.float().cpu().numpy()
        if not np.isfinite(sound).all() or not len(sound):
            raise RuntimeError(f'Bad rollout waveform {path}')
        peak = np.max(np.abs(sound))
        if peak > 1:
            sound /= peak
        tmp = path.with_suffix('.tmp.wav')
        sf.write(tmp, sound, 48000, subtype='PCM_16')
        tmp.replace(path)
    return {'waveforms': len(pending)}


def score(output, records, args):
    import soundfile as sf
    from pypinyin import Style, lazy_pinyin
    from eval_benchmark import asr, campp, campp_sim, distance, f0sd, transcribe, zh_normal

    score_dir = output / f'scores_{args.steps}'
    score_dir.mkdir(exist_ok=True)
    todo = []
    for row in records:
        stem = f'{row["utt_id"]}_{row["candidate"]}'
        path = score_dir / f'{stem}.jsonl'
        audio = output / f'wavs_{args.steps}' / f'{stem}.wav'
        if path.exists():
            previous = rows(path)[0]
            if not args.all_metrics or previous.get('all_metrics'):
                continue
        if audio.exists():
            todo.append((row, path, audio))
    if todo:
        voice = asr('sensevoice', args.device)
    speaker = None
    for row, path, audio in todo:
        with quiet():
            heard = transcribe(voice, audio, 'sensevoice')
        text, hypo = zh_normal(row['text']), zh_normal(heard)
        errors = distance(text, hypo)
        pinyin_errors = distance(lazy_pinyin(text, style=Style.TONE3), lazy_pinyin(hypo, style=Style.TONE3))
        len_diff = abs(len(text)-len(hypo))
        duration = sf.info(audio).duration
        speed = len(text) / duration
        sim = tone = None
        positive_inputs = (row['candidate'] and row['eos'] and not row['extreme'] and pinyin_errors == 0
                           and len_diff == 0 and 3.3 <= speed <= 4.8)
        if args.all_metrics or positive_inputs:
            if speaker is None:
                speaker = campp(args.device)
            with quiet():
                sim = campp_sim(speaker, audio, row['ref_audio'])
            if args.all_metrics or sim >= .72:
                wave, sr = sf.read(audio, dtype='float32')
                tone = f0sd(wave, sr)
        write_rows(path, [dict(row, wav=str(audio), transcription=heard, errors=errors,
            cer=errors/len(text), len_diff=len_diff, pinyin_cer=pinyin_errors/len(text),
            sim=sim, speed=speed, duration_s=duration, f0sd=tone, all_metrics=args.all_metrics)])
    return {'new_scores': len(todo)}


if __name__ == '__main__':
    import json
    from common import use_upstream
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['sample', 'render', 'score', 'audit'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, choices=(4, 8), default=8)
    parser.add_argument('--round', choices=['initial', 'retry'], default='initial')
    parser.add_argument('--retry-count', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--feature-cache', type=lambda p: Path(p).resolve())
    parser.add_argument('--frontend-audit', type=lambda p: Path(p).resolve())
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--all-metrics', action='store_true')
    parser.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    args = parser.parse_args()
    start = time.monotonic()
    output = args.output.resolve()
    manifest = seed_manifest(args.manifest) if args.manifest.suffix == '.lst' else rows(args.manifest)
    subset = sorted(manifest[:args.limit], key=lambda row: len(row['text']))[args.shard::args.shards]
    use_upstream()
    if args.action == 'sample':
        result = sample(subset, output, args)
    elif args.action == 'audit':
        result = audit(subset, output)
    else:
        selected = {row['utt_id'] for row in subset}
        records = list(candidate_rows(output, selected))
        result = {'render': render, 'score': score}[args.action](output, records, args)
    print(json.dumps(dict(result, elapsed_s=time.monotonic()-start)), flush=True)
