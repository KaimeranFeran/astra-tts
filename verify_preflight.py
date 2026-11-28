"""Check cloud manifests and exercise pretraining inputs using CPU smoke artifacts."""
from collections import Counter
from pathlib import Path
import tempfile
import wave

from common import ROOT, S1, rows, seed_manifest, utt_seed, write_rows
from prepare_manifests import Dedup, QUOTAS, canonical


def data_check():
    data = ROOT / 'data'
    seed = ROOT / 'seedtts_data/zh'
    index = Dedup()
    seed_counts = []
    seed_audio = set()
    for name in ['meta.lst', 'hardcase.lst']:
        metadata = seed_manifest(seed / name)
        seed_counts.append(len(metadata))
        for item in metadata:
            seed_audio.add(Path(item['ref_audio']))
            index.add(canonical(item['text']))
            index.add(canonical(item['ref_text']))
    assert seed_counts == [2020, 400] and len(seed_audio) == 1010
    assert all(path.is_file() for path in seed_audio)
    speaker_set = Counter()
    reference_rows = rows(data / 'reference_pool.jsonl')
    references = {row['audio']: row for row in reference_rows}
    for audio, row in references.items():
        with wave.open(audio, 'rb') as stream:
            assert stream.getframerate() == 16000 and stream.getnchannels() == 1
            assert 5 <= stream.getnframes() / stream.getframerate() <= 9.5
        index.add(canonical(row['transcript']))
    assigned = {row['speaker']: (row['partition'], row['gender']) for row in reference_rows}
    speaker_set.update(assigned.values())
    assert speaker_set == {('train', 'male'): 20, ('train', 'female'): 20,
                           ('dev', 'male'): 4, ('dev', 'female'): 4}
    for split, name in [('dev', 'dev_fast200'), ('pilot', 'pilot_400'), ('train', 'dpo_prompts_8k')]:
        items = rows(data / f'{name}.jsonl')
        assert Counter(item['stratum'] for item in items) == QUOTAS[split]
        assert len(set(item['utt_id'] for item in items)) == len(items)
        for item in items:
            text = canonical(item['text'])
            assert not index.collides(text)
            index.add(text)
            ref = references[item['ref_audio']]
            assert ref['partition'] == ('dev' if split == 'dev' else 'train')
            assert ref['transcript'] == item['ref_text'] and ref['speaker'] == item['speaker']
            assert utt_seed(item['speaker'], item['utt_id']) == item['seed']
            if item['stratum'] == 'long':
                assert 40 <= len(text) <= 70
            if item['stratum'] == 'polyphone':
                assert item['readings']
    print('data preflight PASS, 8600 prompts, 48 speakers, 1010 SeedTTS references', flush=True)


def actual_inputs_check():
    import torch
    from eval_benchmark import compare
    from build_dpo_pairs import selected
    from rollout_funnel import sample_batch
    from train_s1_dpo import cache, load_model, logits_and_targets

    smoke = ROOT / 'runs/rollout_smoke_cpu'
    candidates = [rows(path)[0] for path in sorted((smoke / 'candidates').glob('*_0.jsonl'))]
    candidates.sort(key=lambda row: len(row['text']))
    assert len(candidates) == 2
    inputs = [torch.load(row['features'], map_location='cpu', weights_only=True) for row in candidates]
    model, _ = load_model(S1, 'cpu')
    seeds = [row['candidate_seed'] for row in candidates]
    codes = sample_batch(model.model, inputs, seeds, 1500)
    assert codes == [(row['tokens'], row['eos']) for row in candidates]
    with torch.no_grad():
        decoder = model.model
        original = inputs[0]
        phones = original['phones'][None]
        bert = original['bert'].T[None]
        prefix = original['prefix'][None]
        text = decoder.ar_text_position(decoder.ar_text_embedding(phones) + decoder.bert_proj(bert))
        audio = decoder.ar_audio_position(decoder.ar_audio_embedding(prefix))
        width = phones.numel() + prefix.numel()
        attention = torch.zeros(width, width, dtype=torch.bool)
        offset = phones.numel()
        attention[:offset, offset:] = True
        attention[offset:, offset:] = torch.ones(prefix.numel(), prefix.numel(), dtype=torch.bool).triu(1)
        h, _, _ = decoder.t2s_transformer.process_prompt(torch.cat([text, audio], dim=1), attention[None, None])
        native = decoder.ar_predict_layer(h[:, -1])
        logits, _, mask = logits_and_targets(model, [dict(original, target=torch.tensor(codes[0][0]))])
        delta = float((logits[mask][0] - native[0]).abs().max())
        assert delta < 1e-3, delta
    del model
    print(f'Fixed-seed S1 rerun and native prefill likelihood PASS (max logits delta {delta:.6g})', flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp)
        example = candidates[0]
        ideal = example['tokens']
        probe = ideal[:]
        probe[len(probe)//2] = (probe[len(probe)//2] + 11) % 1024
        common = dict(wav='test.wav', eos=True, extreme=False, len_diff=0, pinyin_cer=0., f0_band=[1., 5.])
        rejected = dict(common, tokens=probe, candidate=0, cer=.2, errors=4)
        passed = dict(common, tokens=ideal, candidate=1, sim=.85, speed=4.0, f0sd=3.0)
        overly_slow = dict(passed, candidate=2, speed=2.0, sim=None, f0sd=None)
        assert selected({0: rejected, 1: passed, 2: overly_slow}) == (passed, rejected)
        pair_path = path / 'mock_preference.jsonl'
        write_rows(pair_path, [dict(utt_id='mock', features=example['features'], chosen=ideal, rejected=probe)])
        stored = path / 'mock_cache.pt'
        cache(pair_path, stored, 'cpu', 12000)
        candidate = torch.load(stored, map_location='cpu', weights_only=True)['pairs'][0]
        assert candidate['input']['bert'].dtype == torch.bfloat16 and candidate['ref'].isfinite().all()
        metrics = ROOT / 'runs/seed_smoke_cpu/metrics.jsonl'
        result = compare(metrics, metrics, path / 'comparison', False)
        assert result['count'] == 1 and result['paraformer']['improvement_pp'] == 0
    print('mock pair reference cache and SeedTTS paired report PASS', flush=True)


if __name__ == '__main__':
    data_check()
    actual_inputs_check()
