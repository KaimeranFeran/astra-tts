"""Filter a scored rollout to reproduce the Astra S1 preference criterion."""
import argparse
from pathlib import Path

from common import rows, write_rows


def select(pairs_path, scores_dir, output, audit, expected):
    selected = []
    records = []
    seen = set()
    for pair in rows(pairs_path):
        uid = pair['utt_id']
        if uid in seen:
            raise ValueError(f'Duplicate target in pair manifest: {uid}')
        seen.add(uid)
        score_path = scores_dir / (Path(pair['rejected_wav']).stem + '.jsonl')
        negative, = rows(score_path)
        if negative['utt_id'] != uid or negative['tokens'] != pair['rejected']:
            raise ValueError(f'Rejected audio and score do not match for {uid}')
        pinyin_cer = negative['pinyin_cer']
        len_diff = negative['len_diff']
        keep = pinyin_cer > 0 or len_diff >= 1
        records.append(dict(utt_id=uid, keep=keep, pinyin_cer=pinyin_cer,
                            len_diff=len_diff, stratum=pair.get('stratum')))
        if keep:
            selected.append(pair)
    if not selected or (expected is not None and len(selected) != expected):
        raise ValueError(f'Kept {len(selected)} of {len(records)} pairs, expected {expected or "at least one"}')
    if audit.resolve() == output.resolve():
        raise ValueError('Output and audit must be different files')
    write_rows(output, selected)
    write_rows(audit, records)
    print(f'Kept {len(selected)} of {len(records)} preference pairs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--expected', type=int)
    args = p.parse_args()
    select(args.pairs, args.scores, args.output, args.audit, args.expected)
