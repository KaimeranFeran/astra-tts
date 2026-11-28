"""Two-stage selection of scored S1 rollouts for DPO."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from common import rows, write_rows


def bad(row):
    return row['cer'] > .08 or row['errors'] >= 2 or row['len_diff'] >= 2


def usable(row):
    return row['eos'] and bool(row['tokens']) and bool(row.get('wav'))


def positive_checks(row):
    low, high = row['f0_band']
    tone = row.get('f0sd')
    return {
        'eos_and_wav': usable(row),
        'pinyin': row['pinyin_cer'] == 0,
        'length': row['len_diff'] == 0,
        'campp': row.get('sim') is not None and row['sim'] >= .72,
        'speed': 3.3 <= row['speed'] <= 4.8,
        'f0': tone is not None and low <= tone <= high,
        'extreme': not row['extreme'],
    }


def positive(row):
    return all(positive_checks(row).values())


def read_scores(folder):
    data = defaultdict(dict)
    for path in sorted(folder.glob('*.jsonl')):
        record = rows(path)[0]
        data[record['utt_id']][record['candidate']] = record
    return data


def selected(group):
    initial = group.get(0)
    if not initial or not bad(initial):
        return None
    rejected = initial
    if not usable(initial):
        hard = [row for index, row in group.items() if index and usable(row) and bad(row)]
        if not hard:
            return None
        rejected = max(hard, key=lambda row: (row['extreme'], row['errors'], row['cer'], -row['candidate']))
    good = [row for index, row in group.items() if index and positive(row)
            and tuple(row['tokens']) != tuple(rejected['tokens'])]
    if not good:
        return None
    winner = max(good, key=lambda row: (row['f0sd'], row['sim'], -row['candidate']))
    return winner, rejected


def build(output, steps, mode, elapsed=None, retry_count=4):
    reports = read_scores(output / f'scores_{steps}')
    diagnoses = [rows(path)[0] for path in (output / 'features').glob('*.jsonl')]
    total = Counter()
    strata = defaultdict(Counter)
    choices = {}
    retries = []
    for row in sorted(diagnoses, key=lambda record: record['utt_id']):
        uid = row['utt_id']
        counts = strata[row.get('stratum') or 'other']
        for counter in (total, counts):
            counter['input'] += 1
            counter['frontend_errors'] += int(row['frontend_error'])
        if row['frontend_error']:
            continue
        group = {i: record for i, record in reports.get(uid, {}).items() if i <= retry_count}
        if 0 not in group:
            for counter in (total, counts):
                counter['unscored_initial'] += 1
            continue
        first = group[0]
        failed = bad(first)
        for counter in (total, counts):
            counter['scored_initial'] += 1
            counter['initial_wrong'] += int(failed)
            counter['initial_extreme'] += int(first['extreme'])
            counter['initial_truncated'] += int(not first['eos'])
        if failed:
            retries.append(row)
            for counter in (total, counts):
                counter['rescored_complete'] += int(all(n in group for n in range(1, retry_count + 1)))
                if retry_count == 4:
                    counter['rescored_four'] = counter['rescored_complete']
        pair = selected(group)
        if pair:
            choices[uid] = pair
            for counter in (total, counts):
                counter['pairs'] += 1
    wrong = total['initial_wrong']
    scored = total['scored_initial']
    by_stratum = {key: dict(counts,
                 wrong_rate=counts['initial_wrong'] / counts['scored_initial'] if counts['scored_initial'] else None,
                 conversion=counts['pairs'] / counts['initial_wrong'] if counts['initial_wrong'] else None)
                 for key, counts in strata.items()}
    report = dict(total, strata=by_stratum, retry_count=retry_count,
                  wrong_rate=wrong/scored if scored else None,
                  conversion=total['pairs']/wrong if wrong else None,
                  initial_macro_cer=sum(g[0]['cer'] for g in reports.values() if 0 in g)/scored if scored else None)
    if elapsed:
        report.update(elapsed_s=elapsed, effective_pairs_per_hour=total['pairs'] * 3600 / elapsed)
    if mode == 'initial':
        write_rows(output / 'retry.jsonl', retries)
        (output / 'initial_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return report
    pairs = [dict(utt_id=uid, features=winner['features'], chosen=winner['tokens'], rejected=loser['tokens'],
                  chosen_wav=winner['wav'], rejected_wav=loser['wav'], stratum=winner.get('stratum'))
             for uid, (winner, loser) in sorted(choices.items())]
    write_rows(output / 'pairs.jsonl', pairs)
    (output / 'pair_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['initial', 'full'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, choices=[4, 8], default=8)
    parser.add_argument('--elapsed', type=float)
    parser.add_argument('--retry-count', type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    print(json.dumps(build(args.output.resolve(), args.steps, args.mode, args.elapsed, args.retry_count), indent=2), flush=True)
