"""Summarize the released score-only comparisons without model dependencies."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks'


def summarize(root):
    specs = [
        ('seedtts_zh.csv', ('paraformer_cer', 'wavlm_sim')),
        ('game400.csv', ('paraformer_cer', 'sensevoice_cer', 'campp_sim')),
        ('dev200.csv', ('paraformer_cer', 'sensevoice_cer', 'campp_sim')),
    ]
    result = {}
    for name, metrics in specs:
        with (root / name).open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len({row['utt_id'] for row in rows}):
            raise ValueError(f'Duplicate IDs in {name}')
        subsets = [('full', rows)]
        if name == 'seedtts_zh.csv':
            fixed = [row for row in rows if row['random400'].lower() == 'true']
            subsets.extend([('fixed400', fixed), ('weighted_with_overlap', rows + fixed)])
        for label, samples in subsets:
            summary = {'n':len(samples)}
            for metric in metrics:
                for model in ('official', 'astra'):
                    values = [float(row[f'{model}_{metric}']) for row in samples]
                    mean = fmean(values)
                    if metric.endswith('cer'):
                        summary[f'{model}_{metric}_pct'] = 100 * mean
                        summary[f'{model}_{metric}_over_50pct'] = sum(v > .5 for v in values)
                    else:
                        summary[f'{model}_{metric}'] = mean
            result[f'{name.removesuffix(".csv")}/{label}'] = summary
    return result


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', type=Path, default=ROOT)
    options = parser.parse_args()
    print(json.dumps(summarize(options.benchmarks), indent=2))
