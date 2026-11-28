"""Read ModelScope 7z indexes and transfer only selected compressed blocks."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import struct
import subprocess
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / 'data/source-index'
DATASETS = {
    'genshin': ('Genshin_Dataset', 'Genshin6.3_CN.7z'),
    'starrail': ('StarRail_Dataset', 'StarRail4.2_CN.7z'),
}


def transfer(url, start, end, output):
    response = urlopen(Request(url, headers={'Range': f'bytes={start}-{end}'}), timeout=45)
    with response:
        prefix = f'bytes {start}-{end}/'
        if response.status != 206 or not response.headers['Content-Range'].startswith(prefix):
            raise RuntimeError(f'Server did not honor range {start}-{end}')
        total = int(response.headers['Content-Range'][len(prefix):])
        received = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            received += len(chunk)
        if received != end - start + 1:
            raise RuntimeError(f'Short range {start}-{end}: {received}')
    return total


def load_index(label):
    dataset, archive = DATASETS[label]
    url = f'https://modelscope.cn/datasets/aihobbyist/{dataset}/resolve/master/{archive}'
    sparse = INDEX / f'{label}.sparse.7z'
    listing = INDEX / f'{label}.list'
    if not listing.is_file():
        import io
        header = io.BytesIO()
        size = transfer(url, 0, 31, header)
        signature = header.getvalue()
        if signature[:6] != b'7z\xbc\xaf\x27\x1c':
            raise RuntimeError(f'{archive} is not a 7z archive')
        start = size - 6 * 1024 * 1024
        next_offset, next_size = struct.unpack_from('<QQ', signature, 12)
        if not start <= 32 + next_offset < 32 + next_offset + next_size <= size:
            raise RuntimeError('7z next header is outside the downloaded index range')
        with sparse.open('wb') as stream:
            stream.write(signature)
            stream.seek(start)
            transfer(url, start, size - 1, stream)
        result = subprocess.run(['7z', 'l', '-slt', str(sparse)], capture_output=True, check=True)
        listing.write_bytes(result.stdout)
    text = listing.read_text(encoding='utf-8')
    entry_text = text.split('----------\n', maxsplit=1)[1]
    records = []
    for item in entry_text.split('\n\n'):
        row = dict(line.split(' = ', maxsplit=1) for line in item.splitlines() if ' = ' in line)
        if row.get('Block') and row.get('Path'):
            records.append(row)
    return url, sparse, records


def block_table(records):
    groups = defaultdict(list)
    for row in records:
        groups[int(row['Block'])].append(row)
    position = 32
    for block in sorted(groups):
        rows = groups[block]
        size = sum(int(row['Packed Size']) for row in rows if row.get('Packed Size'))
        if size <= 0:
            raise ValueError(f'7z block {block} did not report a packed size')
        paths = [Path(row['Path']) for row in rows if row['Path'].endswith('.lab')]
        yield block, position, size, paths, len(rows)
        position += size


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('dataset', choices=DATASETS)
    cli.add_argument('--blocks', nargs='*', type=int, default=[])
    cli.add_argument('--labels-only', action='store_true')
    cli.add_argument('--label-limit', type=int, default=22000)
    cli.add_argument('--max-mib', type=int, default=512)
    args = cli.parse_args()
    INDEX.mkdir(parents=True, exist_ok=True)
    url, sparse, records = load_index(args.dataset)
    print('file types', dict(Counter(Path(row['Path']).suffix for row in records)), flush=True)
    blocks = list(block_table(records))
    print('blocks', len(blocks), flush=True)
    for block, _, size, paths, count in blocks:
        if paths:
            folders = Counter(str(path.parent) for path in paths)
            print(block, round(size / 2**20, 2), len(paths), count,
                  folders.most_common(4), flush=True)
    if args.blocks:
        selected = [entry for entry in blocks if entry[0] in args.blocks]
        if len(selected) != len(set(args.blocks)) or sum(item[2] for item in selected) > args.max_mib * 2**20:
            raise ValueError('Unknown block or requested download exceeds --max-mib')
        wavs = {row['Path'] for row in records if row['Path'].endswith('.wav')}
        members = []
        for _, offset, size, paths, _ in selected:
            with sparse.open('r+b') as stream:
                stream.seek(offset)
                transfer(url, offset, offset + size - 1, stream)
            for path in paths:
                if path.is_absolute() or '..' in path.parts or re.search(r'[\n\r]', str(path)):
                    raise ValueError(f'Unsafe archive member: {path}')
                wav = path.with_suffix('.wav')
                if args.labels_only:
                    members.append(str(path))
                elif str(wav) in wavs:
                    members.extend([str(path), str(wav)])
        if args.labels_only:
            sizes = {row['Path']: int(row['Size']) for row in records}
            long = [path for path in members if 115 <= sizes[path] <= 245]
            other = [path for path in members if 20 <= sizes[path] < 115]
            rng = random.Random(42)
            rng.shuffle(long)
            rng.shuffle(other)
            cutoff = args.label_limit // 2
            members = long[:cutoff] + other[:args.label_limit - min(cutoff, len(long))]
            print(f'Selected {len(members)} Chinese labels', flush=True)
        if not members:
            raise ValueError('No eligible members in blocks')
        memberlist = INDEX / f'{args.dataset}.selected.txt'
        memberlist.write_text('\n'.join(members) + '\n', encoding='utf-8')
        output = ROOT / 'data/source' / args.dataset
        subprocess.run(['7z', 'x', '-y', '-scsUTF-8', '-spd', f'-o{output}', str(sparse), f'@{memberlist}'], check=True)
