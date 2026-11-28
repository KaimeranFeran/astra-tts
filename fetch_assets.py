"""Stage pinned weights and the Chinese SeedTTS resources on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
HF = 'https://hf-mirror.com'
MS = 'https://modelscope.cn'
SEED = 'zhaochenyang20/seed-tts-eval'
SEED_REV = '8f5e1aa2a35d42f42e940074c1983358b9491f89'
GSV = 'lj1995/GPT-SoVITS'
GSV_ROOT = ROOT / 'GPT-SoVITS/GPT_SoVITS'


def get_json(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return json.load(response)
        except OSError:
            if attempt == 2:
                raise


def fetch(url, path, size=None, sha256=None, mirrors=()):
    path.parent.mkdir(parents=True, exist_ok=True)

    def valid(candidate):
        if not candidate.is_file() or not candidate.stat().st_size:
            return False
        if size is not None and candidate.stat().st_size != size:
            return False
        if sha256:
            with candidate.open('rb') as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
                return digest.hexdigest() == sha256
        return True

    if valid(path):
        return
    partial = path.with_name(path.name + '.partial')
    for source in (url, *mirrors):
        for resume in (True, False):
            if valid(partial):
                partial.replace(path)
                print(path.relative_to(ROOT), path.stat().st_size, flush=True)
                return
            if not resume:
                partial.unlink(missing_ok=True)
            args = ['curl', '-fsSL', '--retry', '2', '--connect-timeout', '15',
                    '--max-time', '420', '--speed-time', '35', '--speed-limit', '128',
                    '-o', str(partial)]
            if resume and partial.exists():
                args.extend(['-C', '-'])
            if subprocess.run([*args, source]).returncode == 0 and valid(partial):
                partial.replace(path)
                print(path.relative_to(ROOT), path.stat().st_size, flush=True)
                return
    raise RuntimeError(f'Could not verify {path}')


def hf_file(repo, revision, file, path, *, datasets=False):
    kind = 'datasets' if datasets else 'models'
    prefix = 'datasets/' if datasets else ''
    directory = str(Path(file).parent).replace('\\', '/')
    suffix = f'/{quote(directory)}' if directory != '.' else ''
    data = get_json(f'{HF}/api/{kind}/{repo}/tree/{revision}{suffix}')
    info = next(item for item in data if item['path'] == file)
    url = f'/{prefix}{repo}/resolve/{revision}/{quote(file)}'
    fetch(HF + url, path, info['size'], info.get('lfs', {}).get('oid'),
          mirrors=('https://huggingface.co' + url,))


def ms_files(repo, names, destination):
    tree = get_json(f'{MS}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true')['Data']['Files']
    entries = {row['Path']: row for row in tree}
    for name in names:
        item = entries[name]
        url = f'{MS}/models/{repo}/resolve/master/{quote(name)}'
        fetch(url, destination / name, item['Size'], item['Sha256'])


def gsv_weights():
    weights = GSV_ROOT / 'pretrained_models'
    files = ('gsv-v5-pretrained/s2Gv5turbo.pth', 'gsv-v5-pretrained/vocoder.pth')
    mirror = 'XXXXRT/GPT-SoVITS-Pretrained'
    frontend = (
        's1v3.ckpt', 'chinese-hubert-base/config.json',
        'chinese-hubert-base/preprocessor_config.json', 'chinese-hubert-base/pytorch_model.bin',
        'chinese-roberta-wwm-ext-large/config.json', 'chinese-roberta-wwm-ext-large/tokenizer.json',
        'chinese-roberta-wwm-ext-large/pytorch_model.bin',
        'fast_langdetect/lid.176.bin', 'fast_langdetect/lid.176.ftz',
    )
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(hf_file, GSV, 'main', name, weights / name) for name in files]
        futures += [pool.submit(ms_files, mirror, [f'pretrained_models/{name}'], GSV_ROOT)
                    for name in frontend]
        futures += [pool.submit(ms_files, mirror, ['G2PWModel.zip'], ROOT / 'downloads')]
        for future in futures:
            future.result()
    with zipfile.ZipFile(ROOT / 'downloads/G2PWModel.zip') as archive:
        archive.extractall(GSV_ROOT / 'text')
    if not (GSV_ROOT / 'text/G2PWModel/g2pW.onnx').exists():
        raise RuntimeError('G2PW archive layout did not match upstream')


def eval_weights():
    root = ROOT / 'models'
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(ms_files, f'iic/{repo}', files, root / label) for label, repo, files in (
            ('sensevoice', 'SenseVoiceSmall', ['am.mvn', 'config.yaml', 'configuration.json',
                'chn_jpn_yue_eng_ko_spectok.bpe.model', 'tokens.json', 'model.pt']),
            ('paraformer', 'speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
                ['am.mvn', 'config.yaml', 'configuration.json', 'seg_dict', 'tokens.json', 'model.pt']),
            ('campp', 'speech_campplus_sv_zh-cn_16k-common',
                ['campplus_cn_common.bin', 'configuration.json', 'config.yaml']),
        )]
        futures.append(pool.submit(hf_file, 'k2-fsa/TTS_eval_models', 'main',
            'speaker_similarity/wavlm_large_finetune.pth', root / 'wavlm_large_finetune.pth'))
        futures.append(pool.submit(hf_file, 'k2-fsa/TTS_eval_models', 'main',
            'speaker_similarity/wavlm_large/wavlm_large.pt', root / 'wavlm_large.pt'))
        for future in futures:
            future.result()


def seedtts_data():
    directory = ROOT / 'seedtts_data'
    for name in ['zh/meta.lst', 'zh/hardcase.lst', 'README.md']:
        hf_file(SEED, SEED_REV, name, directory / name, datasets=True)
    refs = set()
    for name in ['zh/meta.lst', 'zh/hardcase.lst']:
        lines = (directory / name).read_text(encoding='utf-8').splitlines()
        print(name, len(lines), 'rows', flush=True)
        for line in lines:
            fields = line.split('|')
            if len(fields) not in (4, 5) or not fields[2].startswith('prompt-wavs/'):
                raise ValueError(f'Invalid SeedTTS row in {name}: {line!r}')
            refs.add('zh/' + fields[2])

    def get_ref(name):
        suffix = f'/datasets/{SEED}/resolve/{SEED_REV}/{quote(name)}'
        fetch(HF + suffix, directory / name, mirrors=('https://huggingface.co' + suffix,))

    with ThreadPoolExecutor(16) as pool:
        for _ in pool.map(get_ref, sorted(refs)):
            pass
    print(f'{len(refs)} distinct Chinese reference clips', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices=['gsv', 'eval', 'seedtts'])
    args = parser.parse_args()
    {'gsv': gsv_weights, 'eval': eval_weights, 'seedtts': seedtts_data}[args.group]()
