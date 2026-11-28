import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'GPT-SoVITS'
PRETRAINED = UPSTREAM / 'GPT_SoVITS/pretrained_models'
S1 = PRETRAINED / 's1v3.ckpt'


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)
    tmp.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def utt_seed(speaker, utt_id, base=42):
    return int(hashlib.md5(f'{base}_{speaker}_{utt_id}'.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def use_upstream():
    os.chdir(UPSTREAM)
    for path in (UPSTREAM, UPSTREAM / 'GPT_SoVITS'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def pipeline(device, s1=S1, *, phase='full'):
    use_upstream()
    import torch
    from TTS_infer_pack.TTS import TTS, TTS_Config

    class RuntimeConfig(TTS_Config):
        def save_configs(self, configs_path=None):
            # Upstream model loading saves its config by default. These runs carry
            # their settings in their output directories and need no shared YAML writes.
            pass

    class FrontendTTS(TTS):
        def init_vocoder(self, version):
            pass

    class RenderTTS(TTS):
        def _init_models(self):
            self.init_vits_weights(self.configs.vits_weights_path)
            self.init_cnhuhbert_weights(self.configs.cnhuhbert_base_path)

    if device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    config = dict(device=device, version='v5turbo', is_half=device.startswith('cuda'),
                  t2s_weights_path=str(s1),
                  vits_weights_path=str(PRETRAINED / 'gsv-v5-pretrained/s2Gv5turbo.pth'),
                  bert_base_path=str(PRETRAINED / 'chinese-roberta-wwm-ext-large'),
                  cnhuhbert_base_path=str(PRETRAINED / 'chinese-hubert-base'))
    for key, value in config.items():
        if key.endswith('_path') and not Path(value).exists():
            raise FileNotFoundError(value)
    models = {'full': TTS, 'frontend': FrontendTTS, 'render': RenderTTS}
    return models[phase](RuntimeConfig({'custom': config}))


@contextlib.contextmanager
def quiet():
    with open(os.devnull, 'w', encoding='utf-8') as target, contextlib.redirect_stdout(target), contextlib.redirect_stderr(target):
        yield


def seed_manifest(path):
    path = Path(path).resolve()
    result = []
    for line in path.read_text(encoding='utf-8').splitlines():
        utt_id, prompt_text, audio, text, *_ = line.split('|')
        audio = path.parent / audio
        speaker = audio.stem.split('-')[0]
        result.append(dict(utt_id=utt_id, speaker=speaker, ref_audio=str(audio),
                           ref_text=prompt_text, text=text, seed=utt_seed(speaker, utt_id)))
    if len({row['utt_id'] for row in result}) != len(result):
        raise ValueError(f'Duplicate IDs in {path}')
    return result
