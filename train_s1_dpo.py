"""Native S1 offline likelihood, frozen reference cache, and three DPO configurations."""
import argparse
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter

from common import ROOT, S1, file_hash, rows, use_upstream
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

GROUPS = {'A': (True, 2e-5, .1), 'B': (False, 1e-5, .1), 'C': (False, 5e-6, .08)}


def load_model(path, device):
    use_upstream()
    from AR.models.t2s_lightning_module import Text2SemanticLightningModule
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    model = Text2SemanticLightningModule(config, 'unused', is_train=False)
    model.load_state_dict(checkpoint['weight'], strict=True)
    assert (model.model.phoneme_vocab_size, model.model.vocab_size, model.model.EOS) == (732, 1025, 1024)
    return model.to(device).eval(), config


class LowRank(nn.Module):
    def __init__(self, weight, rank=16, alpha=32):
        super().__init__()
        self.a = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        self.b = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight):
        return weight + (self.b @ self.a).to(weight.dtype) * self.scale


def lora_targets(model):
    for layer in model.model.h.layers:
        attention = layer.self_attn
        yield attention, 'in_proj_weight'
        yield attention.out_proj, 'weight'


def attach_lora(model):
    model.requires_grad_(False)
    for layer, name in lora_targets(model):
        parametrize.register_parametrization(layer, name, LowRank(getattr(layer, name)))


def merge_lora(model):
    for layer, name in lora_targets(model):
        parametrize.remove_parametrizations(layer, name, leave_parametrized=True)


def logits_and_targets(model, items):
    device = next(model.parameters()).device
    model = model.model
    lengths = [(item['phones'].numel(), item['prefix'].numel(), item['prefix'].numel() + item['target'].numel())
               for item in items]
    text_width = max(t for t, _, _ in lengths)
    semantic_width = max(y_len for _, _, y_len in lengths)
    # Pack cached CPU features before transfer. Individual GPU slices force small copies and scalar reads.
    x = torch.zeros(len(items), text_width, dtype=torch.long, device='cpu')
    bert = torch.zeros(len(items), 1024, text_width, dtype=model.bert_proj.weight.dtype, device='cpu')
    y = torch.zeros(len(items), semantic_width, dtype=torch.long, device='cpu')
    for i, (item, (text_len, prefix_len, total_len)) in enumerate(zip(items, lengths)):
        left = text_width - text_len
        x[i, left:] = item['phones']
        bert[i, :, left:] = item['bert']
        y[i, :prefix_len] = item['prefix']
        y[i, prefix_len:total_len] = item['target']
    tl, pl, yl = torch.tensor(lengths, dtype=torch.long, device=device).unbind(dim=1)
    embedding, attn, targets = model.make_input_data(x.to(device), tl, y.to(device), yl, bert.to(device))
    # Native inference assigns text positions before batching. Left padding must
    # not shift the absolute positions of the actual phonemes.
    position = torch.arange(text_width, device=device)
    unpadded = (position - (text_width - tl[:, None])).clamp_min(0)
    pe = model.ar_text_position.pe[0]
    delta = model.ar_text_position.alpha * (pe[unpadded] - pe[position])
    embedding = torch.cat([embedding[:, :text_width] + delta, embedding[:, text_width:]], dim=1)
    hidden, _ = model.h((embedding, None), mask=attn)
    logits = model.ar_predict_layer(hidden[:, text_width-1:])
    positions = torch.arange(logits.size(1), device=device)
    mask = (positions >= pl[:, None]) & (positions <= yl[:, None])
    return logits, targets, mask


def likelihood(model, items):
    logits, targets, mask = logits_and_targets(model, items)
    values = logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return values.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)


def loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    margin = chosen - rejected - ref_chosen + ref_rejected
    return -F.logsigmoid(beta * margin), margin


def atomic_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
    try:
        torch.save(obj, name)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def export(model, config, path):
    atomic_save({'config': config, 'weight': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                 'info': 's1v3 offline DPO'}, path)


def gate(device):
    torch.manual_seed(42)
    ref, config = load_model(S1, device)
    policy, _ = load_model(S1, device)
    attach_lora(policy)

    def example(text, prefix, target):
        return dict(phones=torch.arange(5, 5 + text), bert=torch.randn(1024, text) * .15,
                    prefix=torch.arange(17, 17 + prefix), target=torch.arange(222, 222 + target))

    items = [example(22, 17, 28), example(31, 12, 43)]
    with torch.no_grad():
        logits, targets, mask = logits_and_targets(ref, items)
        for index, item in enumerate(items):
            expected = torch.cat([item['target'], torch.tensor([1024])]).to(device)
            assert torch.equal(targets[index][mask[index]], expected)
            assert logits.shape[-1] == 1025
        print('Gate 2 mask PASS', flush=True)
        scores = likelihood(ref, items)
        policy_scores = likelihood(policy, items)
        difference = float((scores - policy_scores).abs().max())
        pure, _ = loss(*policy_scores, *scores, .1)
        assert difference < 1e-5 and abs(float(pure) - math.log(2)) < .001, (difference, float(pure))
        print(f'Gate 2 initial PASS max_diff={difference:.8g} pure_dpo={float(pure):.8g}', flush=True)
        padding = float((scores[0] - likelihood(ref, [items[0], example(49, 43, 93)])[0]).abs())
        assert padding < 1e-4, padding
        print(f'Gate 2 padding PASS diff={padding:.8g}', flush=True)
        for layer, name in lora_targets(policy):
            layer.parametrizations[name][0].b.normal_(std=.003)
        adapted, _, _ = logits_and_targets(policy, items)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            merged_filename = Path(tmp) / 'merged.ckpt'
            merge_lora(policy)
            export(policy, config, merged_filename)
            reloaded, _ = load_model(merged_filename, device)
            merged, _, _ = logits_and_targets(reloaded, items)
        merge_delta = float((adapted[mask] - merged[mask]).abs().max())
        assert merge_delta < 1e-3, merge_delta
        print(f'Gate 2 LoRA merge/reload PASS max_logit_diff={merge_delta:.8g}', flush=True)
    # Ensure both fused projections actually receive gradients through the live forward.
    attach_lora(policy)
    (-likelihood(policy, [items[0]]).mean()).backward()
    for layer, name in lora_targets(policy):
        grad = layer.parametrizations[name][0].b.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    print('Gate 2 fused projection gradient PASS', flush=True)


def example_pairs(items):
    return [dict(pair['input'], target=pair[side]) for pair in items for side in ('chosen', 'rejected')]


def bucket(items, budget):
    batch, width = [], 0
    for item in sorted(items, key=token_width):
        target = max(width, token_width(item))
        if batch and 2 * (len(batch) + 1) * target > budget:
            yield batch
            batch, target = [], token_width(item)
        batch.append(item)
        width = target
    if batch:
        yield batch


def token_width(pair):
    return pair['input']['phones'].numel() + pair['input']['prefix'].numel() + max(
        pair['chosen'].numel(), pair['rejected'].numel()) + 1


def cache(pairs, out, device, budget):
    data = []
    for row in rows(pairs):
        source = torch.load(row['features'], map_location='cpu', weights_only=True)
        features = {k: source[k] for k in ('phones', 'bert', 'prefix')}
        features['bert'] = features['bert'].to(torch.bfloat16)
        pair = dict(utt_id=row['utt_id'], input=features)
        for key in ('chosen', 'rejected'):
            item = torch.tensor(row[key], dtype=torch.long)
            if not item.numel() or not bool(((0 <= item) & (item < 1024)).all()):
                raise ValueError(f'{row["utt_id"]}: invalid target codes')
            pair[key] = item
        data.append(pair)
    if not data or len({pair['utt_id'] for pair in data}) != len(data):
        raise ValueError('Expected nonempty, unique preference pairs')
    ref, _ = load_model(S1, device)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16, enabled=device.startswith('cuda')):
        for batch in bucket(data, budget):
            values = likelihood(ref, example_pairs(batch)).cpu().reshape(-1, 2)
            for item, value in zip(batch, values):
                item['ref'] = value
    atomic_save({'ref_sha256': file_hash(S1), 'pair_sha256': file_hash(pairs), 'pairs': data}, out)
    print(f'Cached {len(data)} preference pairs', flush=True)


def train(args):
    wall_start = perf_counter()
    if not args.device.startswith('cuda') or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('DPO training requires BF16 CUDA')
    data = torch.load(args.cache, map_location='cpu', weights_only=True)
    if data['ref_sha256'] != file_hash(S1):
        raise ValueError('Cached likelihood baseline does not match the current S1')
    if not data['pairs']:
        raise ValueError('Expected at least one preference pair')
    if len(data['pairs']) < 600 and not args.allow_small:
        raise ValueError('Fewer than 600 preference pairs')
    use_lora, lr, group_beta = GROUPS[args.group]
    beta = group_beta if args.beta is None else args.beta
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(args.nll_weight) or args.nll_weight < 0:
        raise ValueError('beta must be positive and nll_weight nonnegative; both must be finite')
    print(f'Preference objective: beta={beta:g}, nll_weight={args.nll_weight:g}, lr={lr:g}', flush=True)
    model, config = load_model(S1, args.device)
    if use_lora:
        attach_lora(model)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    rng = random.Random(42)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep separate logs even when an experiment is rerun with the same checkpoint name.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=args.output.parent,
                                     prefix=args.output.stem + '.', suffix='.steps.csv', delete=False) as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'epoch', 'pairs_in_step', 'elapsed_s', 'step_s', 'loss', 'dpo_loss',
                         'positive_nll', 'margin', 'grad_norm', 'lr', 'finished_at_utc'])
        stream.flush()
        print(f'Training step log: {stream.name}', flush=True)
        torch.cuda.synchronize(args.device)
        training_start = perf_counter()
        step = 0
        for epoch in range(args.epochs):
            items = list(data['pairs'])
            rng.shuffle(items)
            for start in range(0, len(items), args.effective_batch):
                step_start = perf_counter()
                group = items[start:start + args.effective_batch]
                optimizer.zero_grad(set_to_none=True)
                step_loss = step_dpo = step_nll = step_margin = 0.
                for batch in bucket(group, args.max_tokens):
                    with torch.autocast('cuda', torch.bfloat16):
                        scores = likelihood(model, example_pairs(batch)).reshape(-1, 2)
                        refs = torch.stack([item['ref'] for item in batch]).to(args.device)
                        dpo, margin = loss(*scores.T, *refs.T, beta)
                        objective = (dpo - args.nll_weight * scores[:, 0]).sum() / len(group)
                    objective.backward()
                    step_loss += objective.detach()
                    step_dpo += dpo.detach().sum() / len(group)
                    step_nll -= scores[:, 0].detach().sum() / len(group)
                    step_margin += margin.detach().sum() / len(group)
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize(args.device)
                end = perf_counter()
                step += 1
                loss_value, margin_value, grad_norm = float(step_loss), float(step_margin), float(norm)
                writer.writerow([step, epoch + 1, len(group), end - training_start, end - step_start,
                                 loss_value, float(step_dpo), float(step_nll), margin_value, grad_norm,
                                 optimizer.param_groups[0]['lr'], datetime.now(timezone.utc).isoformat()])
                stream.flush()
                print(f'{epoch + 1=} {start=} step={step} loss={loss_value:.6f} margin={margin_value:.6f} grad={grad_norm:.4f}', flush=True)
    if use_lora:
        merge_lora(model)
    export(model, config, args.output)
    print(f'Completed {step} optimizer steps; training loop {end - training_start:.3f}s, '
          f'including setup and checkpoint export {perf_counter() - wall_start:.3f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('gate', 'cache', 'train'):
        cli = actions.add_parser(action)
        cli.add_argument('--device', default='cuda:0')
        if action in ('cache', 'train'):
            cli.add_argument('--max-tokens', type=int, default=12000)
            cli.add_argument('--output', required=True, type=lambda p: Path(p).resolve())
        if action == 'cache':
            cli.add_argument('--pairs', required=True, type=lambda p: Path(p).resolve())
        if action == 'train':
            cli.add_argument('--cache', required=True, type=lambda p: Path(p).resolve())
            cli.add_argument('--group', choices=GROUPS, required=True)
            cli.add_argument('--beta', type=float, default=None, help='Override the group DPO beta')
            cli.add_argument('--nll-weight', type=float, default=.1, help='Chosen-token NLL coefficient')
            cli.add_argument('--epochs', type=int, choices=(2, 3), default=2)
            cli.add_argument('--effective-batch', type=int, choices=(32, 64), default=32)
            cli.add_argument('--allow-small', action='store_true')
    args = parser.parse_args()
    if args.action == 'gate':
        gate(args.device)
    elif args.action == 'cache':
        cache(args.pairs, args.output, args.device, args.max_tokens)
    else:
        train(args)
