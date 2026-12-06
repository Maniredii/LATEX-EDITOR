"""Offline CPU training demo: python scripts/train_small.py --steps 200.

Trains a tiny random GPT-2 from scratch on short synthetic LaTeX articles.
This is a learning demo, not a pretrained instruction model or benchmark.
All weights, tokenizer, examples and measured results stay under outputs/.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path


def main():
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--output-dir', default='outputs/small-training')
    parser.add_argument('--resume-from', help='Continue saved weights/tokenizer/data with a fresh optimizer')
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--data-dir', help='Use train/val/test JSONL from a collected dataset')
    parser.add_argument('--eval-limit', type=int, default=0, help='Fixed generation sample size per split; 0 means all')
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--replay-dir', help='Replay only train.jsonl; evaluate retention on val.jsonl')
    parser.add_argument('--save-best', action='store_true', help='Save/select lowest-loss periodic validation checkpoint')
    args = parser.parse_args()
    if args.eval_limit < 0 or args.eval_every < 1:
        parser.error('eval-limit must be nonnegative and eval-every positive')
    if args.steps < 1:
        parser.error('--steps must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    out = Path(args.output_dir)
    if args.learning_rate <= 0:
        parser.error('--learning-rate must be positive')
    if args.resume_from and Path(args.resume_from).resolve() == out.resolve():
        parser.error('Use a different output directory to preserve the previous checkpoint')
    if (out / 'config.json').exists():
        parser.error('Output already contains a model; choose a new --output-dir')
    out.mkdir(parents=True, exist_ok=True)

    topics = ['Algebra', 'Geometry', 'Robotics', 'Physics', 'Biology', 'Computing', 'Astronomy', 'Statistics']
    names = ['Alice', 'Bob', 'Carol', 'David', 'Emma', 'Farah', 'Grace', 'Henry']
    records = []
    for topic in topics:
        for name in names:
            for section in ['Overview', 'Introduction']:
                prompt = f'Write a short LaTeX article about {topic} by {name} with an {section} section.'
                latex = ('\\documentclass{article}\n'
                         f'\\title{{{topic}}}\n\\author{{{name}}}\n'
                         '\\begin{document}\n\\maketitle\n'
                         f'\\section{{{section}}}\nThis article introduces {topic}.\n'
                         '\\end{document}')
                records.append({'prompt': prompt, 'latex_code': latex})
    rng.shuffle(records)
    train, val = records[16:], records[:16]
    def prefix(record):
        return f"Prompt: {record['prompt']}\nLaTeX:\n"

    if args.resume_from:
        source = Path(args.resume_from)
        train = [json.loads(line) for line in (source / 'train.jsonl').read_text().splitlines()]
        val = [json.loads(line) for line in (source / 'val.jsonl').read_text().splitlines()]
        tok = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
    else:
        if args.data_dir:
            data = Path(args.data_dir)
            train = [json.loads(line) for line in (data / 'train.jsonl').read_text().splitlines()]
        raw = Tokenizer(models.BPE(unk_token='[UNK]'))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw.decoder = decoders.ByteLevel()
        raw.train_from_iterator(
            [prefix(r) + r['latex_code'] for r in train],
            trainers.BpeTrainer(vocab_size=512, special_tokens=['[UNK]', '[PAD]', '[EOS]'],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
        )
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]',
                                     pad_token='[PAD]', eos_token='[EOS]', model_max_length=256)
    test = []
    if args.data_dir:
        data = Path(args.data_dir)
        def read_split(split):
            return [json.loads(line) for line in (data / f'{split}.jsonl').read_text().splitlines()]
        train, val, test = (read_split(split) for split in ('train', 'val', 'test'))
        target_sets = [{r['latex_code'] for r in rows} for rows in (train, val, test)]
        if any(target_sets[i] & target_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            parser.error('Dataset has overlapping LaTeX targets across splits')
    replay, retention = [], []
    if args.replay_dir:
        replay_path = Path(args.replay_dir)
        replay = [json.loads(line) for line in (replay_path / 'train.jsonl').read_text().splitlines()]
        retention = [json.loads(line) for line in (replay_path / 'val.jsonl').read_text().splitlines()]
        forbidden = {r['latex_code'] for r in val + test + retention}
        if any(r['latex_code'] in forbidden for r in replay):
            parser.error('Replay training overlaps evaluation targets')
        if len(replay) < 2:
            parser.error('Replay needs at least 2 rows')
    if len(train) < 8 or not val:
        parser.error('Need at least 8 training and 1 validation examples')
    def encode(r):
        p = tok.encode(prefix(r), add_special_tokens=False)
        response = tok.encode(r['latex_code'], add_special_tokens=False) + [tok.eos_token_id]
        ids = p + response
        if len(ids) > 256:
            raise ValueError('Example exceeds model context')
        return ids, [-100] * len(p) + response
    def batch(rows):
        examples = [encode(r) for r in rows]
        width = max(len(ids) for ids, _ in examples)
        return {
            'input_ids': torch.tensor([ids + [tok.pad_token_id] * (width-len(ids)) for ids, _ in examples]),
            'labels': torch.tensor([labels + [-100] * (width-len(labels)) for _, labels in examples]),
            'attention_mask': torch.tensor([[1]*len(ids)+[0]*(width-len(ids)) for ids, _ in examples]),
        }

    if args.resume_from:
        model = GPT2LMHeadModel.from_pretrained(args.resume_from, local_files_only=True)
    else:
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=len(tok), n_positions=256, n_embd=96, n_layer=2, n_head=4,
            bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        ))
    # Validate every example before starting (never silently truncate targets).
    for row in train + val + test + replay + retention:
        encode(row)
    # Bound validation memory; weight chunk losses by supervised token count.
    heldout_batches = [batch(val[i:i+16]) for i in range(0, len(val), 16)]
    def validation_loss():
        model.eval()
        total, tokens = 0.0, 0
        with torch.no_grad():
            for heldout in heldout_batches:
                n = (heldout['labels'][:, 1:] != -100).sum().item()
                total += model(**heldout).loss.item() * n
                tokens += n
        return total / tokens
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.utils.latex_utils import validate_latex

    def generation_metrics(rows):
        model.eval()
        samples = []
        selected = rows[:args.eval_limit] if args.eval_limit else rows
        for record in selected:
            inputs = tok(prefix(record), return_tensors='pt', add_special_tokens=False)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=min(150, model.config.n_positions - inputs['input_ids'].shape[1]), do_sample=False)
            text = tok.decode(generated[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            fields = {}
            for field in ('title', 'author', 'section'):
                pattern = r'\\' + field + r'\{([^}]*)\}'
                fields[field] = (re.findall(pattern, text) == re.findall(pattern, record['latex_code']))
            samples.append({
                'prompt': record['prompt'], 'output': text,
                'structurally_valid': validate_latex(text)[0],
                'exact_match': text.strip() == record['latex_code'].strip(),
                'fields_match': fields,
            })
        count = len(samples)
        return {
            'count': count, 'available_examples': len(rows),
            'structural_validity': sum(s['structurally_valid'] for s in samples) / count,
            'exact_match_rate': sum(s['exact_match'] for s in samples) / count,
            'field_accuracy': {f: sum(s['fields_match'][f] for s in samples) / count
                               for f in ('title', 'author', 'section')},
            'samples': samples,
        }

    before = validation_loss()
    generation_before = generation_metrics(val)
    retention_before = generation_metrics(retention) if retention else None
    print('Generation before:', {k: v for k, v in generation_before.items() if k != 'samples'}, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start = time.monotonic()
    history = []
    best_loss, best_step = float('inf'), None
    print(f'Parameters: {model.num_parameters():,}; train: {len(train)}; validation: {len(val)}', flush=True)
    print(f'Initial validation loss: {before:.4f}', flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        rows = rng.sample(train, 6) + rng.sample(replay, 2) if replay else rng.sample(train, 8)
        loss = model(**batch(rows)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            point = {'step': step, 'train_loss': loss.item(), 'validation_loss': validation_loss()}
            history.append(point)
            print(json.dumps(point), flush=True)
            if args.save_best and point['validation_loss'] < best_loss:
                best_loss, best_step = point['validation_loss'], step
                model.save_pretrained(out / 'best')
                tok.save_pretrained(out / 'best')
    if args.save_best:
        model = GPT2LMHeadModel.from_pretrained(out / 'best', local_files_only=True)
    after = validation_loss()
    elapsed = time.monotonic() - start
    generation_after = generation_metrics(val)
    test_after = generation_metrics(test) if test else None
    retention_after = generation_metrics(retention) if retention else None
    if retention_after:
        print('Retention after:', {k: v for k, v in retention_after.items() if k != 'samples'}, flush=True)
    if test_after:
        print('Final test:', {k: v for k, v in test_after.items() if k != 'samples'}, flush=True)
    print('Generation after:', {k: v for k, v in generation_after.items() if k != 'samples'}, flush=True)
    model.eval()
    prompt = prefix(val[0])
    inputs = tok(prompt, return_tensors='pt', add_special_tokens=False)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=min(150, model.config.n_positions - inputs['input_ids'].shape[1]), do_sample=False)
    text = tok.decode(generated[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / 'sample.tex').write_text(text)
    for split, rows in [('train', train), ('val', val), ('test', test)]:
        (out / f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report = {
        'kind': 'tiny randomly initialized GPT-2, full-parameter CPU training',
        'resume_from': args.resume_from, 'optimizer_restarted': bool(args.resume_from),
        'learning_rate': args.learning_rate, 'data_dir': args.data_dir,
        'eval_limit': args.eval_limit, 'eval_every': args.eval_every,
        'replay_dir': args.replay_dir, 'replay_examples': len(replay),
        'replay_fraction': 0.25 if replay else 0.0,
        'retention_before': retention_before, 'retention_after': retention_after,
        'test_after': test_after, 'test_examples': len(test),
        'generation_before': generation_before, 'generation_after': generation_after,
        'save_best': args.save_best, 'selected_step': best_step if args.save_best else args.steps,
        'seed': 42, 'parameters': model.num_parameters(), 'steps': args.steps,
        'train_examples': len(train), 'validation_examples': len(val),
        'initial_validation_loss': before, 'final_validation_loss': after,
        'seconds': elapsed, 'history': history, 'sample_prompt': val[0]['prompt'],
        'sample_output': text,
        'limitations': 'Held-out template combinations only; not a generalization benchmark or production model.',
    }
    (out / 'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Saved model and results to {out}; validation loss {before:.4f} -> {after:.4f}; {elapsed:.1f}s', flush=True)


if __name__ == '__main__':
    main()
