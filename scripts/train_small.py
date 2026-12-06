"""Offline CPU training demo: python scripts/train_small.py --steps 200.

Trains a tiny random GPT-2 from scratch on short synthetic LaTeX articles.
This is a learning demo, not a pretrained instruction model or benchmark.
All weights, tokenizer, examples and measured results stay under outputs/.
"""
import argparse
import json
import random
import time
from pathlib import Path


def main():
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--output-dir', default='outputs/small-training')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    out = Path(args.output_dir)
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

    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(tok), n_positions=256, n_embd=96, n_layer=2, n_head=4,
        bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    ))
    heldout = batch(val)
    def validation_loss():
        model.eval()
        with torch.no_grad():
            return model(**heldout).loss.item()
    before = validation_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = time.monotonic()
    history = []
    print(f'Parameters: {model.num_parameters():,}; train: {len(train)}; validation: {len(val)}', flush=True)
    print(f'Initial validation loss: {before:.4f}', flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(rng.sample(train, 8))).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            point = {'step': step, 'train_loss': loss.item(), 'validation_loss': validation_loss()}
            history.append(point)
            print(json.dumps(point), flush=True)
    after = validation_loss()
    elapsed = time.monotonic() - start
    model.eval()
    prompt = prefix(val[0])
    inputs = tok(prompt, return_tensors='pt', add_special_tokens=False)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=150, do_sample=False)
    text = tok.decode(generated[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / 'sample.tex').write_text(text)
    for split, rows in [('train', train), ('val', val)]:
        (out / f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report = {
        'kind': 'tiny randomly initialized GPT-2, full-parameter CPU training',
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
