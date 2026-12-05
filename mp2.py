"""Project 2 solution script: fixed prompt, optional rejection-sampling SFT warm start, LoRA + GRPO,
and deterministic greedy inference.  Uses the official parser / reward from reward.py unchanged.

Commands (run from the starter-kit folder, single CUDA GPU):
  python mp2.py params  --lora mix
  python mp2.py predict --prompt fewshot --data validation.csv --output out/base_fewshot_val.csv
  python mp2.py sample  --prompt fewshot --data train.csv --output out/rft            # base-model samples -> SFT data + pass rates
  python mp2.py sft     --prompt fewshot --data out/rft/sft_data.jsonl --output out/sft
  python mp2.py grpo    --prompt fewshot --init_adapter out/sft/adapter --pass_rates out/rft/pass_rates.json --output out/grpo
  python mp2.py evalckpt --prompt fewshot --run out/grpo --data validation.csv --best_output out/val_grpo.csv
  python mp2.py predict --prompt fewshot --adapter $(cat out/grpo/best.txt) --data test.csv --output submission.csv
Round 2 (v2):
  python mp2.py sample  --prompt fewshot --adapter $(cat out/grpo/best.txt) --temperature 1.0 --output out/rft2   # current-model pass rates
  python mp2.py grpo    --prompt fewshot --init_adapter $(cat out/grpo/best.txt) --pass_rates out/rft2/pass_rates.json --G 16 ...
  python mp2.py sft     --prompt fewshot --data out/rft/sft_data.jsonl out/rft2/sft_data.jsonl --output out/sft2       # expert iteration
"""
import argparse, csv, json, math, random, time
from pathlib import Path
from reward import parse_answer, arithmetic_reward, INVALID

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
MAX_NEW_TOKENS = 128          # competition limit for inference

# ---------------------------------------------------------------- prompt (fixed; never uses id/difficulty)
SYSTEM = 'You are a careful arithmetic assistant.'
INSTR = ('Calculate {e}.\n'
         'Do parentheses first, then multiplication, then addition and subtraction.\n'
         'To multiply by a two-digit number, split it into tens and ones.\n'
         'Write one short step per line. The last line must be exactly: FINAL: <integer>')
# v3: finer steps (multiply one digit at a time; optionally add/subtract tens then ones)
INSTR_FINE = ('Calculate {e}.\n'
              'Do parentheses first, then multiplication, then addition and subtraction.\n'
              'To multiply by a two-digit number, multiply by the tens digit and append a zero, '
              'then multiply by the ones digit, then add.\n'
              '{extra}'
              'Write one short step per line. The last line must be exactly: FINAL: <integer>')
EXTRA3 = 'Add or subtract a two-digit number in two steps: first the tens, then the ones.\n'
# Hand-written demonstrations (not training rows), all for 58 * 27 - 39 = 1527.
SHOT_Q = '58 * 27 - 39'
SHOTS = {
    'fewshot':  '58 * 27 = 58 * 20 + 58 * 7 = 1160 + 406 = 1566\n1566 - 39 = 1527\nFINAL: 1527',
    'fewshot2': '58 * 2 = 116, so 58 * 20 = 1160\n58 * 7 = 406\n1160 + 406 = 1566\n1566 - 39 = 1527\nFINAL: 1527',
    'fewshot3': ('58 * 2 = 116, so 58 * 20 = 1160\n58 * 7 = 406\n1160 + 400 = 1560\n1560 + 6 = 1566\n'
                 '1566 - 30 = 1536\n1536 - 9 = 1527\nFINAL: 1527'),
}
SHOT_A = SHOTS['fewshot']

def instruction(expression, prompt):
    if prompt in ('fewshot', 'zeroshot'): return INSTR.format(e=expression)
    return INSTR_FINE.format(e=expression, extra=EXTRA3 if prompt == 'fewshot3' else '')

def build_messages(expression, prompt='fewshot'):
    if prompt == 'starter':
        from reward import messages
        return messages(expression)
    if prompt not in ('zeroshot', *SHOTS): raise ValueError(prompt)
    msgs = [{'role': 'system', 'content': SYSTEM}]
    if prompt in SHOTS:
        msgs += [{'role': 'user', 'content': instruction(SHOT_Q, prompt)},
                 {'role': 'assistant', 'content': SHOTS[prompt]}]
    msgs.append({'role': 'user', 'content': instruction(expression, prompt)})
    return msgs

def chat_text(tok, expression, prompt):
    return tok.apply_chat_template(build_messages(expression, prompt), tokenize=False, add_generation_prompt=True)

# ---------------------------------------------------------------- LoRA presets (all <= 1M params)
ALL = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
LORA_PRESETS = {
    'qv8':  dict(r=8, target_modules=['q_proj', 'v_proj']),                       # starter: 540,672
    'all1': dict(r=1, target_modules=ALL),                                         # 549,888
    'mix':  dict(r=4, target_modules=ALL,                                          # 955,392
                 rank_pattern={'gate_proj': 1, 'up_proj': 1, 'down_proj': 1}),
}

def make_lora(preset):
    from peft import LoraConfig
    p = LORA_PRESETS[preset]; rp = p.get('rank_pattern', {})
    return LoraConfig(task_type='CAUSAL_LM', r=p['r'], lora_alpha=2 * p['r'], target_modules=p['target_modules'],
                      rank_pattern=rp, alpha_pattern={k: 2 * v for k, v in rp.items()},
                      lora_dropout=0.0, bias='none')

# ---------------------------------------------------------------- shared helpers
def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    bf16 = torch.cuda.get_device_capability()[0] >= 8          # T4/V100 -> fp16, A100/L4 -> bf16
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to('cuda')
    return model, tok, bf16

def attach_lora(model, a):
    """Fresh LoRA (preset) or continue from an existing adapter; trainable params kept in fp32."""
    from peft import PeftModel, get_peft_model
    if getattr(a, 'init_adapter', None):
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, make_lora(a.lora))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP
    return model, n

def gpu_stats(start, extra):
    import torch
    s = {'seconds': round(time.monotonic() - start, 1),
         'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
         'gpu': torch.cuda.get_device_name()}
    s.update(extra); return s

def generate(model, tok, rows, prompt, batch, sample=False, k=1, temperature=1.0):
    """Greedy (sample=False, the only mode used for predictions) or sampled completions."""
    import torch
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    gen = dict(max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id, use_cache=True, repetition_penalty=1.0)
    gen.update(dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=k)
               if sample else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
    out = []
    for i in range(0, len(rows), batch):
        b = rows[i:i + batch]
        inputs = tok([chat_text(tok, r['expression'], prompt) for r in b], padding=True,
                     add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(**inputs, **gen)
        new = ids[:, inputs['input_ids'].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for j, t in enumerate(texts):
            row = new[j]
            out.append({'row': b[j // k], 'completion': t,
                        'n_tokens': int((row != tok.pad_token_id).sum()),
                        'finished': bool((row == im_end).any()) or int((row != tok.pad_token_id).sum()) < MAX_NEW_TOKENS})
        if (i // batch) % 10 == 0 or i + batch >= len(rows):
            print(f'  generated {min(i + batch, len(rows))}/{len(rows)} prompts', flush=True)
    return out

def summarize(rows, preds):
    res = {}
    for level in ('all', 'easy', 'medium', 'hard'):
        idx = [i for i, r in enumerate(rows) if level == 'all' or r['difficulty'] == level]
        if idx: res[level] = sum(int(rows[i]['answer']) == preds[i] for i in idx) / len(idx)
    return res

def run_predict(model, tok, rows, a):
    gens = generate(model, tok, rows, a.prompt, a.batch)
    preds, traces = [], []
    for g in gens:
        p = parse_answer(g['completion']); r = g['row']
        preds.append(p)
        traces.append({'id': r['id'], 'expression': r['expression'], 'difficulty': r.get('difficulty'),
                       'answer': int(r['answer']) if 'answer' in r else None, 'prediction': p,
                       'completion': g['completion'], 'n_tokens': g['n_tokens'], 'finished': g['finished']})
    return preds, traces

# ---------------------------------------------------------------- commands
def cmd_params(a):
    model, _, _ = load_base(); attach_lora(model, a)

def cmd_predict(a):
    from peft import PeftModel
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = read_csv(a.data)[:a.limit or None]
    preds, traces = run_predict(model, tok, rows, a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'answer'])
        for r, p in zip(rows, preds): w.writerow([r['id'], p])        # invalid -> sentinel -999999
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    if rows and 'answer' in rows[0]:
        res = summarize(rows, preds); print(json.dumps(res))
        a.output.with_suffix('.metrics.json').write_text(json.dumps(res, indent=2))
    print(f'Saved {len(preds)} predictions to {a.output}')

def cmd_sample(a):
    """Rejection sampling on TRAIN only (frozen base, or a trained adapter via --adapter):
    keep correct, well-formatted samples + per-question pass rates under that model."""
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed)
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval()
    rows = read_csv(a.data)
    torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
    gens = generate(model, tok, rows, a.prompt, a.batch, sample=True, k=a.k, temperature=a.temperature)
    by_id = {}
    for g in gens:
        by_id.setdefault(g['row']['id'], (g['row'], []))[1].append(g)
    pass_rates, sft = {}, []
    for qid, (r, gs) in by_id.items():
        ok = [g['completion'].strip() for g in gs if g['finished'] and parse_answer(g['completion']) == int(r['answer'])]
        pass_rates[qid] = sum(parse_answer(g['completion']) == int(r['answer']) for g in gs) / len(gs)
        for c in sorted(set(ok), key=len)[:a.keep]:                     # shortest distinct correct traces
            sft.append({'id': qid, 'expression': r['expression'], 'difficulty': r['difficulty'], 'completion': c})
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'pass_rates.json').write_text(json.dumps(pass_rates))
    (a.output / 'sft_data.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in sft))
    stats = gpu_stats(start, {'adapter': str(a.adapter), 'k': a.k, 'temperature': a.temperature, 'sft_examples': len(sft),
                              'questions_with_a_correct_sample': sum(v > 0 for v in pass_rates.values())})
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

def cmd_sft(a):
    """Optional warm start: causal-LM loss on completion tokens only.
    Memory-light: micro-batches + logits only for the completion positions (full-vocab logits are the OOM culprit)."""
    import torch, torch.nn.functional as F
    from transformers import set_seed, get_cosine_schedule_with_warmup
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    model, n = attach_lora(model, a)
    data, seen = [], set()
    for path in a.data:                                   # several RFT files can be merged (expert iteration)
        for l in open(path):
            d = json.loads(l)
            if (d['id'], d['completion']) not in seen: seen.add((d['id'], d['completion'])); data.append(d)
    print(f'SFT examples: {len(data)}')
    ex = [(tok(chat_text(tok, d['expression'], a.prompt), add_special_tokens=False)['input_ids'],
           tok(d['completion'] + '<|im_end|>', add_special_tokens=False)['input_ids']) for d in data]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(ex) / a.bs) * a.epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    torch.cuda.reset_peak_memory_stats(); start = time.monotonic(); log = []; step = 0
    model.train()
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(ex)
        for i in range(0, len(ex), a.bs):
            batch = ex[i:i + a.bs]; n_tok = sum(len(c) for _, c in batch); step_loss = 0.0
            for k in range(0, len(batch), a.micro):                      # gradient accumulation
                b = batch[k:k + a.micro]
                L = max(len(p) + len(c) for p, c in b); K = max(len(c) for _, c in b) + 1
                ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100)
                att = torch.zeros((len(b), L), dtype=torch.long)
                for j, (p, c) in enumerate(b):                           # left padding: all sequences end at L-1
                    s = p + c; ids[j, L - len(s):] = torch.tensor(s); att[j, L - len(s):] = 1
                    lab[j, L - len(c):] = torch.tensor(c)
                ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
                pos = (att.cumsum(-1) - 1).clamp(min=0)
                logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K).logits
                # logits at positions L-K..L-1; position t predicts token t+1
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                       lab[:, L - K + 1:].reshape(-1), ignore_index=-100, reduction='sum') / n_tok
                scaler.scale(loss).backward(); step_loss += loss.item()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 10 == 0:
                log.append({'step': step, 'epoch': ep, 'loss': step_loss}); print(log[-1], flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    (a.output / 'history.json').write_text(json.dumps(log, indent=2))
    stats = gpu_stats(start, {'trainable_parameters': n, 'examples': len(ex), 'epochs': a.epochs, 'lr': a.lr,
                              'data': [str(p) for p in a.data], 'init_adapter': str(a.init_adapter)})
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

def cmd_grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    model, n = attach_lora(model, a)
    rows = read_csv(a.data)
    if a.pass_rates and a.drop_solved:                  # all-correct groups give zero advantage -> wasted compute
        pr = json.loads(Path(a.pass_rates).read_text())
        rows = [r for r in rows if pr.get(r['id'], 0.0) < 1.0]
    print(f'GRPO prompts: {len(rows)}')
    ds = Dataset.from_list([{'prompt': build_messages(r['expression'], a.prompt), 'answer': int(r['answer'])} for r in rows])
    cfg = GRPOConfig(
        output_dir=str(a.output), max_steps=a.steps, learning_rate=a.lr,
        lr_scheduler_type='constant_with_warmup', warmup_ratio=0.05,
        per_device_train_batch_size=a.micro, gradient_accumulation_steps=a.accum,   # micro*accum completions / step
        num_generations=a.G, max_prompt_length=512, max_completion_length=MAX_NEW_TOKENS,
        temperature=a.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0,
        beta=a.beta, loss_type=a.loss_type, scale_rewards=a.scale_rewards, mask_truncated_completions=True,
        num_iterations=1, fp16=not bf16, bf16=bf16,
        gradient_checkpointing=a.grad_ckpt, gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False, logging_steps=5, save_strategy='steps', save_steps=a.save_every, save_only_model=True,
        report_to='none', remove_unused_columns=False, seed=a.seed)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds)
    torch.cuda.reset_peak_memory_stats(); start = time.monotonic()
    trainer.train()
    a.output.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = gpu_stats(start, {'trainable_parameters': n, 'steps': a.steps, 'G': a.G,
                              'completions_per_step': a.micro * a.accum, 'prompts_per_step': a.micro * a.accum // a.G,
                              'lr': a.lr, 'beta': a.beta, 'loss_type': a.loss_type, 'lora': a.lora,
                              'init_adapter': str(a.init_adapter), 'prompt': a.prompt, 'seed': a.seed})
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)

def cmd_evalckpt(a):
    """Greedy validation accuracy of every saved checkpoint (for checkpoint selection + training curve)."""
    from peft import PeftModel
    base, tok, _ = load_base()
    ckpts = sorted(a.run.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))
    if (a.run / 'adapter').exists(): ckpts.append(a.run / 'adapter')
    rows = read_csv(a.data); results = []; best = None
    for c in ckpts:
        model = PeftModel.from_pretrained(base, str(c)); model.eval()
        preds, traces = run_predict(model, tok, rows, a)
        res = {'checkpoint': c.name, **summarize(rows, preds)}; results.append(res); print(res)
        if best is None or res['all'] > best[0]['all']: best = (res, preds, traces)
        base = model.unload()
    (a.run / 'ckpt_eval.json').write_text(json.dumps(results, indent=2))
    (a.run / 'best.txt').write_text(str(a.run / best[0]['checkpoint']))
    print('best checkpoint:', best[0])
    if a.best_output:                                   # val predictions of the selected checkpoint
        a.best_output.parent.mkdir(parents=True, exist_ok=True)
        with a.best_output.open('w', newline='') as f:
            w = csv.writer(f); w.writerow(['id', 'answer'])
            for r, p in zip(rows, best[1]): w.writerow([r['id'], p])
        a.best_output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in best[2]))

if __name__ == '__main__':
    P = argparse.ArgumentParser(); S = P.add_subparsers(dest='mode', required=True)
    def common(p, lora=False):
        p.add_argument('--prompt', default='fewshot', choices=['fewshot', 'fewshot2', 'fewshot3', 'zeroshot', 'starter'])
        p.add_argument('--seed', type=int, default=42); p.add_argument('--batch', type=int, default=32)
        if lora:
            p.add_argument('--lora', default='mix', choices=list(LORA_PRESETS))
            p.add_argument('--init_adapter', type=Path)
        return p
    common(S.add_parser('params'), lora=True)
    p = common(S.add_parser('predict')); p.add_argument('--data', type=Path, default=Path('validation.csv'))
    p.add_argument('--adapter', type=Path); p.add_argument('--output', type=Path, default=Path('predictions.csv'))
    p.add_argument('--limit', type=int, default=0)
    p = common(S.add_parser('sample')); p.add_argument('--data', type=Path, default=Path('train.csv'))
    p.add_argument('--output', type=Path, default=Path('out/rft')); p.add_argument('--k', type=int, default=8)
    p.add_argument('--temperature', type=float, default=0.8); p.add_argument('--keep', type=int, default=2)
    p.add_argument('--adapter', type=Path)
    p = common(S.add_parser('sft'), lora=True); p.add_argument('--data', type=Path, nargs='+', default=[Path('out/rft/sft_data.jsonl')])
    p.add_argument('--output', type=Path, default=Path('out/sft')); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--epochs', type=int, default=2); p.add_argument('--bs', type=int, default=16); p.add_argument('--micro', type=int, default=4)
    p = common(S.add_parser('grpo'), lora=True); p.add_argument('--data', type=Path, default=Path('train.csv'))
    p.add_argument('--output', type=Path, default=Path('out/grpo')); p.add_argument('--steps', type=int, default=200)
    p.add_argument('--lr', type=float, default=5e-5); p.add_argument('--G', type=int, default=8)
    p.add_argument('--micro', type=int, default=16); p.add_argument('--accum', type=int, default=4)
    p.add_argument('--temperature', type=float, default=1.0); p.add_argument('--beta', type=float, default=0.0)
    p.add_argument('--loss_type', default='dr_grpo', choices=['grpo', 'bnpo', 'dr_grpo'])
    p.add_argument('--scale_rewards', type=lambda s: s.lower() == 'true', default=False)
    p.add_argument('--grad_ckpt', type=lambda s: s.lower() == 'true', default=True)
    p.add_argument('--pass_rates', type=Path); p.add_argument('--drop_solved', type=lambda s: s.lower() == 'true', default=True)
    p.add_argument('--save_every', type=int, default=50)
    p = common(S.add_parser('evalckpt')); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('validation.csv')); p.add_argument('--best_output', type=Path)
    a = P.parse_args()
    {'params': cmd_params, 'predict': cmd_predict, 'sample': cmd_sample, 'sft': cmd_sft,
     'grpo': cmd_grpo, 'evalckpt': cmd_evalckpt}[a.mode](a)
