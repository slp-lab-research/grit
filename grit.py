"""Minimal single-file GRIT (source-only cross-domain multi-intent detection).

Usage:
  python grit.py --train BlendATIS,BlendSNIPS --reward BlendBanking77 --test BlendCLINC150
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer
from torch.distributions import Bernoulli
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ENCODER_NAME = "sentence-transformers/all-mpnet-base-v2"
LLM_NAME = "Qwen/Qwen3-0.6B"
TOP_M, TOP_STATE_N, MAX_K, GRAPH_K = 20, 12, 3, 5


def set_seed(seed: int = 3407) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Data & Prompt Helpers
# =============================================================================
def _parse_intent(v) -> tuple[str, ...]:
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except Exception:
            return (v,)
    return (v,) if isinstance(v, str) else tuple(map(str, v))


def load_records(data_dir: Path, name: str, split: str) -> list[tuple[str, tuple[str, ...]]]:
    text = (data_dir / f"{name}.json").read_text(encoding="utf-8").strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(l.strip().rstrip(",")) for l in text.splitlines() if l.strip().rstrip(",") not in {"", "[", "]"}]
    items = [(str(r["utterance"]), _parse_intent(r["intent"]), str(r.get("split", "train"))) for r in rows]
    selected = [(u, y) for u, y, s in items if s == split]
    return selected if selected else [(u, y) for u, y, _ in items]


def load_descs(desc_dir: Path, name: str) -> dict[str, list[str]]:
    raw = json.loads((desc_dir / name / "intent_descriptions.json").read_text(encoding="utf-8"))
    raw = raw.get("intents", raw)
    return {str(k): [str(d).strip() for d in (v["descriptions"] if isinstance(v, dict) else v) if str(d).strip()] for k, v in raw.items()}


def make_prompt(tokenizer, dataset: str, utterance: str, intents: list[str], descs: dict[str, list[str]], max_chars: int = 180) -> str:
    clip = lambda s: (s[: max_chars - 3].rstrip() + "...") if len(s := " ".join(s.split())) > max_chars else s
    block = "\n".join(f"{i}. {k}: {clip(descs[k][0])}" for i, k in enumerate(intents, 1))
    msgs = [
        {"role": "system", "content": "You are a precise multi-intent classifier for task-oriented dialogue. Select all and only the candidate intents expressed by the user utterance. Return only a JSON array of exact intent names. Do not explain."},
        {"role": "user", "content": f"Dataset: {dataset}\nCandidate intents:\n{block}\n\nUtterance:\n{utterance}\n\nReturn format example: [\"intent_name\", \"another_intent\"]\nAnswer with only the JSON array."},
    ]
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def parse_llm_output(text: str, candidates: list[str]) -> list[str]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    cand_set, items = set(candidates), None
    for chunk in [cleaned] + [m.group(0) for m in re.finditer(r"\[[\s\S]*?\]", cleaned)]:
        try:
            v = json.loads(chunk)
            if isinstance(v, list):
                items = v
                break
        except Exception:
            pass
    out = list(dict.fromkeys(str(x).strip() for x in (items or []) if str(x).strip() in cand_set))
    return out or [c for c in candidates if c.lower() in cleaned.lower()]


# =============================================================================
# 2. Graph Policy Agent (GPA)
# =============================================================================
class GraphSetPolicyAgent(nn.Module):
    def __init__(self, cand_dim: int, ctx_dim: int, hidden: int = 256, layers: int = 2, drop: float = 0.1) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(cand_dim + ctx_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.self_fc = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.nbr_fc = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1))
        self.thresh = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def encode_nodes(self, cand: torch.Tensor, ctx: torch.Tensor, valid: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        v = valid.float()
        h = self.input(torch.cat([cand, ctx.unsqueeze(1).expand(-1, cand.size(1), -1)], dim=-1)) * v.unsqueeze(-1)
        adj = adj * v.unsqueeze(1) * v.unsqueeze(2)
        adj = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        for sf, nf, ln in zip(self.self_fc, self.nbr_fc, self.norms):
            h = ln(h + self.drop(F.gelu(sf(h) + nf(torch.matmul(adj, h))))) * v.unsqueeze(-1)
        return h

    def forward(self, cand: torch.Tensor, ctx: torch.Tensor, valid: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.encode_nodes(cand, ctx, valid, adj)).squeeze(-1) - self.thresh(ctx)
        return logits.masked_fill(~valid, -1e9)


def _zscore(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)


def _pad(x: torch.Tensor, w: int) -> torch.Tensor:
    return x[:, :w] if x.size(1) >= w else F.pad(x, (0, w - x.size(1)))


def build_domain_bank(descs: dict[str, list[str]], encoder: SentenceTransformer, device: str):
    intents = sorted(descs)
    each = [F.normalize(encoder.encode(descs[k], convert_to_tensor=True, show_progress_bar=False).float().to(device), dim=1) for k in intents]
    means = torch.stack([F.normalize(e.mean(0), dim=0) for e in each])
    sim = (means @ means.T).clamp_min(0.0)
    sim.fill_diagonal_(0.0)
    vals, idx = torch.topk(sim, k=min(GRAPH_K, max(len(intents) - 1, 1)), dim=1)
    graph = torch.zeros_like(sim).scatter_(1, idx, vals)
    graph = torch.maximum(graph, graph.T)
    graph.fill_diagonal_(1.0)
    return intents, each, means, graph


@torch.no_grad()
def make_batch_features(emb: torch.Tensor, labels, bank):
    intents, each, means, graph = bank
    dev, bsz, n_cls = means.device, emb.size(0), len(intents)
    u = F.normalize(emb.to(dev).float(), dim=1)
    raw_mean = u @ means.T
    raw_max = torch.stack([(u @ e.T).max(dim=1).values for e in each], dim=1)
    pool = torch.maximum(_zscore(raw_mean), _zscore(raw_max))

    tm = min(TOP_M, n_cls)
    top_idx = torch.topk(pool, k=tm, dim=1).indices
    valid = torch.ones(bsz, tm, dtype=torch.bool, device=dev)
    if tm < TOP_M:
        top_idx = F.pad(top_idx, (0, TOP_M - tm), value=0)
        valid = F.pad(valid, (0, TOP_M - tm), value=False)
    vf = valid.float()

    # Context features: score statistics + normalized utterance embedding
    z = _zscore(pool)
    p = torch.softmax(z, dim=1)
    tc = min(max(TOP_STATE_N, MAX_K + 1), n_cls)
    tz, ti = torch.topk(z, k=tc, dim=1)
    tp = p.gather(1, ti)
    gaps = _pad(tz[:, : MAX_K + 1], MAX_K + 1)
    ent = -(p * (p + 1e-8).log()).sum(1, keepdim=True) / math.log(max(n_cls, 2))
    std = pool.std(1, keepdim=True, unbiased=False).clamp_min(1e-8)
    rng = pool.max(1, keepdim=True).values - pool.min(1, keepdim=True).values
    clog = torch.full((bsz, 1), math.log(float(n_cls + 1)), device=dev)
    ctx = torch.cat([_pad(tz, TOP_STATE_N), _pad(tp, TOP_STATE_N), gaps[:, :1] - gaps[:, 1:], gaps[:, :-1] - gaps[:, 1:], ent, tp[:, :1], std, rng, clog, _pad(tp[:, :MAX_K].cumsum(1), MAX_K), u], dim=1)

    # 11-dim candidate features
    def stats(s):
        zs = _zscore(s)
        ps = torch.softmax(zs, dim=1)
        t = zs.gather(1, top_idx)
        return t, ps.gather(1, top_idx), zs.max(1, keepdim=True).values - t

    pz, pp, pg = stats(pool)
    mz, mp, mg = stats(raw_mean)
    xz, xp, xg = stats(raw_max)
    rank = (torch.arange(TOP_M, device=dev, dtype=torch.float32) / max(TOP_M - 1, 1)).unsqueeze(0).expand(bsz, -1)
    cand = torch.stack([pool.gather(1, top_idx), pz, pp, mz, xz, mp, xp, rank, pg, mg, xg], dim=-1) * vf.unsqueeze(-1)

    sub_adj = graph[top_idx].gather(2, top_idx.unsqueeze(1).expand(-1, TOP_M, -1)) * vf.unsqueeze(1) * vf.unsqueeze(2)
    adj = torch.maximum(sub_adj, torch.eye(TOP_M, device=dev).unsqueeze(0) * vf.unsqueeze(1) * vf.unsqueeze(2))

    idx_map = {k: i for i, k in enumerate(intents)}
    gold = torch.zeros(bsz, n_cls, device=dev)
    for i, ys in enumerate(labels):
        for y in ys:
            if y in idx_map:
                gold[i, idx_map[y]] = 1.0
    return pool, top_idx, gold, cand, ctx, valid, adj


def sample_f1(pred: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    tp = (pred * gold).sum(1)
    pr, rc = tp / pred.sum(1).clamp_min(1.0), tp / gold.sum(1).clamp_min(1.0)
    return (2 * pr * rc) / (pr + rc + 1e-8)


def logits_to_multihot(logits: torch.Tensor, top_idx: torch.Tensor, valid: torch.Tensor, n_cls: int) -> torch.Tensor:
    v_logits = logits.masked_fill(~valid, -1e9)
    keep = (torch.sigmoid(v_logits) >= 0.5) & valid
    if keep.size(1) > MAX_K:
        cap = torch.zeros_like(keep).scatter_(1, torch.topk(v_logits, k=MAX_K, dim=1).indices, True)
        keep &= cap
    empty = keep.sum(1).eq(0)
    if bool(empty.any()):
        keep[empty, v_logits.argmax(1)[empty]] = True
    return torch.zeros(logits.size(0), n_cls, device=logits.device).scatter_(1, top_idx, keep.float())


def _node_ssl(agent, cand, ctx, valid, adj, top_idx):
    bsz, tm, _ = adj.shape
    up = torch.triu(torch.ones(tm, tm, dtype=torch.bool, device=adj.device), 1)
    ku = (torch.rand(bsz, tm, tm, device=adj.device) >= 0.15) & up
    keep = ku | ku.transpose(1, 2) | torch.eye(tm, dtype=torch.bool, device=adj.device).unsqueeze(0)
    vf = valid.float()
    aug = torch.maximum(adj * keep.float() * vf.unsqueeze(1) * vf.unsqueeze(2), torch.diag_embed(vf))
    m = valid.reshape(-1)
    if int(m.sum()) <= 1:
        return cand.sum() * 0.0
    za = F.normalize(agent.encode_nodes(cand, ctx, valid, adj).reshape(-1, agent.head[0].in_features)[m], dim=-1)
    zb = F.normalize(agent.encode_nodes(cand, ctx, valid, aug).reshape(-1, agent.head[0].in_features)[m], dim=-1)
    ids = top_idx.reshape(-1)[m]
    pos = ids.unsqueeze(1).eq(ids.unsqueeze(0)).float()
    nce = lambda lg, p: (-(lg - lg.logsumexp(1, keepdim=True)) * p).sum(1).div(p.sum(1).clamp_min(1.0))[p.sum(1) > 0].mean()
    return 0.5 * (nce(za @ zb.T / 0.1, pos) + nce(zb @ za.T / 0.1, pos.T))


def train_gpa(data_dir: Path, desc_dir: Path, train_ds: list[str], reward_ds: list[str], encoder: SentenceTransformer, device: str, s1_epochs: int, s2_epochs: int):
    banks = {d: build_domain_bank(load_descs(desc_dir, d), encoder, device) for d in set(train_ds + reward_ds)}

    def loader(ds_list, split, shuffle):
        out = {}
        for d in ds_list:
            recs = load_records(data_dir, d, split)
            embs = encoder.encode([u for u, _ in recs], batch_size=128, convert_to_tensor=True, show_progress_bar=False).cpu().float()
            out[d] = DataLoader(list(zip(embs, [y for _, y in recs])), batch_size=128, shuffle=shuffle, collate_fn=lambda b: (torch.stack([x[0] for x in b]), [x[1] for x in b]))
        return out

    s1_tr, s1_dv = loader(train_ds, "train", True), loader(train_ds, "dev", False)
    s2_tr, s2_dv = loader(reward_ds, "train", True), loader(reward_ds, "dev", False)

    ctx_dim = (2 * TOP_STATE_N + 3 * MAX_K + 5) + int(encoder.get_sentence_embedding_dimension())
    agent = GraphSetPolicyAgent(11, ctx_dim).to(device)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-4, weight_decay=1e-4)

    @torch.no_grad()
    def eval_f1(loaders):
        agent.eval()
        tot, n = 0.0, 0
        for d, ld in loaders.items():
            for embs, ys in ld:
                _, ti, gold, cand, ctx, valid, adj = make_batch_features(embs, ys, banks[d])
                pred = logits_to_multihot(agent(cand, ctx, valid, adj), ti, valid, gold.size(1))
                tot += float(sample_f1(pred, gold).sum())
                n += gold.size(0)
        return tot / max(n, 1)

    # Stage 1: Weighted BCE + Node Contrastive Warmup
    best, best_f1, stale = None, -1.0, 0
    for ep in range(1, s1_epochs + 1):
        agent.train()
        for d, ld in s1_tr.items():
            for embs, ys in ld:
                _, ti, gold, cand, ctx, valid, adj = make_batch_features(embs, ys, banks[d])
                vf = valid.float()
                gt = gold.gather(1, ti) * vf
                logits = agent(cand, ctx, valid, adj)
                w = 1.0 + gt * 2.0  # pos_weight = 3.0
                bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * w * vf).sum() / (w * vf).sum().clamp_min(1.0)
                loss = bce + 0.01 * _node_ssl(agent, cand, ctx, valid, adj, ti)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
        f1 = eval_f1(s1_dv)
        print(f"[GPA S1] ep={ep} dev_f1={f1:.4f}")
        if f1 > best_f1 + 1e-4:
            best_f1, stale, best = f1, 0, {k: v.cpu().clone() for k, v in agent.state_dict().items()}
        else:
            stale += 1
            if stale >= 5:
                break
    if best:
        agent.load_state_dict(best)

    # Stage 2: REINFORCE++ Set Policy
    best, best_f1, stale = None, -1.0, 0
    total_steps = max(sum(len(l) for l in s2_tr.values()), 1)
    for ep in range(1, s2_epochs + 1):
        agent.train()
        step = 0
        for d, ld in s2_tr.items():
            for embs, ys in ld:
                ent_c = max(0.001, 0.02 - 0.019 * (((ep - 1) + step / total_steps) / max(s2_epochs, 1)))
                step += 1
                with torch.no_grad():
                    _, ti, gold, cand, ctx, valid, adj = make_batch_features(embs, ys, banks[d])
                    vf = valid.float()
                    dist0 = Bernoulli(logits=agent(cand, ctx, valid, adj))
                    act = dist0.sample() * vf
                    old_lp = (dist0.log_prob(act) * vf).sum(1)
                    pred = torch.zeros_like(gold).scatter_(1, ti, act).clamp_max(1.0)
                    rew = sample_f1(pred, gold) + 0.1 * pred.eq(gold).all(1).float()
                    adv = (rew - rew.mean()) / (rew.std(unbiased=False) + 1e-8) if rew.numel() > 1 else rew * 0.0
                    gt = gold.gather(1, ti) * vf
                for _ in range(2):
                    logits = agent(cand, ctx, valid, adj)
                    dist = Bernoulli(logits=logits)
                    ratio = ((dist.log_prob(act) * vf).sum(1) - old_lp).exp()
                    pol_loss = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    ent = ((dist.entropy() * vf).sum(1) / vf.sum(1).clamp_min(1.0)).mean()
                    bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * vf).sum() / vf.sum().clamp_min(1.0)
                    loss = pol_loss - ent_c * ent + 0.1 * bce
                    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 1.0); opt.step()
        f1 = eval_f1(s2_dv)
        print(f"[GPA S2] ep={ep} reward_dev_f1={f1:.4f}")
        if f1 > best_f1 + 1e-4:
            best_f1, stale, best = f1, 0, {k: v.cpu().clone() for k, v in agent.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    if best:
        agent.load_state_dict(best)
    return agent.eval()


# =============================================================================
# 3. Qwen3-0.6B LoRA SFT
# =============================================================================
def train_sft(data_dir: Path, desc_dir: Path, sft_ds: list[str], device: str, epochs: int = 1):
    tok = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side, tok.truncation_side = "right", "left"

    examples = []
    eos = tok.eos_token or ""
    for d in sft_ds:
        descs = load_descs(desc_dir, d)
        intents = sorted(descs)
        for u, ys in load_records(data_dir, d, "train"):
            p_ids = tok(make_prompt(tok, d, u, intents, descs, 180), add_special_tokens=False).input_ids
            a_ids = tok(json.dumps(list(ys), ensure_ascii=False) + eos, add_special_tokens=False).input_ids[:8191]
            p_ids = p_ids[-(8192 - len(a_ids)) :]
            ids = p_ids + a_ids
            examples.append({"input_ids": torch.tensor(ids), "labels": torch.tensor([-100] * len(p_ids) + a_ids), "attention_mask": torch.ones(len(ids), dtype=torch.long)})
    random.shuffle(examples)

    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=dtype, trust_remote_code=True).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=dtype, trust_remote_code=True).to(device)
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    total_upd = max(math.ceil(len(examples) / 8) * epochs, 1)
    warmup = int(total_upd * 0.03)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if warmup and s < warmup else max(0.0, 1.0 - (s - warmup) / max(total_upd - warmup, 1)))
    ctx = torch.autocast("cuda", dtype=dtype) if device.startswith("cuda") else nullcontext()

    for ep in range(1, epochs + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        for step, ex in enumerate(tqdm(examples, desc=f"[SFT] ep {ep}"), 1):
            batch = {k: v.unsqueeze(0).to(device) for k, v in ex.items()}
            with ctx:
                (model(**batch).loss / 8).backward()
            if step % 8 == 0 or step == len(examples):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model.eval(), tok


# =============================================================================
# 4. Graph-Policy Set Verifier & Target Evaluation
# =============================================================================
def verify_set(ours: list[str], qwen: list[str], top: list[str], probs: dict[str, float], pools: dict[str, float]) -> list[str]:
    rank = {k: i for i, k in enumerate(top)}
    order = lambda xs: sorted(dict.fromkeys(xs), key=lambda k: rank.get(k, 10**9))[:MAX_K]
    by_agent = sorted(top, key=lambda k: probs[k], reverse=True)

    cands: list[list[str]] = []
    def add(xs):
        o = order(xs)
        if o and o not in cands:
            cands.append(o)
        return len(cands) >= 8

    groups = (
        [ours, qwen, ours + qwen, [x for x in ours if x in set(qwen)]]
        + [g for k in range(1, MAX_K + 1) for g in (by_agent[:k], top[:k])]
        + [qwen + [x for x in by_agent if x not in set(qwen)], [x for x in ours if probs[x] >= 0.35]]
        + [list(c) for sz in range(1, MAX_K + 1) for c in combinations(by_agent[:5], sz)]
    )
    for grp in groups:
        if add(grp):
            break
    backstop = qwen[:MAX_K] if (qwen and set(qwen) <= set(top) and set(ours) & set(qwen)) else ours[:MAX_K]
    if backstop:
        cands.append(backstop)

    q_set, top8 = set(qwen), top[:8]
    def score(lbls):
        s = set(lbls)
        ag = sum(probs[k] for k in s) / len(s) - sum(max(probs[k] - 0.5, 0.0) for k in top8 if k not in s)
        pl = sum(pools[k] for k in s) / len(s)
        sf = (len(s & q_set) / len(q_set) - 0.15 * len(s - q_set) / len(s) + (0.2 if s == q_set else 0.0)) if q_set else 0.0
        return 0.5 * ag + 1.5 * pl + 2.75 * sf - 3.25 * abs(len(lbls) - max(len(qwen), 1))

    return order(max(cands, key=lambda c: (score(c), -len(c)))) if cands else (qwen or ours or top[:1])[:MAX_K]


@torch.no_grad()
def evaluate_grit(data_dir: Path, desc_dir: Path, test_ds: str, agent, sft_model, tok, encoder, device: str):
    descs = load_descs(desc_dir, test_ds)
    bank = build_domain_bank(descs, encoder, device)
    intents = bank[0]
    recs = load_records(data_dir, test_ds, "test")
    embs = encoder.encode([u for u, _ in recs], batch_size=128, convert_to_tensor=True, show_progress_bar=False).cpu().float()

    tok.padding_side, tok.truncation_side = "left", "left"
    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
    ctx_ac = torch.autocast("cuda", dtype=dtype) if device.startswith("cuda") else nullcontext()

    f1_sum = exact_sum = tp_sum = fp_sum = fn_sum = 0.0
    per_cls = {k: [0.0, 0.0, 0.0] for k in intents}
    safe_f1 = lambda tp, fp, fn: (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    for i in tqdm(range(0, len(recs), 128), desc=f"[GRIT infer] {test_ds}"):
        b_recs = recs[i : i + 128]
        pool, ti, gold, cand, ctx, valid, adj = make_batch_features(embs[i : i + 128], [y for _, y in b_recs], bank)
        logits = agent(cand, ctx, valid, adj)
        gpa_mh = logits_to_multihot(logits, ti, valid, len(intents))
        probs_t = torch.sigmoid(logits.masked_fill(~valid, -1e9))
        pools_t = pool.gather(1, ti)

        for j, (utt, y_gold) in enumerate(b_recs):
            v = valid[j].cpu()
            idxs = ti[j].cpu()[v].tolist()
            top = [intents[k] for k in idxs]
            ours = [intents[k] for k in gpa_mh[j].cpu().nonzero().flatten().tolist()]
            probs = dict(zip(top, probs_t[j].cpu()[v].tolist()))
            pools = dict(zip(top, pools_t[j].cpu()[v].tolist()))

            enc = tok(make_prompt(tok, test_ds, utt, top, descs, 150), return_tensors="pt", truncation=True, max_length=4096).to(device)
            with ctx_ac:
                gen = sft_model.generate(**enc, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            qwen = parse_llm_output(raw, top)[:MAX_K] or top[:1]
            pred = set(verify_set(ours, qwen, top, probs, pools))
            gset = set(y_gold) & set(intents)

            tp, fp, fn = len(gset & pred), len(pred - gset), len(gset - pred)
            f1_sum += safe_f1(tp, fp, fn); exact_sum += float(pred == gset)
            tp_sum += tp; fp_sum += fp; fn_sum += fn
            for k in gset | pred:
                per_cls[k][0 if (k in gset and k in pred) else (1 if k in pred else 2)] += 1.0

    n = max(len(recs), 1)
    macro = np.mean([safe_f1(*v) for v in per_cls.values() if v[0] + v[2] > 0] or [0.0])
    print(f"\n[{test_ds}] sample_f1={f1_sum/n:.4f} micro_f1={safe_f1(tp_sum,fp_sum,fn_sum):.4f} macro_f1={macro:.4f} exact_match={exact_sum/n:.4f} n={len(recs)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="Comma-separated GPA Stage-1 train datasets")
    p.add_argument("--reward", required=True, help="Comma-separated GPA Stage-2 reward datasets")
    p.add_argument("--test", required=True, help="Unseen target test dataset")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--desc-dir", type=Path, default=Path("descriptions"))
    p.add_argument("--s1-epochs", type=int, default=100)
    p.add_argument("--s2-epochs", type=int, default=300)
    p.add_argument("--sft-epochs", type=int, default=1)
    p.add_argument("--save-dir", type=Path, default=None, help="Optional directory to save trained GPA & LoRA weights")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_seed()
    train_ds = [x.strip() for x in args.train.split(",") if x.strip()]
    reward_ds = [x.strip() for x in args.reward.split(",") if x.strip()]
    sft_ds = list(dict.fromkeys(train_ds + reward_ds))

    encoder = SentenceTransformer(ENCODER_NAME, device=args.device)
    agent = train_gpa(args.data_dir, args.desc_dir, train_ds, reward_ds, encoder, args.device, args.s1_epochs, args.s2_epochs)
    sft_model, tok = train_sft(args.data_dir, args.desc_dir, sft_ds, args.device, args.sft_epochs)
    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(agent.state_dict(), args.save_dir / "gpa.pt")
        sft_model.save_pretrained(args.save_dir / "lora_adapter")
        tok.save_pretrained(args.save_dir / "lora_adapter")
    evaluate_grit(args.data_dir, args.desc_dir, args.test, agent, sft_model, tok, encoder, args.device)


if __name__ == "__main__":
    main()
