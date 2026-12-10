"""The routed experts' input statistics of a Qwen4-MoE checkpoint, for convert.py --expert-stats.
  qwen4_expert_stats.py --model FP8_OR_BF16_DIR --data DATA_DIR --out STATS.npz [--chat N] [--multi N] [--code N]

Streams the checkpoint one decoder layer at a time on the GPU through transformers' Qwen4MoeTextDecoderLayer over
calibration conversations, keeping the PLE n-gram table mmap'd on the host and inter-layer activations in host RAM.
Per layer l:
  x2_l [experts, hidden]  sum of x^2 over the tokens routed to each expert (its gate and up input)
  h2_l [experts, ff]      sum of h^2, h = silu(x Wg^T) * (x Wu^T) (its down input; block-FP8 dequantized when the
                          checkpoint is Qwen's FP8 release)
  n_l [experts]           the tokens routed to each expert
  cx_l [hidden, hidden]   sum of x x^T over every routed (token, expert) pair
  ch_l [ff, ff]           sum of h h^T over the same pairs
  hh_l [experts, ff, ff]  each expert's own sum of h h^T
Routing is the router's top-k. DATA_DIR holds the calibration sets, none of them the quality suite's:
smoltalk/data/all/test-*.parquet (HuggingFaceTB/smoltalk, chat), aya/data/train-*.parquet (CohereForAI/aya_dataset,
its non-English rows) and sc2/data/train-*.parquet (bigcode/self-oss-instruct-sc2-exec-filter-50k, code). Each
conversation is rendered with the checkpoint's chat template (reasoning off) and cut at 4096 tokens. Needs torch,
transformers (with qwen4_moe), safetensors, pandas, pyarrow (or fastparquet) and numpy.
"""
import argparse
import gc
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q4M

MAXLEN = 4096
BLOCK = 128          # Qwen's FP8 release: one weight_scale_inv per 128 x 128 block


def conversations(data, n_chat, n_multi, n_code):
    out = []
    if n_chat > 0:
        df = pd.read_parquet(glob.glob(f"{data}/smoltalk/data/all/test-*.parquet")[0]).sample(frac=1, random_state=1)
        for m in df["messages"][:n_chat]:
            out.append([{"role": x["role"], "content": x["content"]} for x in m if x["role"] in ("user", "assistant", "system")])
    if n_multi > 0:
        df = pd.read_parquet(glob.glob(f"{data}/aya/data/train-*.parquet")[0])
        df = df[(df["language_code"] != "eng") & (df["targets"].str.len() >= 200)].sample(frac=1, random_state=2)
        for r in df.head(n_multi).itertuples():
            out.append([{"role": "user", "content": r.inputs}, {"role": "assistant", "content": r.targets}])
    if n_code > 0:
        df = pd.read_parquet(glob.glob(f"{data}/sc2/data/train-*.parquet")[0]).sample(frac=1, random_state=3)
        for r in df.head(n_code).itertuples():
            out.append([{"role": "user", "content": r.instruction}, {"role": "assistant", "content": r.response}])
    return out


def _available_ram_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        return 16 << 30


def _weight_map(model_dir):
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path) as f:
            return json.load(f)["weight_map"]
    single = "model.safetensors"
    with safe_open(os.path.join(model_dir, single), "pt") as f:
        return {k: single for k in f.keys()}


def _deq(w, s, dtype=torch.bfloat16):
    if s is None:
        return w.to(dtype) if w.is_floating_point() and w.dtype != dtype else w
    s = s.float().repeat_interleave(BLOCK, 0)[:w.shape[0]].repeat_interleave(BLOCK, 1)[:, :w.shape[1]]
    return (w.float() * s).to(dtype)


class _ShardedNgramEmbedding(nn.Module):
    """Zero-copy CPU mmap lookup over sharded (or single) PLE n-gram embedding tables."""

    def __init__(self, shards, scales, files):
        super().__init__()
        self._files = files          # keep safetensors mmap handles alive for the layer's lifetime
        self.shards = shards
        self.scales = scales
        self.rows_per_shard = shards[0].shape[0]
        self.dim = shards[0].shape[1]
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device="cpu"), persistent=False)

    def forward(self, ids):
        orig_shape = ids.shape
        flat = ids.cpu().reshape(-1)
        out = torch.empty((flat.numel(), self.dim), dtype=torch.bfloat16)
        sidx = flat // self.rows_per_shard
        lidx = flat % self.rows_per_shard
        order = torch.argsort(sidx)
        l_sorted = lidx[order]
        cnt = torch.bincount(sidx, minlength=len(self.shards)).tolist()
        pos = 0
        for s, c in enumerate(cnt):
            if not c:
                continue
            rows = l_sorted[pos:pos + c]
            vals = self.shards[s][rows]
            sc = self.scales[s]
            if sc is not None:
                if sc.ndim == 0:
                    vals = (vals.float() * sc.float()).to(torch.bfloat16)
                elif sc.ndim == 1:
                    vals = (vals.float() * sc[rows // BLOCK if sc.shape[0] < self.shards[s].shape[0] else rows].float()[:, None]).to(torch.bfloat16)
                else:
                    r_sc = sc[rows // BLOCK if sc.shape[0] < self.shards[s].shape[0] else rows].float()
                    r_sc = r_sc.repeat_interleave(BLOCK, 1)[:, :self.dim]
                    vals = (vals.float() * r_sc).to(torch.bfloat16)
            elif vals.dtype != torch.bfloat16:
                vals = vals.to(torch.bfloat16)
            out[order[pos:pos + c]] = vals
            pos += c
        return out.view(*orig_shape, self.dim)


def _load_layer(model_dir, wmap, prefix, tc, l, device):
    with torch.device("meta"):
        layer = Q4M.Qwen4MoeTextDecoderLayer(tc, l)
    lp = f"{prefix}layers.{l}."
    dev_str = str(device)
    files = {}

    def get_t(key, dev=dev_str):
        fname = wmap[key]
        ck = (fname, dev)
        if ck not in files:
            files[ck] = safe_open(os.path.join(model_dir, fname), "pt", device=dev)
        return files[ck].get_tensor(key)

    sd = {}
    shard_keys = []
    per_expert = {}
    exp_re = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    for k in wmap:
        if not k.startswith(lp) or k.endswith("_scale_inv"):
            continue
        rel = k[len(lp):]
        if "ngram_embedding.shard_" in rel:
            shard_keys.append((int(rel.split("shard_")[1].split(".")[0]), k))
            continue
        if rel == "ple.ple_embedding.ngram_embedding.weight":
            shard_keys.append((0, k))
            continue
        m = exp_re.fullmatch(rel)
        if m:
            per_expert[(int(m.group(1)), m.group(2))] = k
            continue
        sc_key = k + "_scale_inv"
        t = get_t(k)
        sd[rel] = _deq(t, get_t(sc_key) if sc_key in wmap else None) if t.is_floating_point() else t

    if per_expert:
        E, H, FF = tc.num_experts, tc.hidden_size, tc.moe_intermediate_size
        gu = torch.empty((E, 2 * FF, H), dtype=torch.bfloat16, device=device)
        dn = torch.empty((E, H, FF), dtype=torch.bfloat16, device=device)
        for e in range(E):
            gk = per_expert[(e, "gate_proj")]
            uk = per_expert[(e, "up_proj")]
            dk = per_expert[(e, "down_proj")]
            gu[e, :FF] = _deq(get_t(gk), get_t(gk + "_scale_inv") if (gk + "_scale_inv") in wmap else None)
            gu[e, FF:] = _deq(get_t(uk), get_t(uk + "_scale_inv") if (uk + "_scale_inv") in wmap else None)
            dn[e] = _deq(get_t(dk), get_t(dk + "_scale_inv") if (dk + "_scale_inv") in wmap else None)
        sd["mlp.experts.gate_up_proj"] = gu
        sd["mlp.experts.down_proj"] = dn

    res = layer.load_state_dict(sd, strict=False, assign=True)
    if shard_keys:
        shard_keys.sort()
        cpu_files = {}
        shards, scales = [], []
        for _, k in shard_keys:
            fname = wmap[k]
            if fname not in cpu_files:
                cpu_files[fname] = safe_open(os.path.join(model_dir, fname), "pt", device="cpu")
            shards.append(cpu_files[fname].get_tensor(k))
            sc_key = k + "_scale_inv"
            if sc_key in wmap:
                sf = wmap[sc_key]
                if sf not in cpu_files:
                    cpu_files[sf] = safe_open(os.path.join(model_dir, sf), "pt", device="cpu")
                scales.append(cpu_files[sf].get_tensor(sc_key))
            else:
                scales.append(None)
        layer.ple.ple_embedding.ngram_embedding = _ShardedNgramEmbedding(shards, scales, cpu_files)
        expected_missing = {"ple.ple_embedding.ngram_embedding.weight"}
    else:
        expected_missing = set()

    missing = set(res.missing_keys) - expected_missing
    if missing or res.unexpected_keys:
        raise RuntimeError(f"layer {l}: missing={sorted(missing)} unexpected={res.unexpected_keys}")
    return layer.eval()


def _make_microbatches(token_seqs, batch_tokens, pad_id):
    """Sort sequences by length and pack into right-padded micro-batches within batch_tokens."""
    ordered = sorted((s for s in token_seqs if len(s) > 0), key=len, reverse=True)
    batches = []
    i, n = 0, len(ordered)
    while i < n:
        max_len = len(ordered[i])
        max_bs = max(1, batch_tokens // max_len)
        chunk = ordered[i:i + max_bs]
        i += len(chunk)
        bs = len(chunk)
        ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((bs, max_len), dtype=torch.long)
        for row, seq in enumerate(chunk):
            L = len(seq)
            ids[row, :L] = torch.tensor(seq, dtype=torch.long)
            mask[row, :L] = 1
        batches.append((ids, mask))
    return batches


def _pack_macrobatches(microbatches, bytes_per_token, max_ram_bytes):
    """Group micro-batches into macro-batches whose activation buffers fit in max_ram_bytes."""
    macros, cur, cur_bytes = [], [], 0
    for mb in microbatches:
        mb_bytes = mb[0].numel() * bytes_per_token
        if cur and cur_bytes + mb_bytes > max_ram_bytes:
            macros.append(cur)
            cur, cur_bytes = [], 0
        cur.append(mb)
        cur_bytes += mb_bytes
    if cur:
        macros.append(cur)
    return macros


def _run_experts_and_collect(experts_mod, hidden_states, top_k_index, top_k_weights, valid_mask, acc):
    """Fused routed-expert forward (BF16) that accumulates (x2, h2, n, cx, hh) over valid tokens."""
    E = experts_mod.num_experts
    K = top_k_index.shape[1]
    gu_w = experts_mod.gate_up_proj
    dn_w = experts_mod.down_proj
    act_fn = experts_mod.act_fn

    if valid_mask is not None and not valid_mask.all():
        valid_idx = valid_mask.nonzero(as_tuple=True)[0]
        x_bf16 = hidden_states.index_select(0, valid_idx)
        fid = top_k_index.index_select(0, valid_idx)
        tw = top_k_weights.index_select(0, valid_idx)
    else:
        valid_idx = None
        x_bf16 = hidden_states
        fid = top_k_index
        tw = top_k_weights

    M = x_bf16.shape[0]
    if M == 0:
        return torch.zeros_like(hidden_states)

    x_f = x_bf16.float()
    x2, h2, n, cx, hh = acc
    cx.addmm_(x_f.t(), x_f, beta=1.0, alpha=float(K))

    fid_flat = fid.reshape(-1)
    tw_flat = tw.reshape(-1)
    tok_flat = torch.arange(M, device=x_bf16.device).repeat_interleave(K)

    order = torch.argsort(fid_flat)
    tok_s = tok_flat.index_select(0, order)
    tw_s = tw_flat.index_select(0, order)
    cnt_t = torch.bincount(fid_flat, minlength=E)
    n += cnt_t.double()
    cnt = cnt_t.tolist()

    out_valid = torch.zeros_like(x_bf16)
    pos = 0
    for e, c in enumerate(cnt):
        if c == 0:
            continue
        t_e = tok_s[pos:pos + c]
        w_e = tw_s[pos:pos + c]
        pos += c
        xe_bf16 = x_bf16.index_select(0, t_e)
        xe_f = xe_bf16.float()
        x2[e] += (xe_f * xe_f).sum(0).double()
        gu = F.linear(xe_bf16, gu_w[e])
        gate_b, up_b = gu.chunk(2, dim=-1)
        h_bf16 = act_fn(gate_b) * up_b
        h = act_fn(gate_b.float()) * up_b.float()
        h2[e] += (h * h).sum(0).double()
        hh[e].addmm_(h.t(), h)
        out_e = F.linear(h_bf16, dn_w[e]) * w_e.unsqueeze(-1)
        out_valid.index_add_(0, t_e, out_e)

    if valid_idx is None:
        return out_valid
    out = torch.zeros_like(hidden_states)
    out.index_copy_(0, valid_idx, out_valid)
    return out


class _StatsExperts(nn.Module):
    """Cycle-free wrapper around Qwen4MoeTextExperts that runs the fused forward and accumulates stats."""

    def __init__(self, experts_mod, acc):
        super().__init__()
        self.experts = experts_mod
        self.acc = acc
        self.mask = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _run_experts_and_collect(self.experts, hidden_states, top_k_index, top_k_weights, self.mask, self.acc)


def collect_stats(model_dir, token_seqs, device="cuda", batch_tokens=4096, ram_gib=0.0, verbose=True):
    """Stream model_dir layer-by-layer over token_seqs and return the stats dict for np.savez."""
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    tc._attn_implementation = "sdpa"
    E, H, FF, L = tc.num_experts, tc.hidden_size, tc.moe_intermediate_size, tc.num_hidden_layers
    eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
    if eos is None:
        eos = 0

    wmap = _weight_map(model_dir)
    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in wmap else "model."
    dev = torch.device(device)

    microbatches = _make_microbatches(token_seqs, batch_tokens, eos)
    bytes_per_token = tc.hc_count * H * 2
    stats_bytes = L * (E * H * 8 + E * FF * 8 + E * 8 + H * H * 4 + FF * FF * 4 + E * FF * FF * 4)
    if ram_gib > 0:
        max_ram_bytes = int(ram_gib * (1 << 30))
    else:
        avail = _available_ram_bytes()
        max_ram_bytes = max(4 << 30, int(0.5 * max(0, avail - stats_bytes)))
    macrobatches = _pack_macrobatches(microbatches, bytes_per_token, max_ram_bytes)
    if verbose:
        total_padded = sum(ids.numel() for ids, _ in microbatches)
        total_real = sum(int(mask.sum().item()) for _, mask in microbatches)
        print(f"{len(microbatches)} micro-batches across {len(macrobatches)} pass(es), "
              f"padding overhead {100.0 * (total_padded - total_real) / max(1, total_real):.1f}%, "
              f"act budget {max_ram_bytes / (1 << 30):.1f} GiB", flush=True)

    # Accumulate across macro-batches on CPU (each layer's arrays are only created once needed)
    cpu_acc = {}
    emb_key = f"{prefix}embed_tokens.weight"
    with safe_open(os.path.join(model_dir, wmap[emb_key]), "pt", device="cpu") as ef:
        emb_w = ef.get_tensor(emb_key).to(torch.bfloat16)

    rotary = Q4M.Qwen4MoeTextRotaryEmbedding(config=tc).to(dev)
    t_all = time.time()

    with torch.no_grad():
        for m_idx, mbs in enumerate(macrobatches):
            act_bufs = [F.embedding(ids, emb_w).repeat(1, 1, tc.hc_count) for ids, _ in mbs]
            for l in range(L):
                t0 = time.time()
                layer = _load_layer(model_dir, wmap, prefix, tc, l, dev)
                acc = (
                    torch.zeros(E, H, dtype=torch.float64, device=dev),
                    torch.zeros(E, FF, dtype=torch.float64, device=dev),
                    torch.zeros(E, dtype=torch.float64, device=dev),
                    torch.zeros(H, H, dtype=torch.float32, device=dev),
                    torch.zeros(E, FF, FF, dtype=torch.float32, device=dev),
                )
                stats_experts = _StatsExperts(layer.mlp.experts, acc)
                layer.mlp.experts = stats_experts
                is_ple = layer.ple is not None
                is_linear = layer.layer_type == "linear_attention"

                for b_idx, (ids_cpu, mask_cpu) in enumerate(mbs):
                    B, T = ids_cpu.shape
                    x = act_bufs[b_idx].to(dev)
                    all_valid = bool(mask_cpu.all().item())
                    mask_dev = None if all_valid else mask_cpu.to(dev)
                    stats_experts.mask = None if all_valid else mask_dev.reshape(-1).bool()
                    dummy = x[:, :, :H]
                    pos = torch.arange(T, device=dev).view(1, 1, -1).expand(3, B, -1)
                    pe = rotary(dummy, pos)
                    am = None if is_linear else Q4M.create_compression_mask(tc, dummy, mask_dev)
                    cm = Q4M.create_recurrent_attention_mask(tc, dummy, mask_dev) if (is_linear or is_ple) else None
                    if is_ple:
                        ple_ids = ids_cpu.to(dev)
                        if cm is not None:
                            ple_ids = torch.where(cm.bool(), ple_ids, eos)
                    else:
                        ple_ids = None
                    y = layer(x, position_embeddings=pe, attention_mask=am, conv_mask=cm, ple_input_ids=ple_ids)
                    act_bufs[b_idx].copy_(y)
                    del x, y, dummy, pos, pe, am, cm, mask_dev, ple_ids

                ch_l = acc[4].sum(0)
                vals = (acc[0].cpu().numpy(), acc[1].cpu().numpy(), acc[2].cpu().numpy(),
                        acc[3].cpu().numpy(), ch_l.cpu().numpy(), acc[4].cpu().numpy())
                if l not in cpu_acc:
                    cpu_acc[l] = list(vals)
                else:
                    for j, v in enumerate(vals):
                        cpu_acc[l][j] += v

                del stats_experts, layer, acc, ch_l
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                if verbose:
                    tag = f"pass {m_idx + 1}/{len(macrobatches)} " if len(macrobatches) > 1 else ""
                    print(f"{tag}layer {l + 1:2d}/{L} ({tc.layer_types[l]:16s}) {time.time() - t0:5.1f}s", flush=True)
            del act_bufs
            gc.collect()

    if verbose:
        print(f"prefill and statistics {time.time() - t_all:.0f}s", flush=True)

    out = {}
    for l in range(L):
        for k, v in zip(("x2", "h2", "n", "cx", "ch", "hh"), cpu_acc[l]):
            out[f"{k}_{l}"] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat", type=int, default=1200)
    ap.add_argument("--multi", type=int, default=800)
    ap.add_argument("--code", type=int, default=600)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--ram-gib", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    token_seqs = []
    for c in conversations(a.data, a.chat, a.multi, a.code):
        ids = tok.apply_chat_template(c, tokenize=True, add_generation_prompt=False, reasoning_effort="off")
        ids = list(ids["input_ids"] if isinstance(ids, dict) else ids)[:MAXLEN]
        if ids:
            token_seqs.append(ids)
    print(f"{len(token_seqs)} conversations, {sum(len(s) for s in token_seqs)} tokens", flush=True)

    out = collect_stats(a.model, token_seqs, device=a.device, batch_tokens=a.batch_tokens, ram_gib=a.ram_gib)
    np.savez(a.out, **out)
    L = sum(1 for k in out if k.startswith("n_"))
    n = np.stack([out[f"n_{l}"] for l in range(L)])
    print(f"routed tokens per expert: min {n.min():.0f}, median {np.median(n):.0f}, max {n.max():.0f}")


if __name__ == "__main__":
    main()
