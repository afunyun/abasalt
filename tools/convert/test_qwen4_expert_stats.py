"""Tests for tools/convert/qwen4_expert_stats.py: streaming parity against transformers' Qwen4MoeTextModel,
sharded PLE n-gram lookup, per-expert FP8 dequantization, multi-pass macro-batching and checkpoint.expert_stats."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers.models.qwen4_moe import configuration_qwen4_moe as Q4C
from transformers.models.qwen4_moe import modeling_qwen4_moe as Q4M

import checkpoint as C
import qwen4_expert_stats as S


def _tiny_config():
    return Q4C.Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=6,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=4,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=None,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        dtype="bfloat16",
    )


def _reference_stats(model, seqs, device):
    """Run full Qwen4MoeTextModel one unpadded sequence at a time and collect exact reference stats."""
    tc = model.config
    E, H, FF, K = tc.num_experts, tc.hidden_size, tc.moe_intermediate_size, tc.num_experts_per_tok
    acc = {}
    hooks = []
    for l, layer in enumerate(model.layers):
        acc[l] = [
            torch.zeros(E, H, dtype=torch.float64, device=device),
            torch.zeros(E, FF, dtype=torch.float64, device=device),
            torch.zeros(E, dtype=torch.float64, device=device),
            torch.zeros(H, H, dtype=torch.float32, device=device),
            torch.zeros(FF, FF, dtype=torch.float32, device=device),
            torch.zeros(E, FF, FF, dtype=torch.float32, device=device),
        ]

        def make_hook(l, mod):
            def hook(_m, args):
                x_bf16 = args[0].reshape(-1, H)
                x = x_bf16.float()
                _, _, fid = mod.gate(x_bf16)
                fid_flat = fid.reshape(-1)
                xr = x.repeat_interleave(K, 0)
                s = acc[l]
                s[0].index_add_(0, fid_flat, (xr * xr).double())
                s[2].index_add_(0, fid_flat, torch.ones_like(fid_flat, dtype=torch.float64))
                s[3] += K * (x.t() @ x)
                for e in range(E):
                    tok_idx = (fid == e).nonzero(as_tuple=True)[0]
                    if tok_idx.numel() == 0:
                        continue
                    xe = x_bf16[tok_idx]
                    gu = F.linear(xe, mod.experts.gate_up_proj[e])
                    g, u = gu.float().chunk(2, dim=-1)
                    h = F.silu(g) * u
                    s[1][e] += (h * h).sum(0).double()
                    hh = h.t() @ h
                    s[4] += hh
                    s[5][e] += hh
            return hook

        hooks.append(layer.mlp.register_forward_pre_hook(make_hook(l, layer.mlp)))

    with torch.no_grad():
        for seq in seqs:
            ids = torch.tensor([seq], dtype=torch.long, device=device)
            model(input_ids=ids, use_cache=False)

    for h in hooks:
        h.remove()

    out = {}
    for l, s in acc.items():
        for k, v in zip(("x2", "h2", "n", "cx", "ch", "hh"), s):
            out[f"{k}_{l}"] = v.cpu().numpy()
    return out


def _save_checkpoint(model, out_dir, sharded_ple=False, per_expert_fp8=False, prefix="model.language_model."):
    os.makedirs(out_dir, exist_ok=True)
    tc = model.config
    # Save config in multimodal wrapper form when prefix is model.language_model.
    cfg_dict = tc.to_dict()
    if prefix == "model.language_model.":
        full_cfg = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": cfg_dict}
    else:
        full_cfg = cfg_dict
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(full_cfg, f)

    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out_tensors = {}
    E, FF = tc.num_experts, tc.moe_intermediate_size
    for k, v in sd.items():
        if sharded_ple and k.endswith("ple.ple_embedding.ngram_embedding.weight"):
            parts = tc.split_ngram_parts
            rows = v.shape[0] // parts
            base = k[:-len(".weight")]
            for p in range(parts):
                out_tensors[f"{prefix}{base}.shard_{p}.weight"] = v[p * rows:(p + 1) * rows].contiguous()
            continue
        if per_expert_fp8 and (k.endswith("mlp.experts.gate_up_proj") or k.endswith("mlp.experts.down_proj")):
            base = k.rsplit(".", 1)[0]
            if k.endswith("gate_up_proj"):
                for e in range(E):
                    for role, mat in (("gate_proj", v[e, :FF]), ("up_proj", v[e, FF:])):
                        sc = (mat.float().abs().max() / 448.0).clamp_min(1e-8)
                        q = (mat.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                        out_tensors[f"{prefix}{base}.{e}.{role}.weight"] = q
                        out_tensors[f"{prefix}{base}.{e}.{role}.weight_scale_inv"] = torch.tensor([[sc.item()]], dtype=torch.float32)
            else:
                for e in range(E):
                    mat = v[e]
                    sc = (mat.float().abs().max() / 448.0).clamp_min(1e-8)
                    q = (mat.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    out_tensors[f"{prefix}{base}.{e}.down_proj.weight"] = q
                    out_tensors[f"{prefix}{base}.{e}.down_proj.weight_scale_inv"] = torch.tensor([[sc.item()]], dtype=torch.float32)
            continue
        out_tensors[f"{prefix}{k}"] = v.contiguous()

    sf_name = "model-00001-of-00001.safetensors"
    save_file(out_tensors, os.path.join(out_dir, sf_name))
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: sf_name for k in out_tensors}}, f)


class TestQwen4ExpertStats(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tc = _tiny_config()
        self.tc._attn_implementation = "sdpa"
        self.model = Q4M.Qwen4MoeTextModel(self.tc).to(dtype=torch.bfloat16, device=self.device).eval()
        # Keep non-persistent RoPE inv_freq in FP32, matching from_pretrained
        self.model.rotary_emb = Q4M.Qwen4MoeTextRotaryEmbedding(config=self.tc).to(self.device)
        # Varied sequence lengths to exercise right-padding inside micro-batches
        rng = np.random.default_rng(42)
        self.seqs = [rng.integers(3, 250, size=L).tolist() for L in (17, 23, 19, 31, 12, 29, 24, 15)]

    def _assert_stats_close(self, got, ref, rtol=2e-2, scale_atol=1e-3):
        for l in range(self.tc.num_hidden_layers):
            np.testing.assert_array_equal(got[f"n_{l}"], ref[f"n_{l}"])
            for k in ("x2", "h2", "cx", "ch", "hh"):
                a, b = got[f"{k}_{l}"], ref[f"{k}_{l}"]
                atol = max(1e-5, scale_atol * float(np.abs(b).max()))
                np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)

    def test_streaming_matches_reference_and_validates(self):
        ref = _reference_stats(self.model, self.seqs, self.device)
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt")
            _save_checkpoint(self.model, ckpt, sharded_ple=True)
            # Single-sequence streaming matches full Qwen4MoeTextModel to float32 reduction precision
            got_bs1 = S.collect_stats(ckpt, self.seqs, device=self.device, batch_tokens=1, verbose=False)
            self._assert_stats_close(got_bs1, ref, rtol=1e-4, scale_atol=1e-5)

            # Right-padded micro-batched streaming matches within BF16 GEMM rounding
            got = S.collect_stats(ckpt, self.seqs, device=self.device, batch_tokens=64, verbose=False)
            self._assert_stats_close(got, ref)

            # Multi-pass macro-batching must match single-pass identically
            got_multi = S.collect_stats(ckpt, self.seqs, device=self.device, batch_tokens=64, ram_gib=1e-5, verbose=False)
            for k in got:
                np.testing.assert_allclose(got_multi[k], got[k], rtol=1e-6, atol=1e-6)

            # checkpoint.expert_stats must accept the written .npz cleanly
            npz = os.path.join(td, "stats.npz")
            np.savez(npz, **got)
            gu_w, dn_w, corrs, hh_list = C.expert_stats(
                npz, self.tc.num_hidden_layers, self.tc.num_experts, self.tc.hidden_size, self.tc.moe_intermediate_size
            )
            self.assertEqual(len(gu_w), self.tc.num_hidden_layers)
            self.assertEqual(len(corrs), self.tc.num_hidden_layers)
            self.assertEqual(len(hh_list), self.tc.num_hidden_layers)

    def test_unsharded_ple_and_text_prefix(self):
        ref = _reference_stats(self.model, self.seqs, self.device)
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt_text")
            _save_checkpoint(self.model, ckpt, sharded_ple=False, prefix="model.")
            got = S.collect_stats(ckpt, self.seqs, device=self.device, batch_tokens=64, verbose=False)
            self._assert_stats_close(got, ref)

    def test_per_expert_fp8_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt_fp8")
            _save_checkpoint(self.model, ckpt, sharded_ple=True, per_expert_fp8=True)
            got = S.collect_stats(ckpt, self.seqs, device=self.device, batch_tokens=64, verbose=False)
            npz = os.path.join(td, "stats_fp8.npz")
            np.savez(npz, **got)
            gu_w, dn_w, corrs, hh_list = C.expert_stats(
                npz, self.tc.num_hidden_layers, self.tc.num_experts, self.tc.hidden_size, self.tc.moe_intermediate_size
            )
            self.assertEqual(len(gu_w), self.tc.num_hidden_layers)
            # Layer 0 input x2 is before expert weights, so must match BF16 reference on layer 0
            ref = _reference_stats(self.model, self.seqs, self.device)
            np.testing.assert_allclose(got["x2_0"], ref["x2_0"], rtol=2e-2, atol=2e-2)
            np.testing.assert_array_equal(got["n_0"], ref["n_0"])


if __name__ == "__main__":
    unittest.main()
