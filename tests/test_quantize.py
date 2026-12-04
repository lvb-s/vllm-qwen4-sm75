"""Checks tools/quantize_nvfp4.py against brute-force references (CPU, no GPU needed).

    python3 tests/test_quantize.py [bf16-snapshot-dir]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import quantize_nvfp4 as q  # noqa: E402

GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def unpack(packed):
    lo, hi = packed & 0xF, packed >> 4
    codes = torch.stack((lo, hi), -1).flatten(-2)
    return GRID[(codes & 7).long()] * torch.where((codes & 8) > 0, -1.0, 1.0)


def dequant_nvfp4(packed, scale, scale_2):
    v = unpack(packed)
    s = scale.to(torch.float32).repeat_interleave(q.NVFP4_GROUP, -1)
    return v * s * scale_2


def test_codes_are_nearest():
    x = torch.linspace(-6, 6, 20001)
    codes = q._e2m1_codes(x)
    got = GRID[(codes & 7).long()] * torch.where((codes & 8) > 0, -1.0, 1.0)
    signed = torch.cat([-GRID.flip(0), GRID])
    err_got = (got - x).abs()
    err_best = (signed[None, :] - x[:, None]).abs().amin(1)
    assert torch.all(err_got <= err_best + 1e-6), "E2M1 rounding is not nearest"


def test_roundtrip(w):
    packed, scale, scale_2 = q.nvfp4(w, w.abs().amax())
    assert packed.dtype == torch.uint8 and packed.shape == (w.shape[0], w.shape[1] // 2)
    assert scale.dtype == torch.float8_e4m3fn and scale.shape == (w.shape[0], w.shape[1] // 16)
    r = dequant_nvfp4(packed, scale, scale_2)
    rel = ((r - w).norm() / w.norm()).item()
    assert rel < 0.12, rel
    return rel


def test_fp8_block(w):
    qw, s = q.fp8_block(w)
    r = qw.to(torch.float32) * s.to(torch.float32).repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]
    rel = ((r - w).norm() / w.norm()).item()
    assert rel < 0.04, rel
    return rel


def test_convert_shard():
    """End to end through save_file: a fused expert tensor plus a pass-through tensor."""
    import tempfile

    from safetensors import safe_open
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
        experts = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        norm = "model.language_model.layers.0.input_layernorm.weight"
        save_file({experts: torch.randn(2, 64, 32, dtype=torch.bfloat16), norm: torch.ones(32, dtype=torch.bfloat16)},
                  os.path.join(src, "s.safetensors"))
        keys, size = q.convert_shard(src, dst, "s.safetensors", [experts, norm], {}, 1)
        prefix = "model.language_model.layers.0.mlp.experts.1.up_proj"
        with safe_open(os.path.join(dst, "s.safetensors"), "pt") as fh:
            assert fh.get_tensor(f"{prefix}.weight").shape == (32, 16)
            assert fh.get_tensor(f"{prefix}.weight_scale").dtype == torch.float8_e4m3fn
            assert fh.get_tensor(f"{prefix}.input_scale").item() == 1.0
            assert fh.get_tensor(norm).dtype == torch.bfloat16
        assert q.convert_shard(src, dst, "s.safetensors", [experts, norm], {}, 1) == (keys, size), "resume"


def main():
    torch.manual_seed(0)
    test_codes_are_nearest()
    test_convert_shard()
    w = torch.randn(512, 2048) * 0.02
    w[3, 100] = 0.9  # an outlier must not break other blocks
    print("nvfp4 gaussian rel err", round(test_roundtrip(w), 4))
    print("fp8 block gaussian rel err", round(test_fp8_block(w), 4))
    if len(sys.argv) > 1:
        import json
        from safetensors import safe_open

        src = sys.argv[1]
        wmap = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
        k = "model.language_model.layers.3.mlp.experts.gate_up_proj"
        with safe_open(os.path.join(src, wmap[k]), "pt") as fh:
            t = fh.get_slice(k)[0:4].to(torch.float32)
        for e in range(4):
            print(f"expert {e} gate_up nvfp4 rel err", round(test_roundtrip(t[e]), 4))
    print("ok")


if __name__ == "__main__":
    main()
