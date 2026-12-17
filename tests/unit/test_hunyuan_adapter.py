import pytest
import torch

from img2print.adapters.hunyuan3d_2mv import dinov2_keys_v5

# the models group, not installed in CI
transformers = pytest.importorskip("transformers")
Dinov2Config, Dinov2Model = transformers.Dinov2Config, transformers.Dinov2Model


def test_dinov2_v4_checkpoint_keys_load_into_v5_and_match() -> None:
    """Build the old (transformers 4) key layout from a v5 model, convert it back, and check
    the SwiGLU split reproduces silu(first half) * second half."""
    torch.manual_seed(0)
    cfg = Dinov2Config(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4, use_swiglu_ffn=True,
        image_size=28, patch_size=14,
    )  # fmt: skip
    model = Dinov2Model(cfg).eval()
    new = model.state_dict()
    old = {}
    for k, v in new.items():
        k_old = (k.replace(".attention.q_proj.", ".attention.attention.query.")
                 .replace(".attention.k_proj.", ".attention.attention.key.")
                 .replace(".attention.v_proj.", ".attention.attention.value.")
                 .replace(".attention.o_proj.", ".attention.output.dense.")
                 .replace(".mlp.down_proj.", ".mlp.weights_out."))  # fmt: skip
        if ".mlp.up_proj." in k:
            continue
        if ".mlp.gate_proj." in k:
            up = new[k.replace("gate_proj", "up_proj")]
            k_old, v = k.replace("gate_proj", "weights_in"), torch.cat([v, up])
        old[k_old] = v
    converted = dinov2_keys_v5(old)
    assert set(converted) == set(new)
    other = Dinov2Model(cfg).eval()
    other.load_state_dict(converted)
    x = torch.randn(1, 3, 28, 28)
    with torch.no_grad():
        assert torch.allclose(model(x).last_hidden_state, other(x).last_hidden_state)
    # the old fused layer: silu(first half) * second half
    mlp = model.encoder.layer[0].mlp
    w = old["encoder.layer.0.mlp.weights_in.weight"]
    b = old["encoder.layer.0.mlp.weights_in.bias"]
    h = torch.randn(2, 32)
    x1, x2 = (h @ w.T + b).chunk(2, dim=-1)
    ref = torch.nn.functional.silu(x1) * x2
    assert torch.allclose(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h), ref, atol=1e-6)
