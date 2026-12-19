from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from sts2_rl.action_mask import build_action_mask
from sts2_rl.features import FEATURE_DIM, MAX_TOKENS, N_TOKEN_TYPES, extract_features
from sts2_rl.model import EntityTokenTransformer, ModelConfig
import fixture_support as fs


def _bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().numpy().tobytes()


def _inputs():
    obs = fs.create_visible_base()
    features = extract_features(obs)
    tensors = {name: tensor.unsqueeze(0) for name, tensor in features.to_tensors().items()}
    mask = torch.tensor(build_action_mask(obs), dtype=torch.bool).unsqueeze(0)
    return features, tensors, mask


def test_model_parameter_budget_and_shapes() -> None:
    torch.manual_seed(20261218)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    count = model.parameter_count()
    assert 4_000_000 <= count <= 12_000_000, count
    assert model.config.d_model == 256
    assert model.config.n_layers == 4
    assert model.config.n_heads == 4
    assert model.config.feature_dim == FEATURE_DIM == 100
    assert model.config.n_token_types == N_TOKEN_TYPES == 14
    assert model.config.max_seq_len == MAX_TOKENS == 640
    assert model.config.action_dim == 539


def test_model_uses_sdpa_and_shared_trunk_entity_pointer_heads() -> None:
    torch.manual_seed(7)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    source = (Path(__file__).resolve().parents[1] / "sts2_rl" / "model.py").read_text(
        encoding="utf-8"
    )
    assert "F.scaled_dot_product_attention" in source
    assert "self.entity_embedding" in source
    assert "self.card_query" in source and "self.enemy_target_key" in source
    assert "self.option_head" in source and "self.value_head" in source
    # Single trunk only: no separate actor/critic encoders exist.
    children = {name for name, _ in model.named_children()}
    assert {
        "feature_proj",
        "entity_embedding",
        "type_embedding",
        "owner_embedding",
        "slot_embedding",
        "subtype_embedding",
        "blocks",
        "final_norm",
        "card_query",
        "enemy_target_key",
        "option_head",
        "value_head",
    } <= children
    assert not any("critic" in name or "actor" in name for name in children)


def test_action_masking_advisor_probabilities_and_deterministic_eval_output() -> None:
    torch.manual_seed(20261218)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    model.eval()
    _, tensors, action_mask = _inputs()

    with torch.no_grad():
        first = model(**tensors, action_mask=action_mask)
        second = model(**tensors, action_mask=action_mask)

    assert first.logits.shape == (1, 539)
    assert first.value.shape == (1,)
    assert first.win_logit is not None and first.post_hp_logit is not None and first.rem_floors_logit is not None
    assert 0.0 <= float(first.win_probability()[0].item()) <= 1.0
    assert 0.0 <= float(first.predicted_post_hp_ratio()[0].item()) <= 1.0
    assert 0.0 <= float(first.predicted_remaining_floors()[0].item()) <= 60.0
    assert bool(torch.isfinite(first.logits[action_mask]).all())
    assert bool(torch.isneginf(first.logits[~action_mask]).all())
    assert bool(torch.isfinite(first.value).all())
    assert _bytes(first.logits) == _bytes(second.logits)
    assert _bytes(first.value) == _bytes(second.value)

    probabilities = first.action_probabilities()
    assert bool((probabilities[~action_mask] == 0).all())
    assert abs(float(probabilities[action_mask].sum()) - 1.0) < 1e-5


def test_padded_and_truncated_inputs_produce_identical_tensors() -> None:
    torch.manual_seed(20261218)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    model.eval()
    features, tensors, action_mask = _inputs()
    n = features.token_count
    truncated = {
        "token_features": tensors["token_features"][:, :n, :],
        "token_type": tensors["token_type"][:, :n],
        "primary_id": tensors["primary_id"][:, :n],
        "secondary_id": tensors["secondary_id"][:, :n],
        "tertiary_id": tensors["tertiary_id"][:, :n],
        "owner_id": tensors["owner_id"][:, :n],
        "slot_id": tensors["slot_id"][:, :n],
        "subtype_id": tensors["subtype_id"][:, :n],
        "token_mask": torch.ones((1, n), dtype=torch.bool),
        "hand_token_idx": tensors["hand_token_idx"],
        "potion_token_idx": tensors["potion_token_idx"],
        "enemy_token_idx": tensors["enemy_token_idx"],
        "ally_token_idx": tensors["ally_token_idx"],
        "option_token_idx": tensors["option_token_idx"],
    }
    with torch.no_grad():
        padded_out = model(**tensors, action_mask=action_mask)
        truncated_out = model(**truncated, action_mask=action_mask)
    assert torch.equal(padded_out.logits, truncated_out.logits)
    assert torch.equal(padded_out.value, truncated_out.value)
    assert _bytes(padded_out.logits) == _bytes(truncated_out.logits)


def test_ppo_style_backward_is_finite() -> None:
    torch.manual_seed(20261218)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    model.train()
    _, tensors, action_mask = _inputs()

    output = model(**tensors, action_mask=action_mask)
    log_probs = F.log_softmax(output.logits, dim=-1)
    valid_indices = torch.nonzero(action_mask[0], as_tuple=False).flatten()
    selected = log_probs[0, valid_indices]
    loss = -(selected.mean() + 0.5 * output.value.mean())
    loss.backward()

    checked = 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert bool(torch.isfinite(parameter.grad).all())
            checked += 1
    assert checked > 20
    assert bool(torch.isfinite(loss))


def test_invalid_model_configs_rejected() -> None:
    for config in (
        ModelConfig(d_model=250, n_heads=4),
        ModelConfig(max_seq_len=MAX_TOKENS + 1),
        ModelConfig(dropout=1.0),
        ModelConfig(dropout=-0.1),
    ):
        try:
            EntityTokenTransformer(config)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid ModelConfig was accepted")


def test_4m_preset_and_scalar_to_hl_gauss_migration(tmp_path) -> None:
    from sts2_rl.model_config import MODEL_PRESETS, project_scalar_value_head_to_hl_gauss
    from sts2_rl.ppo import ExponentialMovingAverage, PPOConfig, save_checkpoint
    from sts2_rl.train.cli import parse_train_args
    from sts2_rl.train.setup import init_train_state, load_init_weights_compatible

    # 1. 4m preset matches SpireNet 4m scale (~3.5M-4.5M params) and runs cleanly.
    cfg_4m = MODEL_PRESETS["4m"]
    assert cfg_4m.d_model == 224 and cfg_4m.n_layers == 4 and cfg_4m.ffn_dim == 1024
    m_4m = EntityTokenTransformer(cfg_4m)
    assert 3_000_000 <= m_4m.parameter_count() <= 4_800_000

    # 2. Exponential-family Gaussian projection preserves scalar critic values within < 0.01 across [-0.3, 2.3].
    torch.manual_seed(7)
    w_s = torch.randn((1, 32), dtype=torch.float32) * 0.08
    b_s = torch.tensor([0.35], dtype=torch.float32)
    w_d, b_d = project_scalar_value_head_to_hl_gauss(w_s, b_s, v_min=-0.5, v_max=2.5, num_bins=51)
    centers = torch.linspace(-0.5, 2.5, 51, dtype=torch.float32)
    ctx = torch.randn((64, 32), dtype=torch.float32)
    v_scalar = (ctx @ w_s.T + b_s).squeeze(-1)
    mask_interior = (v_scalar >= -0.3) & (v_scalar <= 2.3)
    assert bool(mask_interior.any())
    v_dist = (torch.softmax(ctx @ w_d.T + b_d, dim=-1) * centers).sum(dim=-1)
    max_err = float((v_dist[mask_interior] - v_scalar[mask_interior]).abs().max().item())
    assert max_err < 0.01

    # 3. End-to-end --resume --migrate-hlgauss preserves policy logits bit-for-bit and value within < 0.01.
    _, inp, amask = _inputs()

    scalar_cfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16,
        dropout=0.0, value_bins=1, value_symlog=False,
    )
    m_scalar = EntityTokenTransformer(scalar_cfg).eval()
    with torch.no_grad():
        m_scalar.value_head.weight.mul_(0.1)
        m_scalar.value_head.bias.fill_(0.25)
        pv_before = m_scalar(**inp, action_mask=amask)

    # Also test load_init_weights_compatible direct projection.
    dist_cfg = ModelConfig(
        d_model=32, n_layers=1, n_heads=2, ffn_dim=64, pointer_dim=16,
        dropout=0.0, value_bins=51, value_min=-0.5, value_max=2.5, value_symlog=False,
    )
    m_dist = EntityTokenTransformer(dist_cfg).eval()
    load_init_weights_compatible(m_dist, m_scalar.state_dict(), src_model_config={"value_bins": 1, "value_symlog": False})
    with torch.no_grad():
        pv_after = m_dist(**inp, action_mask=amask)
    assert torch.allclose(pv_before.logits, pv_after.logits, atol=1e-6)
    assert abs(float(pv_before.value.item()) - float(pv_after.value.item())) < 0.01

    # Save scalar checkpoint with populated Adam state and resume with --migrate-hlgauss.
    opt = torch.optim.AdamW(m_scalar.parameters(), lr=1e-4)
    m_scalar.train()
    pv_tr = m_scalar(**inp, action_mask=amask)
    (pv_tr.value.pow(2).mean() + pv_tr.logits[amask].mean() * 0.0).backward()
    opt.step()
    m_scalar.eval()
    with torch.no_grad():
        pv_saved = m_scalar(**inp, action_mask=amask)

    ckpt_path = tmp_path / "scalar.pt"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_checkpoint(
        ckpt_path,
        model=m_scalar,
        ema=ExponentialMovingAverage(m_scalar, decay=0.998),
        optimizer=opt,
        ppo_config=PPOConfig(use_bf16=False),
        update_count=10,
        total_env_steps=1000,
        episodes_completed=5,
        seed_cursor=5,
        best_eval_score=10.0,
    )
    args = parse_train_args([
        "--recipe", "spirenet",
        "--run-dir", str(run_dir),
        "--resume", str(ckpt_path),
        "--migrate-hlgauss",
        "--device", "cpu",
        "--no-bf16",
    ])
    st = init_train_state(args, ("IRONCLAD",), torch.device("cpu"))
    assert st.model.config.value_bins == 51 and not st.model.config.value_symlog
    st.model.eval()
    with torch.no_grad():
        pv_migrated = st.model(**inp, action_mask=amask)
    assert torch.allclose(pv_saved.logits, pv_migrated.logits, atol=1e-6)
    assert abs(float(pv_saved.value.item()) - float(pv_migrated.value.item())) < 0.01

