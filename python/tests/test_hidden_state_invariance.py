from __future__ import annotations

import torch

from sts2_rl.action_mask import ACTION_COUNT, action_mask_bytes, build_action_mask
from sts2_rl.features import FEATURE_DIM, FeatureBatch, MAX_TOKENS, extract_features
from sts2_rl.model import EntityTokenTransformer, ModelConfig
from sts2_rl.observation import encode_observation
import fixture_support as fs


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().numpy().tobytes()


def _batch(obs) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    features: FeatureBatch = extract_features(obs)
    tensors = {name: tensor.unsqueeze(0) for name, tensor in features.to_tensors().items()}
    action_mask = torch.tensor(build_action_mask(obs), dtype=torch.bool).unsqueeze(0)
    return tensors, action_mask


def _model() -> EntityTokenTransformer:
    torch.manual_seed(20261218)
    model = EntityTokenTransformer(ModelConfig(dropout=0.0))
    model.eval()
    return model


def test_csharp_frames_are_hidden_state_invariant_and_match_python(
    csharp_fixture_frames: dict[str, bytes],
) -> None:
    csharp_a = csharp_fixture_frames["world_a"]
    csharp_b = csharp_fixture_frames["world_b"]
    csharp_mutated = csharp_fixture_frames["visible_mutation"]

    assert csharp_a == csharp_b
    assert csharp_mutated != csharp_a

    python_a = encode_observation(fs.materialize_visible(fs.create_world_a()))
    python_b = encode_observation(fs.materialize_visible(fs.create_world_b()))
    python_mutated = encode_observation(fs.create_visible_mutation())

    assert python_a == python_b
    assert python_a == csharp_a, "Python frame must be byte-identical to the C# frame"
    assert python_mutated == csharp_mutated
    assert python_mutated != python_a

    # Also verify C# and Python action masks are byte-identical!
    python_mask_bytes = action_mask_bytes(build_action_mask(fs.materialize_visible(fs.create_world_a())))
    assert python_mask_bytes == csharp_fixture_frames["world_a_mask"]


def test_hidden_state_invariance_python_features_and_final_network_tensors(
    csharp_fixture_frames: dict[str, bytes],
) -> None:
    world_a = fs.materialize_visible(fs.create_world_a())
    world_b = fs.materialize_visible(fs.create_world_b())
    mutated = fs.create_visible_mutation()

    # Layer 1: C# binary frame bytes (and cross-language equality).
    frame_a = encode_observation(world_a)
    frame_b = encode_observation(world_b)
    assert frame_a == frame_b == csharp_fixture_frames["world_a"]

    # Layer 2: Python deterministic entity features.
    features_a = extract_features(world_a)
    features_b = extract_features(world_b)
    assert features_a == features_b
    assert features_a.feature_bytes() == features_b.feature_bytes()

    tensors_a, mask_a = _batch(world_a)
    tensors_b, mask_b = _batch(world_b)
    assert torch.equal(mask_a, mask_b)
    assert tuple(tensors_a["token_features"].shape) == (1, MAX_TOKENS, FEATURE_DIM)
    for name in tensors_a:
        assert _tensor_bytes(tensors_a[name]) == _tensor_bytes(tensors_b[name]), name

    # Layer 3: final neural network tensors (validation logits + value).
    model = _model()
    with torch.no_grad():
        output_a = model(**tensors_a, action_mask=mask_a)
        output_b = model(**tensors_b, action_mask=mask_b)

    assert torch.equal(output_a.logits, output_b.logits)
    assert torch.equal(output_a.value, output_b.value)
    assert _tensor_bytes(output_a.logits) == _tensor_bytes(output_b.logits)
    assert _tensor_bytes(output_a.value) == _tensor_bytes(output_b.value)
    assert output_a.logits.shape == (1, ACTION_COUNT)
    assert output_a.value.shape == (1,)
    assert bool(torch.isfinite(output_a.logits[mask_a]).all())
    assert bool(torch.isneginf(output_a.logits[~mask_a]).all())
    assert bool(torch.isfinite(output_a.value).all())

    # Positive control: a visible-only change must propagate through every layer.
    frame_mutated = encode_observation(mutated)
    assert frame_mutated != frame_a
    features_mutated = extract_features(mutated)
    assert features_mutated.feature_bytes() != features_a.feature_bytes()
    tensors_mutated, mask_mutated = _batch(mutated)
    assert _tensor_bytes(tensors_mutated["token_features"]) != _tensor_bytes(tensors_a["token_features"])
    with torch.no_grad():
        output_mutated = model(**tensors_mutated, action_mask=mask_mutated)
    assert _tensor_bytes(output_mutated.logits) != _tensor_bytes(output_a.logits)
