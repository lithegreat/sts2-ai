"""Cross-language parity test: PyTorch EntityTokenTransformer vs pure-C# .NET 9 SIMD S2AiModel."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_rl.action_mask import ACTION_COUNT, build_action_mask
from sts2_rl.export_model import export_model_to_s2m
from sts2_rl.features import extract_features
from sts2_rl.model import EntityTokenTransformer, ModelConfig
from sts2_rl.observation import decode_observation
from sts2_rl.ppo import collate_feature_batches

REPO_ROOT = Path(__file__).resolve().parents[2]
CSHARP_TESTS_CSPROJ = REPO_ROOT / "tests" / "Sts2Rl.Tests" / "Sts2Rl.Tests.csproj"


@pytest.mark.parametrize("dtype,tol", [("fp32", 2e-4), ("fp16", 3e-2)])
def test_csharp_simd_matches_pytorch_entity_pointer_model(
    tmp_path: Path, dtype: str, tol: float
) -> None:
    torch.manual_seed(12345)
    model = EntityTokenTransformer(ModelConfig())
    model.eval()

    frame_path = tmp_path / "obs.bin"
    s2m_path = tmp_path / f"model_{dtype}.s2m"
    export_model_to_s2m(model, s2m_path, dtype=dtype)

    proc = subprocess.run(
        [
            "dotnet",
            "run",
            "--project",
            str(CSHARP_TESTS_CSPROJ),
            "-c",
            "Release",
            "--",
            "--infer-s2m",
            str(s2m_path),
            str(frame_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cs = json.loads(proc.stdout.strip().splitlines()[-1])

    obs = decode_observation(frame_path.read_bytes())
    feat = extract_features(obs)
    mask = build_action_mask(obs)
    inputs = collate_feature_batches([feat], [mask], device="cpu")
    amask = inputs.pop("action_mask")

    with torch.no_grad():
        pv = model(**inputs, action_mask=amask)
        py_value = float(pv.value[0].item())
        py_logits = pv.logits[0].numpy()
        py_probs = pv.action_probabilities(temperature=1.0)[0].numpy()

    max_prob_diff = float(np.max(np.abs(np.asarray(cs["probs"], dtype=np.float32) - py_probs)))
    print(f"\n[{dtype}] C# SIMD latency={cs['latency_ms']:.2f}ms | val_diff={abs(cs['value'] - py_value):.2e} | max_prob_diff={max_prob_diff:.2e}")

    assert abs(cs["value"] - py_value) < tol
    cs_probs = np.asarray(cs["probs"], dtype=np.float32)
    assert cs_probs.shape == (ACTION_COUNT,)
    assert max_prob_diff < tol

    legal_indices = [i for i, allowed in enumerate(mask) if allowed]
    for i in range(ACTION_COUNT):
        if i in legal_indices:
            assert cs["logits"][i] is not None
            assert abs(cs["logits"][i] - float(py_logits[i])) < tol
        else:
            assert cs["logits"][i] is None
            assert cs_probs[i] == 0.0

    # Verify best action agrees and CPU latency is snappy (< 50ms).
    assert cs["best_action"] == int(np.argmax(py_probs))
    assert cs["latency_ms"] < 50.0
