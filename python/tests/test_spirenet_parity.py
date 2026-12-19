"""End-to-end numerical parity test between original MIT SpireNet PyTorch forward
and our pure-.NET 9 SIMD SpireNetModel (.snm) inference engine."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sts2_rl.export_spirenet import export_spirenet_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRE_SERVER = REPO_ROOT / ".tools" / "spire-advisor" / "server"
SPIRE_VOCAB = REPO_ROOT / ".tools" / "spire-advisor" / "vocab"
IRONCLAD_CKPT = REPO_ROOT / ".tools" / "spirenet-weights" / "ironclad-4m-ema.pt"


def _ensure_csharp_runner() -> Path:
    proj = REPO_ROOT / "tests" / "Sts2Rl.Tests" / "Sts2Rl.Tests.csproj"
    env = {**os.environ, "DOTNET_NOLOGO": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1"}
    subprocess.run(["dotnet", "build", str(proj), "-c", "Release"], check=True, env=env)
    exe = REPO_ROOT / "tests" / "Sts2Rl.Tests" / "bin" / "Release" / "net9.0" / "Sts2Rl.Tests.exe"
    assert exe.exists(), f"Missing built C# test runner: {exe}"
    return exe


@pytest.mark.skipif(
    not (SPIRE_SERVER.exists() and SPIRE_VOCAB.exists() and IRONCLAD_CKPT.exists()),
    reason="Requires local spire-advisor reference repo and ironclad-4m-ema.pt checkpoint",
)
@pytest.mark.parametrize("dtype,logit_tol,val_tol", [("fp32", 5e-5, 5e-5), ("fp16", 1e-2, 5e-3)])
def test_spirenet_csharp_parity_against_pytorch(tmp_path: Path, dtype: str, logit_tol: float, val_tol: float) -> None:
    if str(SPIRE_SERVER) not in sys.path:
        sys.path.insert(0, str(SPIRE_SERVER))
    tests_dir = SPIRE_SERVER / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))

    from spire import schema as S
    from spire.model import ModelConfig, SpireNet
    from spire.proto import parse_frame
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab
    from test_server import _pack_obs_frame

    snm_path = tmp_path / f"IRONCLAD_{dtype}.snm"
    export_spirenet_checkpoint(
        IRONCLAD_CKPT,
        snm_path,
        dtype=dtype,
        spire_server_dir=str(SPIRE_SERVER),
        vocab_dir=str(SPIRE_VOCAB),
        character="IRONCLAD",
    )

    vocab = Vocab.load(SPIRE_VOCAB / "vocab.json")
    catalog = Catalog.load(SPIRE_VOCAB / "catalog.json", vocab)
    ckpt = torch.load(IRONCLAD_CKPT, map_location="cpu", weights_only=False)
    extra = ckpt["extra"]
    mc = ModelConfig.from_dict(extra["model_config"])
    tok_fields = {f.name for f in TokenizerConfig.__dataclass_fields__.values()}
    tc_kw = {
        k: (tuple(v) if k == "token_buckets" and isinstance(v, list) else v)
        for k, v in extra["tokenizer"].items()
        if k in tok_fields
    }
    tok = Tokenizer(vocab, TokenizerConfig(**tc_kw), native=False)
    net = SpireNet(tok.layout, mc, catalog)
    net.load_state_dict(ckpt["ema"], strict=True)
    net.eval()
    floors_scale = float(ckpt.get("config", {}).get("floors_scale", 50.0))

    ironclad_id = vocab["character"].index["IRONCLAD"]
    strike_id = vocab["card"].index["STRIKE_IRONCLAD"]
    bash_id = vocab["card"].index["BASH"]
    defend_id = vocab["card"].index["DEFEND_IRONCLAD"]
    burning_blood_id = vocab["relic"].index["BURNING_BLOOD"]
    fire_potion_id = vocab["potion"].index["FIRE_POTION"]
    vuln_id = vocab["power"].index["VULNERABLE_POWER"]

    frames = {
        "combat": _pack_obs_frame(
            vocab_hash=vocab.hash,
            catalog_hash=catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            floor=7,
            seats=[(0, ironclad_id, 8)],
            creatures=[(0, 1, 68, 0), (-1, 1, 42, 4), (-1, 1, 25, 0)],
            cards=[
                (int(S.Zone.HAND), 0, 1, strike_id, 0),
                (int(S.Zone.HAND), 1, 1, bash_id, 1),
                (int(S.Zone.HAND), 2, 1, defend_id, 0),
                (int(S.Zone.DRAW), -1, 4, strike_id, 0),
            ],
            relics=[(int(S.Zone.NONE), 0, burning_blood_id, 0)],
            potions=[(int(S.Zone.NONE), 0, fire_potion_id)],
            powers=[(1, vuln_id, 2)],
            actions=[
                (int(S.Verb.PLAY_CARD), 0, 1),
                (int(S.Verb.PLAY_CARD), 1, 1),
                (int(S.Verb.PLAY_CARD), 2, -1),
                (int(S.Verb.END_TURN), -1, -1),
            ],
            map_nodes=4,
            include_forecast=True,
            include_calc=True,
            potion_slots=3,
            seat_gold=120,
        ),
        "map": _pack_obs_frame(
            vocab_hash=vocab.hash,
            catalog_hash=catalog.hash,
            kind=int(S.Kind.MAP),
            in_combat=False,
            floor=4,
            seats=[(0, ironclad_id, 0)],
            creatures=[(0, 1, 72, 0)],
            cards=[(int(S.Zone.DECK), -1, 5, strike_id, 0)],
            relics=[(int(S.Zone.NONE), 0, burning_blood_id, 0)],
            actions=[(int(S.Verb.CHOOSE_OPTION), 0), (int(S.Verb.CHOOSE_OPTION), 1)],
            options=[(int(S.OptionKind.EVENT_OPTION), 0, 0), (int(S.OptionKind.EVENT_OPTION), 1, 0)],
            map_nodes=5,
            include_forecast=True,
            include_calc=True,
        ),
    }

    exe = _ensure_csharp_runner()
    for name, raw_bytes in frames.items():
        fr = parse_frame(raw_bytes)
        batch = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            out = net(batch)
        pt_logits = out["logits"][0, : fr.n_actions].numpy()
        pt_val = float(out["value"][0])
        pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))
        pt_fl = float(out["floors_pred"][0]) * floors_scale
        pt_hp = float(out["hp_pred"][0])

        fpath = tmp_path / f"{name}.bin"
        fpath.write_bytes(raw_bytes)
        proc = subprocess.run(
            [str(exe), "--infer-snm", str(snm_path), str(fpath)],
            capture_output=True,
            text=True,
            check=True,
        )
        cs = json.loads(proc.stdout.strip())
        cs_logits = np.array(cs["logits"], dtype=np.float32)

        assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{name}: top-1 action mismatch"
        assert float(np.max(np.abs(pt_logits - cs_logits))) < logit_tol, f"{name}: logit diff exceeded {logit_tol}"
        assert abs(pt_val - cs["value"]) < val_tol, f"{name}: value diff exceeded {val_tol}"
        assert abs(pt_pwin - cs["win_prob"]) < val_tol, f"{name}: pwin diff exceeded {val_tol}"
        assert abs(pt_fl - cs["rem_floors"]) < val_tol * floors_scale, f"{name}: rem_floors diff"
        assert abs(pt_hp - cs["post_hp_ratio"]) < val_tol, f"{name}: post_hp diff"
