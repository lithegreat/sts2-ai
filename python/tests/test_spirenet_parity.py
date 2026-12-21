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
_ADVISOR_SUBMODULE = REPO_ROOT / "third_party" / "spire-advisor"
_ADVISOR_ROOT = _ADVISOR_SUBMODULE if (_ADVISOR_SUBMODULE / "server").exists() else (REPO_ROOT / ".tools" / "spire-advisor")
SPIRE_SERVER = _ADVISOR_ROOT / "server"
SPIRE_VOCAB = _ADVISOR_ROOT / "vocab"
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


V21_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.1"
V21_MODELS = [
    ("SILENT", "SILENT-S35v3-v133333-ema.pt", False, False),
    ("DEFECT", "DEFECT-S48-v31332-ema.pt", True, False),
    ("IRONCLAD", "IRONCLAD-S49-v41954-ema.pt", True, True),
    ("REGENT", "REGENT-S58-v8515-ema.pt", True, True),
    ("NECROBINDER", "NECROBINDER-S50-v43692-ema.pt", True, True),
    ("FOOL", "FOOL-S44f-v186154-ema.pt", True, True),
]


@pytest.mark.skipif(
    not (SPIRE_SERVER.exists() and SPIRE_VOCAB.exists() and V21_DIR.exists()),
    reason="Requires local spire-advisor reference repo and v2.1 6-role checkpoints",
)
@pytest.mark.parametrize("character,ckpt_name,use_sr,use_pv2", V21_MODELS)
def test_spirenet_v21_all_six_roles_parity(
    tmp_path: Path, character: str, ckpt_name: str, use_sr: bool, use_pv2: bool
) -> None:
    ckpt_path = V21_DIR / ckpt_name
    if not ckpt_path.exists():
        pytest.skip(f"Missing {ckpt_name}")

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

    snm_path = tmp_path / f"{character}.snm"
    export_spirenet_checkpoint(
        ckpt_path,
        snm_path,
        dtype="fp16",
        spire_server_dir=str(SPIRE_SERVER),
        vocab_dir=str(SPIRE_VOCAB),
        character=character,
    )

    vocab = Vocab.load(SPIRE_VOCAB / "vocab.json")
    catalog = Catalog.load(SPIRE_VOCAB / "catalog.json", vocab)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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

    char_id = vocab["character"].index[character]
    strike_id = vocab["card"].index["STRIKE_IRONCLAD"]
    bash_id = vocab["card"].index["BASH"]
    burning_blood_id = vocab["relic"].index["BURNING_BLOOD"]
    vuln_id = vocab["power"].index["VULNERABLE_POWER"]

    struct_refs = [(int(S.Table.RELICS), 0, int(S.StructRefRole.RELIC_STORED_CARD), bash_id, 1, 0, 1)] if use_sr else None
    pub_v2_tables = (
        {
            int(S.PUB_RUN_TABLE): [(1, 100, 3, 1, 3, 5, 10, 2000, 0, 500, 1000, 6500)],
            int(S.PUB_CARD_META_TABLE): [(int(S.Table.RELICS), 0, 1, strike_id, 1, 0, -1, 1, 6, -1, 0, 1, 1)],
            int(S.PUB_FOE_PASSIVE_TABLE): [(1, 5, 8, 2, 3)],
            int(S.PUB_CARD_ROW_EXTRA_TABLE): [(0, 1, 1, 2, 1, 1)],
        }
        if use_pv2
        else None
    )

    raw_bytes = _pack_obs_frame(
        vocab_hash=vocab.hash,
        catalog_hash=catalog.hash,
        kind=int(S.Kind.COMBAT),
        in_combat=True,
        floor=9,
        seats=[(0, char_id, 8)],
        creatures=[(0, 1, 64, 0), (-1, 1, 38, 6)],
        cards=[(int(S.Zone.HAND), 0, 1, strike_id, 0), (int(S.Zone.HAND), 1, 1, bash_id, 1)],
        relics=[(int(S.ItemZone.OWNED), 0, burning_blood_id, int(S.RelicFlag.TRIGGER_ARMED))],
        powers=[(1, vuln_id, 2)],
        actions=[(int(S.Verb.PLAY_CARD), 0, 1), (int(S.Verb.PLAY_CARD), 1, 1), (int(S.Verb.END_TURN), -1, -1)],
        map_nodes=4,
        include_forecast=True,
        include_calc=True,
        include_struct_ref=use_sr,
        struct_refs=struct_refs,
        include_public_v2=use_pv2,
        pub_v2_tables=pub_v2_tables,
        potion_slots=3,
        seat_gold=160,
    )

    fr = parse_frame(raw_bytes)
    batch = tok.collate([tok.encode(fr)])
    with torch.no_grad():
        out = net(batch)
    pt_logits = out["logits"][0, : fr.n_actions].numpy()
    pt_val = float(out["value"][0])
    pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))

    fpath = tmp_path / f"{character}_combat.bin"
    fpath.write_bytes(raw_bytes)
    exe = _ensure_csharp_runner()
    proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
    cs = json.loads(proc.stdout.strip())
    cs_logits = np.array(cs["logits"], dtype=np.float32)

    assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{character}: top-1 action mismatch"
    assert float(np.max(np.abs(pt_logits - cs_logits))) < 1e-2, f"{character}: logit diff exceeded 1e-2"
    assert abs(pt_val - cs["value"]) < 5e-3, f"{character}: value diff exceeded 5e-3"
    assert abs(pt_pwin - cs["win_prob"]) < 5e-3, f"{character}: pwin diff exceeded 5e-3"


@pytest.mark.skipif(
    not (SPIRE_SERVER.exists() and SPIRE_VOCAB.exists() and V21_DIR.exists()),
    reason="Requires local spire-advisor reference repo and v2.1 checkpoints",
)
@pytest.mark.parametrize("character,ckpt_name", [
    ("IRONCLAD", "IRONCLAD-S49-v41954-ema.pt"),
    ("SILENT", "SILENT-S35v3-v133333-ema.pt"),
    ("DEFECT", "DEFECT-S48-v31332-ema.pt"),
])
def test_spirenet_multiplayer_coop_parity(tmp_path: Path, character: str, ckpt_name: str) -> None:
    """Verify 2-seat and 3-seat co-op TEAM-view frames (including multiseat_intent_missing & acting_seat=1)
    achieve exact numerical parity between PyTorch SpireNet and pure-.NET SpireNetModel."""
    ckpt_path = V21_DIR / ckpt_name
    if not ckpt_path.exists():
        pytest.skip(f"Missing {ckpt_name}")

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

    snm_path = tmp_path / f"{character}_coop_fp32.snm"
    export_spirenet_checkpoint(
        ckpt_path,
        snm_path,
        dtype="fp32",
        spire_server_dir=str(SPIRE_SERVER),
        vocab_dir=str(SPIRE_VOCAB),
        character=character,
    )

    vocab = Vocab.load(SPIRE_VOCAB / "vocab.json")
    catalog = Catalog.load(SPIRE_VOCAB / "catalog.json", vocab)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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

    char_me = vocab["character"].index[character]
    char_ally1 = vocab["character"].index["SILENT" if character != "SILENT" else "IRONCLAD"]
    char_ally2 = vocab["character"].index["DEFECT" if character != "DEFECT" else "REGENT"]
    strike_id = vocab["card"].index["STRIKE_IRONCLAD"]
    bash_id = vocab["card"].index["BASH"]
    defend_id = vocab["card"].index["DEFEND_IRONCLAD"]
    burning_blood_id = vocab["relic"].index["BURNING_BLOOD"]
    use_sr = bool(mc.structured_obs)
    use_pv2 = bool(mc.public_inputs_v2)

    # Build a realistic 3-seat co-op combat frame where local player is seat 1 (not seat 0!),
    # teammates' hands & piles are visible (TEAM view), and enemy intents target multiple seats.
    raw_bytes = bytearray(
        _pack_obs_frame(
            vocab_hash=vocab.hash,
            catalog_hash=catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            floor=11,
            seats=[(0, char_ally1, 7), (1, char_me, 9), (2, char_ally2, 6)],
            creatures=[
                (0, 1, 58, 0),   # seat 0 ally
                (1, 1, 71, 0),   # seat 1 local player
                (2, 1, 63, 0),   # seat 2 ally
                (-1, 1, 52, 4),  # enemy 0
                (-1, 1, 34, 0),  # enemy 1
            ],
            cards=[
                (int(S.Zone.HAND), 0, 1, strike_id, 0),
                (int(S.Zone.HAND), 1, 1, bash_id, 1),
                (int(S.Zone.HAND), 2, 1, defend_id, 0),
                (int(S.Zone.DRAW), -1, 5, strike_id, 0),
                (int(S.Zone.DISCARD), -1, 2, defend_id, 0),
            ],
            relics=[
                (int(S.ItemZone.OWNED), 0, burning_blood_id, 0),
                (int(S.ItemZone.OWNED), 1, burning_blood_id, int(S.RelicFlag.TRIGGER_ARMED)),
            ],
            actions=[
                (int(S.Verb.PLAY_CARD), 0, 3),  # hit enemy 0
                (int(S.Verb.PLAY_CARD), 1, 3),  # bash enemy 0
                (int(S.Verb.PLAY_CARD), 2, -1), # defend
                (int(S.Verb.END_TURN), -1, -1),
            ],
            map_nodes=4,
            include_forecast=True,
            include_calc=True,
            include_struct_ref=use_sr,
            include_public_v2=use_pv2,
            potion_slots=3,
            seat_gold=185,
        )
    )
    # Patch ACTING_SEAT=1, seat creature rows (0,1,2), card seat ownership (teammates + seat 1), and action seat=1.
    words = np.frombuffer(raw_bytes, dtype="<i4")
    words[16 + int(S.G.ACTING_SEAT)] = 1
    # Fix SEATS CREATURE_ROW = seat index
    seat_dir = 80 + int(S.Table.SEATS) * 5
    seat_off = int(words[seat_dir + 3]) >> 2
    for s_i in range(3):
        words[seat_off + s_i * int(S.N_COLS[int(S.Table.SEATS)]) + int(S.SeatCol.CREATURE_ROW)] = s_i
    # Assign cards across seats 0, 1, 2 (visible teammate hands/piles + seat 1 hand)
    card_dir = 80 + int(S.Table.CARDS) * 5
    card_off = int(words[card_dir + 3]) >> 2
    card_nc = int(S.N_COLS[int(S.Table.CARDS)])
    words[card_off + 0 * card_nc + int(S.CardCol.SEAT)] = 1
    words[card_off + 1 * card_nc + int(S.CardCol.SEAT)] = 1
    words[card_off + 2 * card_nc + int(S.CardCol.SEAT)] = 0  # teammate 0 hand card visible
    words[card_off + 3 * card_nc + int(S.CardCol.SEAT)] = 2  # teammate 2 draw pile visible
    words[card_off + 4 * card_nc + int(S.CardCol.SEAT)] = 1  # local player discard pile
    # Mark actions as belonging to acting seat 1
    act_dir = 80 + int(S.Table.ACTIONS) * 5
    act_off = int(words[act_dir + 3]) >> 2
    act_cnt = int(words[act_dir + 1])
    act_nc = int(S.N_COLS[int(S.Table.ACTIONS)])
    for a_i in range(act_cnt):
        words[act_off + a_i * act_nc + int(S.ActionCol.SEAT)] = 1

    frame_bytes = bytes(raw_bytes)
    fr = parse_frame(frame_bytes)
    batch = tok.collate([tok.encode(fr)])
    with torch.no_grad():
        out = net(batch)
    pt_logits = out["logits"][0, : fr.n_actions].numpy()
    pt_val = float(out["value"][0])
    pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))

    fpath = tmp_path / f"{character}_coop3p.bin"
    fpath.write_bytes(frame_bytes)
    exe = _ensure_csharp_runner()
    proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
    cs = json.loads(proc.stdout.strip())
    cs_logits = np.array(cs["logits"], dtype=np.float32)

    assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{character} 3P co-op: top-1 mismatch"
    assert float(np.max(np.abs(pt_logits - cs_logits))) < 5e-5, f"{character} 3P co-op: logit diff too high"
    assert abs(pt_val - cs["value"]) < 5e-5, f"{character} 3P co-op: value diff too high"
    assert abs(pt_pwin - cs["win_prob"]) < 5e-5, f"{character} 3P co-op: pwin diff too high"


V22_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.2"
V22_MODELS = [
    ("DEFECT", "DEFECT-s48d12-h15-v104813-ema.pt", ["ZAP", "DUALCAST", "BUFFER", "BALL_LIGHTNING"], ["FOCUS_POWER"]),
    ("SILENT", "SILENT-s59r4-h18-v244774-ema.pt", ["DEADLY_POISON", "OUTBREAK", "MIRAGE", "BLADE_DANCE"], ["POISON_POWER", "ACCELERANT_POWER"]),
    ("REGENT", "REGENT-s58r4-h15-v64618-ema.pt", ["SOVEREIGN_BLADE", "CONQUEROR", "PARRY", "RADIATE"], ["BLACK_HOLE_POWER"]),
    ("NECROBINDER", "NECROBINDER-s50r4-h12-v107696-ema.pt", ["SACRIFICE", "BLIGHT_STRIKE", "SOUL", "RATTLE"], ["DOOM_POWER", "LETHALITY_POWER"]),
    ("IRONCLAD", "IRONCLAD-s49r4-h18-v97070-ema.pt", ["SECOND_WIND", "BODY_SLAM", "OFFERING", "FEED"], ["FEEL_NO_PAIN_POWER", "DARK_EMBRACE_POWER"]),
    ("FOOL", "FOOL-s44fr4-h15-v255133-ema.pt", ["STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD"], ["VULNERABLE_POWER"]),
]


@pytest.mark.skipif(
    not (SPIRE_SERVER.exists() and SPIRE_VOCAB.exists() and V22_DIR.exists()),
    reason="Requires local spire-advisor reference repo and v2.2 6-role checkpoints",
)
@pytest.mark.parametrize("character,ckpt_name,card_names,power_names", V22_MODELS)
def test_spirenet_v22_all_six_roles_parity(
    tmp_path: Path, character: str, ckpt_name: str, card_names: list[str], power_names: list[str]
) -> None:
    """Verify all 6 unmodified upstream SpireNet v2.2 checkpoints (91.83% aggregate A10, rf=134216475)
    achieve numerical parity between PyTorch SpireNet and pure-.NET SpireNetModel."""
    import struct

    ckpt_path = V22_DIR / ckpt_name
    if not ckpt_path.exists():
        pytest.skip(f"Missing {ckpt_name}")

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

    dtype = "fp32" if character in ("DEFECT", "SILENT") else "fp16"
    logit_tol = 5e-5 if dtype == "fp32" else 1.5e-2
    val_tol = 5e-5 if dtype == "fp32" else 5e-3

    snm_path = tmp_path / f"{character}_v22_{dtype}.snm"
    export_spirenet_checkpoint(
        ckpt_path,
        snm_path,
        dtype=dtype,
        spire_server_dir=str(SPIRE_SERVER),
        vocab_dir=str(SPIRE_VOCAB),
        character=character,
    )

    vocab = Vocab.load(SPIRE_VOCAB / "vocab.json")
    catalog = Catalog.load(SPIRE_VOCAB / "catalog.json", vocab)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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

    char_id = vocab["character"].index[character]
    cids = [vocab["card"].index[c] for c in card_names if c in vocab["card"].index]
    pids = [vocab["power"].index[p] for p in power_names if p in vocab["power"].index]

    cards = [(int(S.Zone.HAND), i, 1, cid, i % 2) for i, cid in enumerate(cids)]
    cards.append((int(S.Zone.CHOICE), 0, 1, cids[0], 0))
    powers = [(0 if i == 0 else 1, pid, 3) for i, pid in enumerate(pids)]
    actions = [(int(S.Verb.PLAY_CARD), i, 1) for i in range(len(cids))] + [(int(S.Verb.END_TURN), -1, -1)]

    buf = bytearray(
        _pack_obs_frame(
            vocab_hash=vocab.hash,
            catalog_hash=catalog.hash,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            floor=34,
            seats=[(0, char_id, 6)],
            creatures=[(0, 1, 58, 8), (-1, 3, 55, 4), (-1, 3, 28, 0)],
            cards=cards,
            powers=powers,
            actions=actions,
            map_nodes=4,
            include_forecast=True,
            include_calc=True,
            potion_slots=3,
            seat_gold=200,
        )
    )
    for tid, nc in [(20,7),(21,12),(22,13),(23,5),(24,6),(25,7),(26,8),(27,17),(28,8),(29,11),(30,14),(31,20)]:
        data_off = len(buf) + 20
        buf.extend(struct.pack("<5i", tid, 0, nc, data_off, 0))
        n_tab = struct.unpack_from("<i", buf, int(S.H.N_TABLES) * 4)[0]
        struct.pack_into("<i", buf, int(S.H.N_TABLES) * 4, n_tab + 1)
        struct.pack_into("<i", buf, int(S.H.FRAME_BYTES) * 4, len(buf))

    raw_bytes = bytes(buf)
    fr = parse_frame(raw_bytes)
    batch = tok.collate([tok.encode(fr)])
    with torch.no_grad():
        out = net(batch)
    pt_logits = out["logits"][0, : fr.n_actions].numpy()
    pt_val = float(out["value"][0])
    pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))

    fpath = tmp_path / f"{character}_v22_combat.bin"
    fpath.write_bytes(raw_bytes)
    exe = _ensure_csharp_runner()
    proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
    cs = json.loads(proc.stdout.strip())
    cs_logits = np.array(cs["logits"], dtype=np.float32)

    assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{character} v2.2: top-1 action mismatch"
    assert float(np.max(np.abs(pt_logits - cs_logits))) < logit_tol, f"{character} v2.2 ({dtype}): logit diff exceeded {logit_tol}"
    assert abs(pt_val - cs["value"]) < val_tol, f"{character} v2.2 ({dtype}): value diff exceeded {val_tol}"
    assert abs(pt_pwin - cs["win_prob"]) < val_tol, f"{character} v2.2 ({dtype}): pwin diff exceeded {val_tol}"
