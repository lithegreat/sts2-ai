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

from sts2_export.export_spirenet import INT8_TENSORS, export_spirenet_checkpoint, quantize_int8_rows
from sts2_export.model_release import LOCK_FILE, locked_models

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from release_common import model_store  # noqa: E402
_ADVISOR_SUBMODULE = REPO_ROOT / "third_party" / "sts2-ai-core" / "third_party" / "spire-advisor"
_ADVISOR_ROOT = _ADVISOR_SUBMODULE if (_ADVISOR_SUBMODULE / "server").exists() else (REPO_ROOT / ".tools" / "spire-advisor")
SPIRE_SERVER = _ADVISOR_ROOT / "server"
SPIRE_VOCAB = _ADVISOR_ROOT / "vocab"
IRONCLAD_CKPT = REPO_ROOT / ".tools" / "spirenet-weights" / "ironclad-4m-ema.pt"


def _ensure_csharp_runner() -> Path:
    proj = REPO_ROOT / "tests" / "Sts2Rl.Tests" / "Sts2Rl.Tests.csproj"
    env = {**os.environ, "DOTNET_NOLOGO": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1"}
    subprocess.run(["dotnet", "build", str(proj), "-c", "Release"], check=True, env=env)
    name = "Sts2Rl.Tests.exe" if sys.platform == "win32" else "Sts2Rl.Tests"
    exe = REPO_ROOT / "tests" / "Sts2Rl.Tests" / "bin" / "Release" / "net9.0" / name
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
    ckpt_path = V21_DIR / ckpt_name
    if not ckpt_path.exists():
        pytest.skip(f"Missing {ckpt_name}")
    _assert_coop_parity(tmp_path, character, ckpt_path, None, SPIRE_SERVER, SPIRE_VOCAB)


def test_spirenet_locked_coop_parity(tmp_path: Path) -> None:
    """The co-op models in coop_models.lock.json; ``scripts/release.py`` runs this before shipping a new one."""
    spirenet = REPO_ROOT / "third_party" / "spirenet"
    try:
        models = locked_models(model_store(), json.loads(LOCK_FILE.read_text(encoding="utf-8")))
        if not (spirenet / "host" / "vocab" / "vocab.json").is_file():
            raise FileNotFoundError("third_party/spirenet is not checked out")
    except FileNotFoundError as exc:
        if os.environ.get("STS2_REQUIRE_PARITY"):
            raise
        pytest.skip(str(exc))
    for slot, model in models.items():
        if model:
            (tmp_path / slot).mkdir()
            _assert_coop_parity(tmp_path / slot, "REGENT", model["checkpoint"], model["outcome_head"],
                                spirenet / "py", spirenet / "host" / "vocab")


def _assert_coop_parity(
    tmp_path: Path, character: str, ckpt_path: Path, head_path: Path | None, server_dir: Path, vocab_dir: Path
) -> None:
    """Verify 2-seat and 3-seat co-op TEAM-view frames (including multiseat_intent_missing & acting_seat=1)
    achieve exact numerical parity between PyTorch SpireNet and pure-.NET SpireNetModel."""
    for name in [name for name in sys.modules if name in ("spire", "test_server") or name.startswith("spire.")]:
        del sys.modules[name]
    # The frame packer lives in spire-advisor's tests; `spire` itself must come from ``server_dir``.
    for path in (SPIRE_SERVER / "tests", server_dir):
        sys.path.insert(0, str(path))

    from spire import schema as S
    from spire.model import ModelConfig, SpireNet
    from spire.proto import parse_frame
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab
    from test_server import _pack_obs_frame

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    extra = ckpt["extra"]

    snm_path = tmp_path / f"{character}_coop_fp32.snm"
    export_spirenet_checkpoint(
        ckpt_path,
        snm_path,
        dtype="fp32",
        spire_server_dir=str(server_dir),
        vocab_dir=str(vocab_dir),
        character=character,
        outcome_head=head_path,
    )

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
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
    if head_path is not None:
        head = torch.load(head_path, map_location="cpu", weights_only=True)
        net.load_state_dict({**ckpt["ema"], **head}, strict=True)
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
    pt_floors = float(out["floors_pred"][0]) * float(ckpt.get("config", {}).get("floors_scale", 50.0))
    assert abs(pt_floors - cs["rem_floors"]) < 5e-3, f"{character} 3P co-op: remaining floors diff too high"


V22_DIR = REPO_ROOT / ".tools" / "spirenet-weights" / "v2.2"
V22_MODELS = [
    ("DEFECT", "DEFECT-s48d12-h15-v104813-ema.pt", ["ZAP", "DUALCAST", "BUFFER", "BALL_LIGHTNING"], ["FOCUS_POWER"]),
    ("SILENT", "SILENT-s59r4-h18-v244774-ema.pt", ["DEADLY_POISON", "OUTBREAK", "MIRAGE", "BLADE_DANCE"], ["POISON_POWER", "ACCELERANT_POWER"]),
    ("REGENT", "REGENT-s58r4-h15-v64618-ema.pt", ["SOVEREIGN_BLADE", "CONQUEROR", "PARRY", "RADIATE"], ["BLACK_HOLE_POWER"]),
    ("NECROBINDER", "NECROBINDER-s50r4-h12-v107696-ema.pt", ["SACRIFICE", "BLIGHT_STRIKE", "SOUL", "RATTLE"], ["DOOM_POWER", "LETHALITY_POWER"]),
    ("IRONCLAD", "IRONCLAD-s49r4-h18-v97070-ema.pt", ["SECOND_WIND", "BODY_SLAM", "OFFERING", "FEED"], ["FEEL_NO_PAIN_POWER", "DARK_EMBRACE_POWER"]),
    ("FOOL", "FOOL-s44fr4-h15-v255133-ema.pt", ["STRIKE_IRONCLAD", "BASH", "DEFEND_IRONCLAD"], ["VULNERABLE_POWER"]),
]


@pytest.mark.skipif(not (V22_DIR / V22_MODELS[0][1]).exists(), reason="Requires local v2.2 checkpoint")
def test_export_does_not_depend_on_caller_localization_env(tmp_path: Path) -> None:
    """The packaging script sets no SPIREHOST_LOCALIZATION; its export must match a training-like one."""
    from sts2_export import DEFAULT_LOC_JSON

    clean = {k: v for k, v in os.environ.items() if k not in ("SPIREHOST_LOCALIZATION", "SPIREHOST_GAME_DIR")}
    clean["PYTHONPATH"] = str(REPO_ROOT / "python")
    loc = {**clean, "SPIREHOST_LOCALIZATION": str(DEFAULT_LOC_JSON)}
    outputs = []
    for name, env in (("clean", clean), ("loc", loc)):
        out = tmp_path / f"{name}.snm"
        cmd = [sys.executable, "-m", "sts2_export.export_spirenet", "--checkpoint", str(V22_DIR / V22_MODELS[0][1]),
               "--output", str(out), "--character", V22_MODELS[0][0]]
        subprocess.run(cmd, check=True, env=env)
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]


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

    # int8 is what ships; DEFECT / SILENT stay fp32 for tight coverage of their operators.
    dtype = "fp32" if character in ("DEFECT", "SILENT") else "int8"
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
    if dtype == "int8":
        # Give PyTorch the same dequantized block weights the .snm carries.
        with torch.no_grad():
            for name, param in net.named_parameters():
                if param.dim() >= 2 and INT8_TENSORS.match(name):
                    scales, values = quantize_int8_rows(param.numpy())
                    rows = values.reshape(len(scales), -1) * scales.astype(np.float32)[:, None]
                    param.copy_(torch.from_numpy(rows.reshape(param.shape).astype(np.float32)))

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


def _build_minimal_frame(
    *,
    vocab_hash: int,
    catalog_hash: int,
    kind: int,
    in_combat: bool,
    floor: int,
    n_seats: int,
    acting_seat: int,
    seats: list[list[int]],
    creatures: list[list[int]],
    cards: list[list[int]],
    powers: list[list[int]],
    intents: list[list[int]],
    options: list[list[int]],
    actions: list[list[int]],
    vars_rows: list[list[int]] | None = None,
) -> bytes:
    """Pack a valid 16-table binary SPOB frame matching SpireNetSchema for parity tests."""
    import struct

    n_cols = [32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7]
    tables: list[list[list[int]]] = [[] for _ in range(16)]
    tables[0] = seats
    tables[1] = cards
    tables[2] = vars_rows or []
    tables[3] = creatures
    tables[4] = powers
    tables[5] = intents
    tables[12] = options
    tables[15] = actions

    glob = [0] * 64
    glob[0] = kind
    glob[2] = n_seats
    glob[5] = acting_seat
    glob[6] = 10  # ascension
    glob[11] = floor
    glob[19] = 1 if in_combat else 0
    glob[20] = 2 if in_combat else 0  # COMBAT_ROUND

    # Header (16 words) + Global (64 words) + Directory (16 * 5 = 80 words) = 160 words = 640 bytes
    data = bytearray()
    dir_words: list[int] = []
    cur_off = 640
    for tid in range(16):
        rows = tables[tid]
        nc = n_cols[tid]
        row_bytes = len(rows) * nc * 4
        dir_words.extend([tid, len(rows), nc, cur_off, row_bytes])
        for row in rows:
            assert len(row) == nc
            data.extend(struct.pack(f"<{nc}i", *row))
        cur_off += row_bytes

    hdr = [0] * 16
    hdr[0] = 0x424F5053  # "SPOB"
    hdr[1] = 1           # schema version
    hdr[2] = 1           # MsgType.OBS
    hdr[3] = vocab_hash
    hdr[4] = catalog_hash
    hdr[7] = 640 + len(data)
    hdr[8] = 16
    hdr[9] = 64
    hdr[12] = len(actions)

    return struct.pack("<16i", *hdr) + struct.pack("<64i", *glob) + struct.pack("<80i", *dir_words) + bytes(data)


@pytest.mark.skipif(
    not ((REPO_ROOT / "third_party" / "spirenet" / "py" / "spire" / "coop_control_v1.py").exists()
         and (REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab" / "vocab.json").exists()),
    reason="Requires third_party/spirenet coop_control_v1 module and host vocab/catalog",
)
def test_spirenet_coop_control_v1_zero_init_solo_noop_and_csharp_parity(tmp_path: Path) -> None:
    """Verify coop_control_v1:
    1) Exact 0.0 Step-0 forward parity on zero-init graft,
    2) Exact 0.0 no-op on 1-seat solo frames even with non-zero weights,
    3) Strict fp32 numerical parity (<5e-5) between PyTorch and pure-.NET SpireNetModel.V22Coop.cs
       with non-zero weights across all 4 branches (2P COMBAT HAND/SEAT/CREATURE + 2P REST MEND)."""
    spirenet_py = REPO_ROOT / "third_party" / "spirenet" / "py"
    vocab_dir = REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab"
    # Ensure spire imports resolve from third_party/spirenet/py even if spire-advisor was imported earlier
    for mod in [m for m in list(sys.modules) if m == "spire" or m.startswith("spire.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(spirenet_py))

    from spire import schema as S
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.proto import parse_frame
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
    tc = TokenizerConfig(
        token_buckets=(64, 128, 256),
        coop_features=True,
        mend_target=True,
        forecast=False,
        calc=False,
        structured_obs=False,
        public_inputs_v2=False,
    )
    tok = Tokenizer(vocab, tc, native=False)

    base_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        coop_control_v1=False,
    )
    coop_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        coop_control_v1=True,
    )
    torch.manual_seed(12345)
    net_base = SpireNet(tok.layout, base_mc, catalog).eval()
    net_coop = SpireNet(tok.layout, coop_mc, catalog).eval()
    missing, unexpected = net_coop.load_state_dict(net_base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("coop_control_v1.") for k in missing)

    def _seat_row(s: int, ch: int, cre_row: int, hp: int, mhp: int, blk: int, en: int, alive: int, ready: int, exh: int = 0) -> list[int]:
        r = [0] * 32
        r[int(S.SeatCol.SEAT)] = s
        r[int(S.SeatCol.CHARACTER_ID)] = ch
        r[int(S.SeatCol.CREATURE_ROW)] = cre_row
        r[int(S.SeatCol.HP)] = hp
        r[int(S.SeatCol.MAX_HP)] = mhp
        r[int(S.SeatCol.BLOCK)] = blk
        r[int(S.SeatCol.ENERGY)] = en
        r[int(S.SeatCol.MAX_ENERGY)] = 3
        r[int(S.SeatCol.ALIVE)] = alive
        r[int(S.SeatCol.READY_TO_END_TURN)] = ready
        r[int(S.SeatCol.EXHAUST_COUNT)] = exh
        return r

    def _cre_row(ck: int, seat: int, model_id: int, hp: int, mhp: int, blk: int = 0, alive: int = 1) -> list[int]:
        r = [0] * 16
        r[int(S.CreatureCol.KIND)] = ck
        r[int(S.CreatureCol.SEAT)] = seat
        r[int(S.CreatureCol.MODEL_ID)] = model_id
        r[int(S.CreatureCol.HP)] = hp
        r[int(S.CreatureCol.MAX_HP)] = mhp
        r[int(S.CreatureCol.BLOCK)] = blk
        r[int(S.CreatureCol.ALIVE)] = alive
        r[int(S.CreatureCol.HITTABLE)] = 1
        return r

    def _card_row(zone: int, seat: int, pos: int, cid: int, upg: int = 0, cost: int = 1, can_play: int = 1) -> list[int]:
        r = [0] * 25
        r[int(S.CardCol.ZONE)] = zone
        r[int(S.CardCol.SEAT)] = seat
        r[int(S.CardCol.POS)] = pos
        r[int(S.CardCol.CARD_ID)] = cid
        r[int(S.CardCol.UPGRADE_LEVEL)] = upg
        r[int(S.CardCol.ENERGY_COST)] = cost
        r[int(S.CardCol.HAND_FLAGS)] = int(S.HandFlag.CAN_PLAY) if can_play else 0
        r[int(S.CardCol.COUNT)] = 1
        r[int(S.CardCol.LINK_ROW)] = -1
        return r

    def _pw_row(owner: int, pid: int, amt: int) -> list[int]:
        r = [0] * 10
        r[int(S.PowerCol.OWNER_ROW)] = owner
        r[int(S.PowerCol.POWER_ID)] = pid
        r[int(S.PowerCol.AMOUNT)] = amt
        r[int(S.PowerCol.APPLIER_ROW)] = -1
        return r

    def _int_row(owner: int, itype: int, hits: int, d0: int, d1: int, d2: int = -1, d3: int = -1) -> list[int]:
        r = [0] * 10
        r[int(S.IntentCol.OWNER_ROW)] = owner
        r[int(S.IntentCol.INTENT_TYPE)] = itype
        r[int(S.IntentCol.HITS)] = hits
        r[int(S.IntentCol.DMG_SEAT0)] = d0
        r[int(S.IntentCol.DMG_SEAT1)] = d1
        r[int(S.IntentCol.DMG_SEAT2)] = d2
        r[int(S.IntentCol.DMG_SEAT3)] = d3
        return r

    def _act_row(verb: int, seat: int, src_t: int, src_r: int, tgt: int, aux: int = -1) -> list[int]:
        r = [0] * 7
        r[int(S.ActionCol.VERB)] = verb
        r[int(S.ActionCol.SEAT)] = seat
        r[int(S.ActionCol.SRC_TABLE)] = src_t
        r[int(S.ActionCol.SRC_ROW)] = src_r
        r[int(S.ActionCol.TGT_ROW)] = tgt
        r[int(S.ActionCol.AUX)] = aux
        return r

    def _opt_row(okind: int, seat: int, pos: int, key_id: int) -> list[int]:
        r = [0] * 14
        r[int(S.OptionCol.KIND)] = okind
        r[int(S.OptionCol.SEAT)] = seat
        r[int(S.OptionCol.POS)] = pos
        r[int(S.OptionCol.KEY_ID)] = key_id
        r[int(S.OptionCol.REF_TABLE)] = -1
        r[int(S.OptionCol.REF_ROW)] = -1
        return r

    ch_ic = vocab["character"].index["IRONCLAD"]
    ch_si = vocab["character"].index["SILENT"]
    mon_id = next(v for k, v in vocab["monster"].index.items() if v > 1)
    int_atk = vocab["enum:IntentType"].index["Attack"]

    # Frame A: 2P COMBAT with MultiplayerOnly cards, enemy co-op powers, lethal intent on seat 1
    f_combat_2p = _build_minimal_frame(
        vocab_hash=vocab.hash, catalog_hash=catalog.hash,
        kind=int(S.Kind.COMBAT), in_combat=True, floor=31, n_seats=2, acting_seat=0,
        seats=[
            _seat_row(0, ch_ic, 0, hp=68, mhp=80, blk=14, en=3, alive=1, ready=0, exh=4),
            _seat_row(1, ch_si, 1, hp=18, mhp=70, blk=5, en=2, alive=1, ready=0, exh=2),
        ],
        creatures=[
            _cre_row(int(S.CreatureKind.PLAYER), 0, ch_ic, 68, 80, 14),
            _cre_row(int(S.CreatureKind.PLAYER), 1, ch_si, 18, 70, 5),
            _cre_row(int(S.CreatureKind.ENEMY), -1, mon_id, 240, 240, 0),
        ],
        cards=[
            _card_row(int(S.Zone.HAND), 0, 0, vocab["card"].index["INTERCEPT"], 1, 1, 1),
            _card_row(int(S.Zone.HAND), 0, 1, vocab["card"].index["LIFT"], 0, 1, 1),
            _card_row(int(S.Zone.HAND), 0, 2, vocab["card"].index["DEMONIC_SHIELD"], 0, 0, 1),
            _card_row(int(S.Zone.HAND), 0, 3, vocab["card"].index["FLANKING"], 0, 2, 1),
            _card_row(int(S.Zone.HAND), 0, 4, vocab["card"].index["STRIKE_IRONCLAD"], 0, 1, 1),
            _card_row(int(S.Zone.HAND), 1, 0, vocab["card"].index["BELIEVE_IN_YOU"], 0, 0, 1),
            _card_row(int(S.Zone.HAND), 1, 1, vocab["card"].index["STRIKE_SILENT"], 0, 1, 1),
        ],
        powers=[
            _pw_row(0, vocab["power"].index["BEACON_OF_HOPE_POWER"], 1),
            _pw_row(2, vocab["power"].index["FLANKING_POWER"], 2),
            _pw_row(2, vocab["power"].index["TAG_TEAM_POWER"], 1),
        ],
        intents=[_int_row(2, int_atk, 2, 8, 14)],  # 28 dmg to seat 1 (5 blk + 18 hp = 23 -> LETHAL!)
        options=[],
        actions=[
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 0, 1),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 1, 1),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 3, 2),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 4, 2),
            _act_row(int(S.Verb.END_TURN), 0, -1, -1, -1),
        ],
    )

    # Frame B: 2P Campfire REST with HEAL / SMITH / MEND (seat 0 healthy 76/80, seat 1 injured 20/70)
    f_rest_2p = _build_minimal_frame(
        vocab_hash=vocab.hash, catalog_hash=catalog.hash,
        kind=int(S.Kind.REST), in_combat=False, floor=15, n_seats=2, acting_seat=0,
        seats=[
            _seat_row(0, ch_ic, -1, hp=76, mhp=80, blk=0, en=0, alive=1, ready=0),
            _seat_row(1, ch_si, -1, hp=20, mhp=70, blk=0, en=0, alive=1, ready=0),
        ],
        creatures=[], cards=[], powers=[], intents=[],
        options=[
            _opt_row(int(S.OptionKind.REST_OPTION), 0, 0, vocab["rest_option"].index["HEAL"]),
            _opt_row(int(S.OptionKind.REST_OPTION), 0, 1, vocab["rest_option"].index["SMITH"]),
            _opt_row(int(S.OptionKind.REST_OPTION), 0, 2, vocab["rest_option"].index["MEND"]),
        ],
        actions=[
            _act_row(int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS), 0, -1),
            _act_row(int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS), 1, -1),
            _act_row(int(S.Verb.CHOOSE_OPTION), 0, int(S.Table.OPTIONS), 2, -1, aux=1),
        ],
    )

    # Frame C: 1P SOLO COMBAT (must be exact 0.0 no-op even with non-zero weights!)
    f_solo_1p = _build_minimal_frame(
        vocab_hash=vocab.hash, catalog_hash=catalog.hash,
        kind=int(S.Kind.COMBAT), in_combat=True, floor=10, n_seats=1, acting_seat=0,
        seats=[_seat_row(0, ch_ic, 0, hp=60, mhp=80, blk=5, en=3, alive=1, ready=0)],
        creatures=[
            _cre_row(int(S.CreatureKind.PLAYER), 0, ch_ic, 60, 80, 5),
            _cre_row(int(S.CreatureKind.ENEMY), -1, mon_id, 50, 50, 0),
        ],
        cards=[_card_row(int(S.Zone.HAND), 0, 0, vocab["card"].index["STRIKE_IRONCLAD"], 0, 1, 1)],
        powers=[], intents=[_int_row(1, int_atk, 1, 12, -1)], options=[],
        actions=[
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 0, 1),
            _act_row(int(S.Verb.END_TURN), 0, -1, -1, -1),
        ],
    )

    # 1. Step-0 zero-init exact parity on all 3 frames
    for fname, raw_b in (("combat2p", f_combat_2p), ("rest2p", f_rest_2p), ("solo1p", f_solo_1p)):
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            o0 = net_base(b)
            o1 = net_coop(b)
        assert float((o0["logits"][0, : fr.n_actions] - o1["logits"][0, : fr.n_actions]).abs().max()) == 0.0, f"{fname}: step-0 logit drift"
        assert float((o0["value"] - o1["value"]).abs().max()) == 0.0, f"{fname}: step-0 value drift"

    # 2. Populate non-zero weights on ALL 4 output projections so every branch fires strongly
    assert net_coop.coop_control_v1 is not None
    with torch.no_grad():
        g = torch.Generator().manual_seed(20261221)
        for p_out in (
            net_coop.coop_control_v1.hand_out.weight,
            net_coop.coop_control_v1.seat_out.weight,
            net_coop.coop_control_v1.cre_out.weight,
            net_coop.coop_control_v1.rest_out.weight,
        ):
            p_out.copy_(torch.empty_like(p_out).normal_(0.0, 0.35, generator=g))

    # 2a. Solo 1-seat frame must STILL be exact 0.0 no-op!
    fr_solo = parse_frame(f_solo_1p)
    b_solo = tok.collate([tok.encode(fr_solo)])
    with torch.no_grad():
        assert float((net_base(b_solo)["logits"][0, : fr_solo.n_actions] - net_coop(b_solo)["logits"][0, : fr_solo.n_actions]).abs().max()) == 0.0

    # 2b. 2P COMBAT and 2P REST must genuinely change outputs (non-vacuous parity check)
    for fname, raw_b in (("combat2p", f_combat_2p), ("rest2p", f_rest_2p)):
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            delta = float((net_base(b)["logits"][0, : fr.n_actions] - net_coop(b)["logits"][0, : fr.n_actions]).abs().max())
        assert delta > 1e-3, f"{fname}: coop_control_v1 branch produced negligible delta ({delta})"

    # 3. Export .snm (fp32) and verify exact PyTorch <-> pure-.NET 9 parity across both 2P frames!
    ck_path = tmp_path / "coop_ctrl_test.pt"
    torch.save(
        {
            "ema": net_coop.state_dict(),
            "model": net_coop.state_dict(),
            "config": {"floors_scale": 50.0},
            "extra": {
                "model_config": model_config_dict(coop_mc),
                "tokenizer": {
                    "token_buckets": list(tc.token_buckets),
                    "coop_features": True,
                    "mend_target": True,
                    "forecast": False,
                    "calc": False,
                    "structured_obs": False,
                    "public_inputs_v2": False,
                },
            },
        },
        ck_path,
    )
    snm_path = tmp_path / "coop_ctrl_fp32.snm"
    export_spirenet_checkpoint(
        ck_path,
        snm_path,
        dtype="fp32",
        spire_server_dir=str(spirenet_py),
        vocab_dir=str(vocab_dir),
        character="COOP",
    )

    exe = _ensure_csharp_runner()
    for fname, raw_b in (("combat2p", f_combat_2p), ("rest2p", f_rest_2p)):
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            out = net_coop(b)
        pt_logits = out["logits"][0, : fr.n_actions].numpy()
        pt_val = float(out["value"][0])
        pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))

        fpath = tmp_path / f"{fname}.bin"
        fpath.write_bytes(raw_b)
        proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
        cs = json.loads(proc.stdout.strip())
        cs_logits = np.array(cs["logits"], dtype=np.float32)

        max_logit_diff = float(np.max(np.abs(pt_logits - cs_logits)))
        assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{fname}: top-1 mismatch"
        assert max_logit_diff < 5e-5, f"{fname}: coop_control_v1 logit diff {max_logit_diff} >= 5e-5"
        assert abs(pt_val - cs["value"]) < 5e-5, f"{fname}: value diff too high"
        assert abs(pt_pwin - cs["win_prob"]) < 5e-5, f"{fname}: pwin diff too high"


@pytest.mark.skipif(
    not ((REPO_ROOT / "third_party" / "spirenet" / "py" / "spire" / "coop_control_v2.py").exists()
         and (REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab" / "vocab.json").exists()),
    reason="Requires third_party/spirenet coop_control_v2 module and host vocab/catalog",
)
def test_spirenet_coop_control_v2_zero_init_solo_noop_and_csharp_parity(tmp_path: Path) -> None:
    """Verify coop_control_v2 (Table.VARS exact ally lethal save + team focus-fire lethal):
    1) Exact 0.0 Step-0 forward parity stacked on top of coop_control_v1,
    2) Exact 0.0 no-op on 1-seat solo frames even with non-zero weights,
    3) Strict fp32 numerical parity (<5e-5) between PyTorch and pure-.NET SpireNetModel.V22Coop.cs
       with live Table.VARS (Damage/Block/HitCount), ally-save, INTERCEPT dual-survival,
       FLANKING/KNOCKDOWN/TAG_TEAM lethal flip, and BELIEVE_IN_YOU energy-gift lethal flip."""
    spirenet_py = REPO_ROOT / "third_party" / "spirenet" / "py"
    vocab_dir = REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab"
    for mod in [m for m in list(sys.modules) if m == "spire" or m.startswith("spire.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(spirenet_py))

    from spire import schema as S
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.proto import parse_frame
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
    tc = TokenizerConfig(
        token_buckets=(64, 128, 256),
        coop_features=True,
        mend_target=True,
        forecast=False,
        calc=False,
        structured_obs=False,
        public_inputs_v2=False,
    )
    tok = Tokenizer(vocab, tc, native=False)

    base_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        coop_control_v1=True, coop_control_v2=False,
    )
    v2_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        coop_control_v1=True, coop_control_v2=True,
    )
    torch.manual_seed(54321)
    net_v1 = SpireNet(tok.layout, base_mc, catalog).eval()
    net_v2 = SpireNet(tok.layout, v2_mc, catalog).eval()
    missing, unexpected = net_v2.load_state_dict(net_v1.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("coop_control_v2.") for k in missing)

    def _seat_row(s: int, ch: int, cre_row: int, hp: int, mhp: int, blk: int, en: int, alive: int, ready: int) -> list[int]:
        r = [0] * 32
        r[int(S.SeatCol.SEAT)] = s
        r[int(S.SeatCol.CHARACTER_ID)] = ch
        r[int(S.SeatCol.CREATURE_ROW)] = cre_row
        r[int(S.SeatCol.HP)] = hp
        r[int(S.SeatCol.MAX_HP)] = mhp
        r[int(S.SeatCol.BLOCK)] = blk
        r[int(S.SeatCol.ENERGY)] = en
        r[int(S.SeatCol.MAX_ENERGY)] = 3
        r[int(S.SeatCol.ALIVE)] = alive
        r[int(S.SeatCol.READY_TO_END_TURN)] = ready
        return r

    def _cre_row(ck: int, seat: int, model_id: int, hp: int, mhp: int, blk: int = 0, alive: int = 1) -> list[int]:
        r = [0] * 16
        r[int(S.CreatureCol.KIND)] = ck
        r[int(S.CreatureCol.SEAT)] = seat
        r[int(S.CreatureCol.MODEL_ID)] = model_id
        r[int(S.CreatureCol.HP)] = hp
        r[int(S.CreatureCol.MAX_HP)] = mhp
        r[int(S.CreatureCol.BLOCK)] = blk
        r[int(S.CreatureCol.ALIVE)] = alive
        r[int(S.CreatureCol.HITTABLE)] = 1
        return r

    def _card_row(
        zone: int, seat: int, pos: int, cid: int, upg: int = 0, cost: int = 1, can_play: int = 1,
        var_off: int = 0, var_cnt: int = 0,
    ) -> list[int]:
        r = [0] * 25
        r[int(S.CardCol.ZONE)] = zone
        r[int(S.CardCol.SEAT)] = seat
        r[int(S.CardCol.POS)] = pos
        r[int(S.CardCol.CARD_ID)] = cid
        r[int(S.CardCol.UPGRADE_LEVEL)] = upg
        r[int(S.CardCol.ENERGY_COST)] = cost
        r[int(S.CardCol.HAND_FLAGS)] = int(S.HandFlag.CAN_PLAY) if can_play else 0
        r[int(S.CardCol.COUNT)] = 1
        r[int(S.CardCol.LINK_ROW)] = -1
        r[int(S.CardCol.VAR_OFF)] = var_off
        r[int(S.CardCol.VAR_CNT)] = var_cnt
        return r

    def _var_row(owner_row: int, vid: int, shown: int, base: int | None = None, flags: int = 0, tgt: int = -1) -> list[int]:
        r = [0] * 8
        r[int(S.VarCol.OWNER_TABLE)] = int(S.Table.CARDS)
        r[int(S.VarCol.OWNER_ROW)] = owner_row
        r[int(S.VarCol.TARGET_ROW)] = tgt
        r[int(S.VarCol.VAR_ID)] = vid
        r[int(S.VarCol.SHOWN)] = shown
        r[int(S.VarCol.BASE)] = shown if base is None else base
        r[int(S.VarCol.ENCHANTED)] = shown
        r[int(S.VarCol.FLAGS)] = flags
        return r

    def _pw_row(owner: int, pid: int, amt: int) -> list[int]:
        r = [0] * 10
        r[int(S.PowerCol.OWNER_ROW)] = owner
        r[int(S.PowerCol.POWER_ID)] = pid
        r[int(S.PowerCol.AMOUNT)] = amt
        r[int(S.PowerCol.APPLIER_ROW)] = -1
        return r

    def _int_row(owner: int, itype: int, hits: int, d0: int, d1: int, d2: int = -1, d3: int = -1) -> list[int]:
        r = [0] * 10
        r[int(S.IntentCol.OWNER_ROW)] = owner
        r[int(S.IntentCol.INTENT_TYPE)] = itype
        r[int(S.IntentCol.HITS)] = hits
        r[int(S.IntentCol.DMG_SEAT0)] = d0
        r[int(S.IntentCol.DMG_SEAT1)] = d1
        r[int(S.IntentCol.DMG_SEAT2)] = d2
        r[int(S.IntentCol.DMG_SEAT3)] = d3
        return r

    def _act_row(verb: int, seat: int, src_t: int, src_r: int, tgt: int) -> list[int]:
        r = [0] * 7
        r[int(S.ActionCol.VERB)] = verb
        r[int(S.ActionCol.SEAT)] = seat
        r[int(S.ActionCol.SRC_TABLE)] = src_t
        r[int(S.ActionCol.SRC_ROW)] = src_r
        r[int(S.ActionCol.TGT_ROW)] = tgt
        r[int(S.ActionCol.AUX)] = -1
        return r

    ch_ic = vocab["character"].index["IRONCLAD"]
    ch_si = vocab["character"].index["SILENT"]
    mon_id = next(v for k, v in vocab["monster"].index.items() if v > 1)
    int_atk = vocab["enum:IntentType"].index["Attack"]
    vid_dmg = vocab["var_name"].index["Damage"]
    vid_blk = vocab["var_name"].index["Block"]
    vid_hits = vocab["var_name"].index.get("HitCount", vocab["var_name"].index["Repeat"])

    # Live Table.VARS rows attached to hand cards (0..7)
    vars_2p = [
        _var_row(0, vid_blk, 12),      # INTERCEPT live block=12 -> dual-survival check
        _var_row(1, vid_blk, 10),      # LIFT live block=10 -> saves seat 1 (unblk=23 vs hp=18 -> 13 < 18!)
        _var_row(4, vid_dmg, 16),      # STRIKE_IRONCLAD boosted live dmg=16
        _var_row(6, vid_dmg, 14),      # Seat 1 playable attack live dmg=14
        _var_row(6, vid_hits, 2),      # Seat 1 2-hit attack -> 28 dmg!
        _var_row(7, vid_dmg, 30),      # Seat 1 3-cost unplayable attack (en=1 -> unlocked by +2E!)
    ]
    f_combat_2p = _build_minimal_frame(
        vocab_hash=vocab.hash, catalog_hash=catalog.hash,
        kind=int(S.Kind.COMBAT), in_combat=True, floor=45, n_seats=2, acting_seat=0,
        seats=[
            _seat_row(0, ch_ic, 0, hp=65, mhp=80, blk=12, en=3, alive=1, ready=0),
            _seat_row(1, ch_si, 1, hp=18, mhp=70, blk=5, en=1, alive=1, ready=0),
        ],
        creatures=[
            _cre_row(int(S.CreatureKind.PLAYER), 0, ch_ic, 65, 80, 12),
            _cre_row(int(S.CreatureKind.PLAYER), 1, ch_si, 18, 70, 5),
            _cre_row(int(S.CreatureKind.ENEMY), -1, mon_id, 55, 80, 10),  # EHP=65 (team_dmg=44, FLANKING->72 flips!)
            _cre_row(int(S.CreatureKind.ENEMY), -1, mon_id, 38, 60, 0),   # EHP=38 (team_dmg=44 -> lethal now!)
        ],
        cards=[
            _card_row(int(S.Zone.HAND), 0, 0, vocab["card"].index["INTERCEPT"], 1, 1, 1, var_off=0, var_cnt=1),
            _card_row(int(S.Zone.HAND), 0, 1, vocab["card"].index["LIFT"], 0, 1, 1, var_off=1, var_cnt=1),
            _card_row(int(S.Zone.HAND), 0, 2, vocab["card"].index["FLANKING"], 0, 2, 1),
            _card_row(int(S.Zone.HAND), 0, 3, vocab["card"].index["BELIEVE_IN_YOU"], 0, 0, 1),
            _card_row(int(S.Zone.HAND), 0, 4, vocab["card"].index["STRIKE_IRONCLAD"], 0, 1, 1, var_off=2, var_cnt=1),
            _card_row(int(S.Zone.HAND), 0, 5, vocab["card"].index["TAG_TEAM"], 0, 1, 1),
            _card_row(int(S.Zone.HAND), 1, 0, vocab["card"].index["STRIKE_SILENT"], 0, 1, 1, var_off=3, var_cnt=2),
            _card_row(int(S.Zone.HAND), 1, 1, vocab["card"].index["BLUDGEON"], 0, 3, 0, var_off=5, var_cnt=1),
        ],
        vars_rows=vars_2p,
        powers=[_pw_row(3, vocab["power"].index["FLANKING_POWER"], 1)],
        intents=[
            _int_row(2, int_atk, 1, 10, 12),
            _int_row(3, int_atk, 1, 6, 16),  # total 28 to seat 1 -> unblk=23 >= hp=18 (lethal! killing foe 3 saves seat 1!)
        ],
        options=[],
        actions=[
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 0, 1),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 1, 1),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 2, 2),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 3, 1),
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 4, 3),
            _act_row(int(S.Verb.END_TURN), 0, -1, -1, -1),
        ],
    )

    f_solo_1p = _build_minimal_frame(
        vocab_hash=vocab.hash, catalog_hash=catalog.hash,
        kind=int(S.Kind.COMBAT), in_combat=True, floor=10, n_seats=1, acting_seat=0,
        seats=[_seat_row(0, ch_ic, 0, hp=60, mhp=80, blk=5, en=3, alive=1, ready=0)],
        creatures=[
            _cre_row(int(S.CreatureKind.PLAYER), 0, ch_ic, 60, 80, 5),
            _cre_row(int(S.CreatureKind.ENEMY), -1, mon_id, 50, 50, 0),
        ],
        cards=[_card_row(int(S.Zone.HAND), 0, 0, vocab["card"].index["STRIKE_IRONCLAD"], 0, 1, 1, var_off=0, var_cnt=1)],
        vars_rows=[_var_row(0, vid_dmg, 9)],
        powers=[], intents=[_int_row(1, int_atk, 1, 12, -1)], options=[],
        actions=[
            _act_row(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS), 0, 1),
            _act_row(int(S.Verb.END_TURN), 0, -1, -1, -1),
        ],
    )

    # 1. Step-0 exact 0.0 parity
    for fname, raw_b in (("combat2p_v2", f_combat_2p), ("solo1p_v2", f_solo_1p)):
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            o0 = net_v1(b)
            o1 = net_v2(b)
        assert float((o0["logits"][0, : fr.n_actions] - o1["logits"][0, : fr.n_actions]).abs().max()) == 0.0, f"{fname}: step-0 drift"

    # 2. Populate non-zero weights on BOTH coop_control_v2 branches (plus v1) so everything fires strongly
    assert net_v2.coop_control_v2 is not None
    with torch.no_grad():
        g = torch.Generator().manual_seed(20261222)
        for p_out in (net_v2.coop_control_v2.hand_out.weight, net_v2.coop_control_v2.cre_out.weight):
            p_out.copy_(torch.empty_like(p_out).normal_(0.0, 0.35, generator=g))

    # 2a. Solo 1-seat frame must remain exact 0.0 no-op
    fr_solo = parse_frame(f_solo_1p)
    b_solo = tok.collate([tok.encode(fr_solo)])
    with torch.no_grad():
        assert float((net_v1(b_solo)["logits"][0, : fr_solo.n_actions] - net_v2(b_solo)["logits"][0, : fr_solo.n_actions]).abs().max()) == 0.0

    # 2b. 2P COMBAT must genuinely fire (non-vacuous parity check)
    fr2 = parse_frame(f_combat_2p)
    b2 = tok.collate([tok.encode(fr2)])
    with torch.no_grad():
        o1_2p = net_v1(b2)
        o2_2p = net_v2(b2)
    delta = float((o1_2p["logits"][0, : fr2.n_actions] - o2_2p["logits"][0, : fr2.n_actions]).abs().max())
    assert delta > 1e-3, f"coop_control_v2 produced negligible delta ({delta})"

    # 3. Export .snm (fp32) and verify exact PyTorch <-> pure-.NET 9 parity (<5e-5)
    ck_path = tmp_path / "coop_ctrl_v2_test.pt"
    torch.save(
        {
            "ema": net_v2.state_dict(),
            "model": net_v2.state_dict(),
            "config": {"floors_scale": 50.0},
            "extra": {
                "model_config": model_config_dict(v2_mc),
                "tokenizer": {
                    "token_buckets": list(tc.token_buckets),
                    "coop_features": True,
                    "mend_target": True,
                    "forecast": False,
                    "calc": False,
                    "structured_obs": False,
                    "public_inputs_v2": False,
                },
            },
        },
        ck_path,
    )
    snm_path = tmp_path / "coop_ctrl_v2_fp32.snm"
    export_spirenet_checkpoint(
        ck_path,
        snm_path,
        dtype="fp32",
        spire_server_dir=str(spirenet_py),
        vocab_dir=str(vocab_dir),
        character="COOP",
    )

    exe = _ensure_csharp_runner()
    pt_logits = o2_2p["logits"][0, : fr2.n_actions].numpy()
    pt_val = float(o2_2p["value"][0])
    pt_pwin = float(torch.sigmoid(o2_2p["pwin_logit"][0]))

    fpath = tmp_path / "combat2p_v2.bin"
    fpath.write_bytes(f_combat_2p)
    proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
    cs = json.loads(proc.stdout.strip())
    cs_logits = np.array(cs["logits"], dtype=np.float32)

    max_logit_diff = float(np.max(np.abs(pt_logits - cs_logits)))
    assert int(np.argmax(pt_logits)) == int(cs["best_action"]), "coop_control_v2: top-1 mismatch"
    assert max_logit_diff < 5e-5, f"coop_control_v2 logit diff {max_logit_diff} >= 5e-5"
    assert abs(pt_val - cs["value"]) < 5e-5, "coop_control_v2: value diff too high"


@pytest.mark.skipif(
    not ((REPO_ROOT / "third_party" / "spirenet" / "py" / "spire" / "draw_top_select_v1.py").exists()
         and (REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab" / "vocab.json").exists()),
    reason="Requires third_party/spirenet draw_top_select_v1 module and host vocab/catalog",
)
def test_spirenet_draw_top_select_v1_csharp_parity(tmp_path: Path) -> None:
    """Verify draw_top_select_v1 (Draw-Top POS=0/1 + CardSelect polarity for Dredge/Graveblast/ThinkingAhead/Discard):
    1) Exact 0.0 Step-0 forward parity on zero-init graft,
    2) Strict fp32 numerical parity (<5e-5) between PyTorch and pure-.NET SpireNetModel.V22DrawTopSelect.cs
       with non-zero weights on all 7 output projections (glob_in/post, draw_tok, choice_tok/logit, hand_tok/logit)."""
    spirenet_py = REPO_ROOT / "third_party" / "spirenet" / "py"
    vocab_dir = REPO_ROOT / "third_party" / "spirenet" / "host" / "vocab"
    for mod in [m for m in list(sys.modules) if m == "spire" or m.startswith("spire.")]:
        del sys.modules[mod]
    sys.path.insert(0, str(spirenet_py))

    from spire import schema as S
    from spire.model import ModelConfig, SpireNet, model_config_dict
    from spire.proto import parse_frame
    from spire.tokenize import Tokenizer, TokenizerConfig
    from spire.vocab import Catalog, Vocab

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
    tc = TokenizerConfig(
        token_buckets=(64, 128, 256),
        coop_features=False,
        forecast=False,
        calc=False,
        structured_obs=False,
        public_inputs_v2=False,
    )
    tok = Tokenizer(vocab, tc, native=False)

    base_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        draw_top_select_v1=False,
    )
    dts_mc = ModelConfig(
        d_model=64, n_layers=1, n_heads=2, d_ff=128, d_id=32, d_cond=32, d_static=32,
        seat_symmetry=True, value_bins=51, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.05,
        draw_top_select_v1=True,
    )
    torch.manual_seed(54321)
    net_base = SpireNet(tok.layout, base_mc, catalog).eval()
    net_dts = SpireNet(tok.layout, dts_mc, catalog).eval()
    missing, unexpected = net_dts.load_state_dict(net_base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("draw_top_select_v1.") for k in missing)

    def _pack_frame(
        *,
        kind: int,
        kind_sub: int,
        in_combat: bool,
        prompt_key: int,
        energy: int,
        cards: list[list[int]],
        vars_rows: list[list[int]],
        powers: list[list[int]],
        actions: list[list[int]],
    ) -> bytes:
        import struct

        ch_ic = vocab["character"].index["IRONCLAD"]
        mon_id = next(v for k, v in vocab["monster"].index.items() if v > 1)
        seat = [0] * 32
        seat[int(S.SeatCol.SEAT)] = 0
        seat[int(S.SeatCol.CHARACTER_ID)] = ch_ic
        seat[int(S.SeatCol.CREATURE_ROW)] = 0
        seat[int(S.SeatCol.HP)] = 64
        seat[int(S.SeatCol.MAX_HP)] = 80
        seat[int(S.SeatCol.ENERGY)] = energy
        seat[int(S.SeatCol.MAX_ENERGY)] = 3
        seat[int(S.SeatCol.ALIVE)] = 1

        cre_p = [0] * 16
        cre_p[int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
        cre_p[int(S.CreatureCol.SEAT)] = 0
        cre_p[int(S.CreatureCol.MODEL_ID)] = ch_ic
        cre_p[int(S.CreatureCol.HP)] = 64
        cre_p[int(S.CreatureCol.MAX_HP)] = 80
        cre_p[int(S.CreatureCol.ALIVE)] = 1
        cre_p[int(S.CreatureCol.HITTABLE)] = 1

        cre_e = [0] * 16
        cre_e[int(S.CreatureCol.KIND)] = int(S.CreatureKind.ENEMY)
        cre_e[int(S.CreatureCol.SEAT)] = -1
        cre_e[int(S.CreatureCol.MODEL_ID)] = mon_id
        cre_e[int(S.CreatureCol.HP)] = 70
        cre_e[int(S.CreatureCol.MAX_HP)] = 70
        cre_e[int(S.CreatureCol.ALIVE)] = 1
        cre_e[int(S.CreatureCol.HITTABLE)] = 1

        raw_b = bytearray(
            _build_minimal_frame(
                vocab_hash=vocab.hash,
                catalog_hash=catalog.hash,
                kind=kind,
                in_combat=in_combat,
                floor=22,
                n_seats=1,
                acting_seat=0,
                seats=[seat],
                creatures=[cre_p, cre_e],
                cards=cards,
                vars_rows=vars_rows,
                powers=powers,
                intents=[],
                options=[],
                actions=actions,
            )
        )
        # Patch GLOBAL[KIND_SUB]=1 and GLOBAL[PROMPT_KEY]=24
        struct.pack_into("<i", raw_b, (16 + int(S.G.KIND_SUB)) * 4, kind_sub)
        struct.pack_into("<i", raw_b, (16 + int(S.G.PROMPT_KEY)) * 4, prompt_key)
        return bytes(raw_b)

    def _card(zone: int, pos: int, cid: int, upg: int = 0, cost: int = 1, can_play: int = 1, pile: int = 0, var_off: int = -1, var_cnt: int = 0) -> list[int]:
        r = [0] * 25
        r[int(S.CardCol.ZONE)] = zone
        r[int(S.CardCol.SEAT)] = 0
        r[int(S.CardCol.POS)] = pos
        r[int(S.CardCol.COUNT)] = 1
        r[int(S.CardCol.CARD_ID)] = cid
        r[int(S.CardCol.UPGRADE_LEVEL)] = upg
        r[int(S.CardCol.ENERGY_COST)] = cost
        r[int(S.CardCol.HAND_FLAGS)] = int(S.HandFlag.CAN_PLAY) if can_play else 0
        r[int(S.CardCol.LINK_ROW)] = -1
        r[int(S.CardCol.VAR_OFF)] = var_off
        r[int(S.CardCol.VAR_CNT)] = var_cnt
        r[int(S.CardCol.AUX)] = pile
        return r

    def _var(owner_row: int, vid: int, shown: int) -> list[int]:
        r = [0] * 8
        r[int(S.VarCol.OWNER_TABLE)] = int(S.Table.CARDS)
        r[int(S.VarCol.OWNER_ROW)] = owner_row
        r[int(S.VarCol.TARGET_ROW)] = -1
        r[int(S.VarCol.VAR_ID)] = vid
        r[int(S.VarCol.SHOWN)] = shown
        r[int(S.VarCol.BASE)] = shown
        return r

    def _act(verb: int, src_t: int, src_r: int, tgt: int = -1) -> list[int]:
        r = [0] * 7
        r[int(S.ActionCol.VERB)] = verb
        r[int(S.ActionCol.SEAT)] = 0
        r[int(S.ActionCol.SRC_TABLE)] = src_t
        r[int(S.ActionCol.SRC_ROW)] = src_r
        r[int(S.ActionCol.TGT_ROW)] = tgt
        r[int(S.ActionCol.AUX)] = -1
        return r

    cid_strike = vocab["card"].index["STRIKE_IRONCLAD"]
    cid_bludgeon = vocab["card"].index["BLUDGEON"]
    cid_shrug = vocab["card"].index["SHRUG_IT_OFF"]
    cid_pommel = vocab["card"].index["POMMEL_STRIKE"]
    vid_dmg = vocab["var_name"].index["Damage"]
    vid_blk = vocab["var_name"].index["Block"]
    pile_hand = vocab["enum:PileType"].index["Hand"]
    pk_dredge = vocab["prompt_key"].index["cards/DREDGE.selectionScreenPrompt"]
    pk_think = vocab["prompt_key"].index["cards/THINKING_AHEAD.selectionScreenPrompt"]
    pk_discard = vocab["prompt_key"].index["card_selection/TO_DISCARD"]
    pw_lute = vocab["power"].index.get("LOST_LUTE_POWER", 0)

    frames = {
        "dredge_select": _pack_frame(
            kind=int(S.Kind.CARD_SELECT), kind_sub=0, in_combat=True, prompt_key=pk_dredge, energy=2,
            cards=[
                _card(int(S.Zone.CHOICE), 0, cid_strike, upg=0, cost=1, var_off=0, var_cnt=1),
                _card(int(S.Zone.CHOICE), 1, cid_bludgeon, upg=1, cost=3, var_off=1, var_cnt=1),
                _card(int(S.Zone.CHOICE), 2, cid_shrug, upg=0, cost=1, var_off=2, var_cnt=1),
                _card(int(S.Zone.DRAW), 0, cid_pommel, upg=0, cost=1),
                _card(int(S.Zone.DRAW), 1, cid_strike, upg=0, cost=1),
            ],
            vars_rows=[_var(0, vid_dmg, 6), _var(1, vid_dmg, 42), _var(2, vid_blk, 8)],
            powers=[],
            actions=[
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 0),
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 1),
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 2),
            ],
        ),
        "thinking_ahead_e0": _pack_frame(
            kind=int(S.Kind.CARD_SELECT), kind_sub=0, in_combat=True, prompt_key=pk_think, energy=0,
            cards=[
                _card(int(S.Zone.CHOICE), 0, cid_strike, upg=0, cost=1, pile=pile_hand),
                _card(int(S.Zone.CHOICE), 1, cid_bludgeon, upg=1, cost=3, pile=pile_hand),
            ],
            vars_rows=[],
            powers=[[0, pw_lute, 1, 0, 0, 0, -1, 0, 0, 0]] if pw_lute > 0 else [],
            actions=[
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 0),
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 1),
            ],
        ),
        "discard_select": _pack_frame(
            kind=int(S.Kind.CARD_SELECT), kind_sub=int(S.CardSelectSub.HAND_DISCARD), in_combat=True, prompt_key=pk_discard, energy=1,
            cards=[
                _card(int(S.Zone.CHOICE), 0, cid_strike, upg=0, cost=1, pile=pile_hand),
                _card(int(S.Zone.CHOICE), 1, cid_bludgeon, upg=0, cost=3, pile=pile_hand),
            ],
            vars_rows=[],
            powers=[],
            actions=[
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 0),
                _act(int(S.Verb.SELECT_CARD), int(S.Table.CARDS), 1),
            ],
        ),
        "combat_draw_top": _pack_frame(
            kind=int(S.Kind.COMBAT), kind_sub=0, in_combat=True, prompt_key=0, energy=1,
            cards=[
                _card(int(S.Zone.HAND), 0, cid_pommel, upg=0, cost=1, can_play=1, var_off=0, var_cnt=1),
                _card(int(S.Zone.HAND), 1, cid_bludgeon, upg=0, cost=3, can_play=0, var_off=1, var_cnt=1),
                _card(int(S.Zone.DRAW), 0, cid_shrug, upg=1, cost=1),
                _card(int(S.Zone.DRAW), 1, cid_strike, upg=0, cost=1),
            ],
            vars_rows=[_var(0, vid_dmg, 9), _var(1, vid_dmg, 32)],
            powers=[[0, pw_lute, 1, 0, 0, 0, -1, 0, 0, 0]] if pw_lute > 0 else [],
            actions=[
                _act(int(S.Verb.PLAY_CARD), int(S.Table.CARDS), 0, 1),
                _act(int(S.Verb.END_TURN), -1, -1),
            ],
        ),
    }

    # 1. Step-0 exact 0.0 parity
    for fname, raw_b in frames.items():
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            o0 = net_base(b)
            o1 = net_dts(b)
        assert float((o0["logits"][0, : fr.n_actions] - o1["logits"][0, : fr.n_actions]).abs().max()) == 0.0, f"{fname}: step-0 drift"

    # 2. Populate non-zero weights on all 7 output projections so every branch fires strongly
    assert net_dts.draw_top_select_v1 is not None
    with torch.no_grad():
        g = torch.Generator().manual_seed(20261226)
        dts = net_dts.draw_top_select_v1
        for p_out in (
            dts.glob_in_out.weight,
            dts.glob_post_out.weight,
            dts.draw_tok_out.weight,
            dts.choice_tok_out.weight,
            dts.choice_logit_out.weight,
            dts.hand_tok_out.weight,
            dts.hand_logit_out.weight,
        ):
            p_out.copy_(torch.empty_like(p_out).normal_(0.0, 0.35, generator=g))

    # 3. Export .snm (fp32) and verify exact PyTorch <-> pure-.NET 9 parity across all 4 frames!
    ck_path = tmp_path / "dts1_test.pt"
    torch.save(
        {
            "ema": net_dts.state_dict(),
            "model": net_dts.state_dict(),
            "config": {"floors_scale": 50.0},
            "extra": {
                "model_config": model_config_dict(dts_mc),
                "tokenizer": {
                    "token_buckets": list(tc.token_buckets),
                    "coop_features": False,
                    "forecast": False,
                    "calc": False,
                    "structured_obs": False,
                    "public_inputs_v2": False,
                },
            },
        },
        ck_path,
    )
    snm_path = tmp_path / "dts1_fp32.snm"
    export_spirenet_checkpoint(
        ck_path,
        snm_path,
        dtype="fp32",
        spire_server_dir=str(spirenet_py),
        vocab_dir=str(vocab_dir),
        character="IRONCLAD",
    )

    exe = _ensure_csharp_runner()
    for fname, raw_b in frames.items():
        fr = parse_frame(raw_b)
        b = tok.collate([tok.encode(fr)])
        with torch.no_grad():
            o_base = net_base(b)
            out = net_dts(b)
        delta = float((o_base["logits"][0, : fr.n_actions] - out["logits"][0, : fr.n_actions]).abs().max())
        assert delta > 1e-3, f"{fname}: draw_top_select_v1 produced negligible delta ({delta})"

        pt_logits = out["logits"][0, : fr.n_actions].numpy()
        pt_val = float(out["value"][0])
        pt_pwin = float(torch.sigmoid(out["pwin_logit"][0]))

        fpath = tmp_path / f"{fname}.bin"
        fpath.write_bytes(raw_b)
        proc = subprocess.run([str(exe), "--infer-snm", str(snm_path), str(fpath)], capture_output=True, text=True, check=True)
        cs = json.loads(proc.stdout.strip())
        cs_logits = np.array(cs["logits"], dtype=np.float32)

        max_logit_diff = float(np.max(np.abs(pt_logits - cs_logits)))
        assert int(np.argmax(pt_logits)) == int(cs["best_action"]), f"{fname}: top-1 mismatch"
        assert max_logit_diff < 5e-5, f"{fname}: draw_top_select_v1 logit diff {max_logit_diff} >= 5e-5"
        assert abs(pt_val - cs["value"]) < 5e-5, f"{fname}: value diff too high"
        assert abs(pt_pwin - cs["win_prob"]) < 5e-5, f"{fname}: pwin diff too high"
    assert abs(pt_pwin - cs["win_prob"]) < 5e-5, "coop_control_v2: pwin diff too high"


