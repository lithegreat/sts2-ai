"""Structured STS2 entity priors for warm-starting EntityTokenTransformer embeddings.

Extracts static domain attributes (cost, card type, rarity, target, base damage/block,
keywords, mechanic tags, relic/power/monster/potion polarity) from STS2 model definitions
into schemas/entity_priors_v1.json and projects them orthogonally into entity_embedding
without changing the 5.23M architecture or .s2m player-mod format.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_VOCAB_PATH = Path(r"D:\ss_ai\schemas\vocab_v1.json")
DEFAULT_PRIORS_PATH = Path(r"D:\ss_ai\schemas\entity_priors_v1.json")
DEFAULT_DECOMP_ROOT = Path(r"D:\ss_ai\.tools\decomp_all")

_BASE_CTOR_RE = re.compile(
    r":\s*base\(\s*(-?\d+)\s*,\s*CardType\.(\w+)\s*,\s*CardRarity\.(\w+)\s*,\s*TargetType\.(\w+)"
)
_DAMAGE_VAR_RE = re.compile(r"new\s+DamageVar\(\s*(\d+(?:\.\d+)?)m")
_BLOCK_VAR_RE = re.compile(r"new\s+BlockVar\(\s*(\d+(?:\.\d+)?)m")
_CARDS_VAR_RE = re.compile(r"new\s+CardsVar\(\s*(\d+)m?")
_ENERGY_VAR_RE = re.compile(r"new\s+EnergyVar\(\s*(\d+)m?")
_REPEAT_VAR_RE = re.compile(r"new\s+RepeatVar\(\s*(\d+)m?")
_RELIC_RARITY_RE = re.compile(r"RelicRarity\.(\w+)")
_POWER_TYPE_RE = re.compile(r"PowerType\.(\w+)")
_POTION_RARITY_RE = re.compile(r"PotionRarity\.(\w+)")
_MONSTER_HP_RE = re.compile(r"(?:MinInitialHp|MaxInitialHp)\s*=>\s*(\d+)")

_CARD_TYPES = ("Attack", "Skill", "Power", "Status", "Curse", "Quest")
_CARD_RARITIES = ("Basic", "Common", "Uncommon", "Rare", "Special", "Ancient", "Event", "Curse", "Status", "Token")
_TARGET_TYPES = ("Self", "AnyEnemy", "AllEnemies", "RandomEnemy", "None", "AnyAlly", "AnyPlayer", "Osty")
_CARD_KEYWORDS = ("Exhaust", "Innate", "Ethereal", "Retain", "Unplayable", "Sly", "Eternal")
_MECHANIC_PATTERNS: tuple[tuple[str, str], ...] = (
    ("strength", r"StrengthPower"),
    ("dexterity", r"DexterityPower"),
    ("vulnerable", r"VulnerablePower"),
    ("weak", r"WeakPower"),
    ("frail", r"FrailPower"),
    ("poison", r"PoisonPower"),
    ("doom", r"DoomPower"),
    ("block_gain", r"CreatureCmd\.GainBlock|BlockVar"),
    ("damage_deal", r"DamageCmd\.Attack|DamageVar"),
    ("aoe", r"AllEnemies|TargetingAllOpponents"),
    ("multi_hit", r"RepeatVar|WithHitCount"),
    ("draw", r"CardPileCmd\.Draw|CardsVar"),
    ("exhaust_act", r"CardCmd\.Exhaust|CardKeyword\.Exhaust"),
    ("discard_act", r"CardCmd\.Discard"),
    ("energy_gain", r"PlayerCmd\.GainEnergy|EnergyVar"),
    ("heal", r"CreatureCmd\.Heal"),
    ("self_damage", r"DamageCmd\.Damage|LoseHp"),
    ("upgrade_act", r"CardCmd\.Upgrade"),
    ("create_card", r"CardPileCmd\.AddGeneratedCard|CreateCard"),
    ("orb", r"OrbCmd\."),
    ("stars", r"Stars|GainStars"),
    ("summon", r"Osty|Summon"),
    ("cost_x", r"HasEnergyCostX\s*=>\s*true"),
)

_PREFIX_ORDER = (
    "CARD",
    "RELIC",
    "POWER",
    "MONSTER",
    "ENCOUNTER",
    "EVENT",
    "POTION",
    "ENCHANTMENT",
    "MODIFIER",
    "CARD_SELECT_CONTEXT",
    "DOMINION",
    "REST_SITE_OPTION",
    "CHARACTER",
    "AFFLICTION",
    "SCREEN_CONTEXT",
    "ACT",
    "ORB",
    "RUN",
)

# Total fixed prior feature dimension:
# 18 prefix one-hots + 6 card_type + 10 rarity + 8 target + 7 keywords + 23 mechanics + 8 scalar stats = 80
PRIOR_DIM = len(_PREFIX_ORDER) + len(_CARD_TYPES) + len(_CARD_RARITIES) + len(_TARGET_TYPES) + len(_CARD_KEYWORDS) + len(_MECHANIC_PATTERNS) + 8


def _slug_upper(name: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return s.upper()


def _load_vocab_entries(vocab_path: Path) -> list[str]:
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    entries = raw["entries"]
    if isinstance(entries, list):
        return [str(e) for e in entries]
    ordered = sorted(((int(idx), str(key)) for key, idx in entries.items()), key=lambda x: x[0])
    return [k for _, k in ordered]


def _encode_card_cs(text: str) -> dict[str, Any]:
    info: dict[str, Any] = {}
    m = _BASE_CTOR_RE.search(text)
    if m:
        info["cost"] = int(m.group(1))
        info["card_type"] = m.group(2)
        info["rarity"] = m.group(3)
        info["target"] = m.group(4)
    dmg = _DAMAGE_VAR_RE.search(text)
    if dmg:
        info["damage"] = float(dmg.group(1))
    blk = _BLOCK_VAR_RE.search(text)
    if blk:
        info["block"] = float(blk.group(1))
    drw = _CARDS_VAR_RE.search(text)
    if drw:
        info["draw"] = float(drw.group(1))
    en = _ENERGY_VAR_RE.search(text)
    if en:
        info["energy"] = float(en.group(1))
    rep = _REPEAT_VAR_RE.search(text)
    if rep:
        info["hits"] = float(rep.group(1))
    info["keywords"] = [kw for kw in _CARD_KEYWORDS if f"CardKeyword.{kw}" in text]
    info["mechanics"] = [tag for tag, pat in _MECHANIC_PATTERNS if re.search(pat, text)]
    return info


def build_priors_from_decomp(
    *,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    decomp_root: Path = DEFAULT_DECOMP_ROOT,
    output_path: Path = DEFAULT_PRIORS_PATH,
) -> dict[str, dict[str, Any]]:
    """Parse decompiled STS2 model definitions and save schemas/entity_priors_v1.json."""
    vocab_keys = _load_vocab_entries(vocab_path)

    folder_map = {
        "CARD": decomp_root / "MegaCrit.Sts2.Core.Models.Cards",
        "RELIC": decomp_root / "MegaCrit.Sts2.Core.Models.Relics",
        "POWER": decomp_root / "MegaCrit.Sts2.Core.Models.Powers",
        "MONSTER": decomp_root / "MegaCrit.Sts2.Core.Models.Monsters",
        "POTION": decomp_root / "MegaCrit.Sts2.Core.Models.Potions",
    }

    slug_to_file: dict[tuple[str, str], Path] = {}
    for prefix, folder in folder_map.items():
        if not folder.exists():
            continue
        for cs_path in folder.glob("*.cs"):
            stem = cs_path.stem
            slug_to_file[(prefix, _slug_upper(stem))] = cs_path
            if prefix == "POWER" and stem.endswith("Power"):
                slug_to_file[(prefix, _slug_upper(stem[:-5]))] = cs_path

    priors: dict[str, dict[str, Any]] = {}
    for key in vocab_keys:
        if "." not in key:
            continue
        prefix, entry = key.split(".", 1)
        cs_file = slug_to_file.get((prefix, entry))
        if cs_file is None:
            continue
        text = cs_file.read_text(encoding="utf-8", errors="ignore")
        if prefix == "CARD":
            priors[key] = _encode_card_cs(text)
        elif prefix == "RELIC":
            rm = _RELIC_RARITY_RE.search(text)
            mechs = [tag for tag, pat in _MECHANIC_PATTERNS if re.search(pat, text)]
            priors[key] = {"rarity": rm.group(1) if rm else "Common", "mechanics": mechs}
        elif prefix == "POWER":
            pm = _POWER_TYPE_RE.search(text)
            mechs = [tag for tag, pat in _MECHANIC_PATTERNS if re.search(pat, text)]
            priors[key] = {"power_type": pm.group(1) if pm else "Buff", "mechanics": mechs}
        elif prefix == "POTION":
            pm = _POTION_RARITY_RE.search(text)
            mechs = [tag for tag, pat in _MECHANIC_PATTERNS if re.search(pat, text)]
            priors[key] = {"rarity": pm.group(1) if pm else "Common", "mechanics": mechs}
        elif prefix == "MONSTER":
            hps = [int(x) for x in _MONSTER_HP_RE.findall(text)]
            mechs = [tag for tag, pat in _MECHANIC_PATTERNS if re.search(pat, text)]
            priors[key] = {"hp": max(hps) if hps else 0, "mechanics": mechs}

    payload = {"version": 1, "prior_dim": PRIOR_DIM, "entries": priors}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return priors


def prior_matrix_from_files(
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    priors_path: Path = DEFAULT_PRIORS_PATH,
    vocab_capacity: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [vocab_capacity, PRIOR_DIM] normalized prior matrix and boolean coverage mask."""
    vocab_keys = _load_vocab_entries(vocab_path)
    raw = json.loads(priors_path.read_text(encoding="utf-8"))
    entries: dict[str, dict[str, Any]] = raw.get("entries", {})

    mat = np.zeros((vocab_capacity, PRIOR_DIM), dtype=np.float32)
    covered = np.zeros((vocab_capacity,), dtype=np.bool_)

    prefix_idx = {k: i for i, k in enumerate(_PREFIX_ORDER)}
    ctype_idx = {k: i for i, k in enumerate(_CARD_TYPES)}
    rarity_idx = {k: i for i, k in enumerate(_CARD_RARITIES)}
    target_idx = {k: i for i, k in enumerate(_TARGET_TYPES)}
    kw_idx = {k: i for i, k in enumerate(_CARD_KEYWORDS)}
    mech_idx = {tag: i for i, (tag, _) in enumerate(_MECHANIC_PATTERNS)}

    off_ctype = len(_PREFIX_ORDER)
    off_rarity = off_ctype + len(_CARD_TYPES)
    off_target = off_rarity + len(_CARD_RARITIES)
    off_kw = off_target + len(_TARGET_TYPES)
    off_mech = off_kw + len(_CARD_KEYWORDS)
    off_scalar = off_mech + len(_MECHANIC_PATTERNS)

    for vid, key in enumerate(vocab_keys):
        if vid >= vocab_capacity:
            break
        prefix = key.split(".", 1)[0]
        if prefix in prefix_idx:
            mat[vid, prefix_idx[prefix]] = 1.5
        info = entries.get(key)
        if not info:
            continue
        covered[vid] = True

        ct = info.get("card_type")
        if ct in ctype_idx:
            mat[vid, off_ctype + ctype_idx[ct]] = 1.5
        rar = info.get("rarity")
        if rar in rarity_idx:
            mat[vid, off_rarity + rarity_idx[rar]] = 0.8
        tgt = info.get("target")
        if tgt in target_idx:
            mat[vid, off_target + target_idx[tgt]] = 1.0
        for kw in info.get("keywords", ()):
            if kw in kw_idx:
                mat[vid, off_kw + kw_idx[kw]] = 1.0
        for tag in info.get("mechanics", ()):
            if tag in mech_idx:
                mat[vid, off_mech + mech_idx[tag]] = 1.0

        cost = info.get("cost")
        if cost is not None:
            mat[vid, off_scalar + 0] = max(-1.0, min(5.0, float(cost))) / 3.0
        dmg = float(info.get("damage", 0.0))
        if dmg > 0:
            mat[vid, off_scalar + 1] = math.log1p(dmg) / 4.0
        blk = float(info.get("block", 0.0))
        if blk > 0:
            mat[vid, off_scalar + 2] = math.log1p(blk) / 4.0
        drw = float(info.get("draw", 0.0))
        if drw > 0:
            mat[vid, off_scalar + 3] = min(drw, 5.0) / 3.0
        en = float(info.get("energy", 0.0))
        if en > 0:
            mat[vid, off_scalar + 4] = min(en, 5.0) / 3.0
        hits = float(info.get("hits", 0.0))
        if hits > 0:
            mat[vid, off_scalar + 5] = min(hits, 6.0) / 3.0
        hp = float(info.get("hp", 0.0))
        if hp > 0:
            mat[vid, off_scalar + 6] = math.log1p(hp) / 6.0
        pt = info.get("power_type")
        if pt == "Buff":
            mat[vid, off_scalar + 7] = 1.0
        elif pt == "Debuff":
            mat[vid, off_scalar + 7] = -1.0

    # L2-normalize non-zero rows so orthogonal projection preserves exact cosine similarity.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    nz = norms[:, 0] > 1e-8
    mat[nz] /= norms[nz]
    return mat, covered


@torch.no_grad()
def apply_entity_priors(
    model: torch.nn.Module,
    *,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    priors_path: Path = DEFAULT_PRIORS_PATH,
    blend: float = 0.75,
    seed: int = 2026,
) -> int:
    """Inject structured entity priors into model.entity_embedding.weight via orthogonal projection.

    Args:
        blend: 1.0 replaces embeddings with prior + tiny uniqueness jitter (ideal for fresh runs);
               0.0 < blend < 1.0 blends prior into existing embeddings (e.g. warm-start / rare-card boost).
    Returns:
        Number of vocabulary entries updated with structured priors.
    """
    if not priors_path.exists():
        raise FileNotFoundError(f"entity priors file not found: {priors_path}")
    emb = getattr(model, "entity_embedding", None)
    if emb is None or not isinstance(emb, torch.nn.Embedding):
        raise ValueError("model does not expose entity_embedding: nn.Embedding")

    vocab_cap, d_model = emb.weight.shape
    prior_mat, covered = prior_matrix_from_files(vocab_path, priors_path, vocab_capacity=vocab_cap)

    # Deterministic orthonormal projection [PRIOR_DIM, d_model] preserving pairwise cosine similarities.
    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((d_model, PRIOR_DIM), dtype=np.float32)
    q, _ = np.linalg.qr(gauss, mode="reduced")  # [d_model, PRIOR_DIM] with orthonormal columns
    projected = prior_mat @ q.T  # [vocab_cap, d_model]

    # Match existing embedding RMS scale so initial logits & gradients stay well-conditioned.
    existing = emb.weight.detach().cpu().float().numpy()
    target_norm = float(np.mean(np.linalg.norm(existing[2:min(vocab_cap, 256)], axis=1)))
    if target_norm < 1e-4:
        target_norm = 0.02 * math.sqrt(d_model)

    jitter = rng.standard_normal((vocab_cap, d_model), dtype=np.float32) * (0.15 * target_norm / math.sqrt(d_model))
    prior_emb = projected * target_norm + jitter

    updated = existing.copy()
    idx = np.where(covered)[0]
    b = float(max(0.0, min(1.0, blend)))
    updated[idx] = (1.0 - b) * existing[idx] + b * prior_emb[idx]
    updated[0] = 0.0  # preserve padding_idx=0

    emb.weight.copy_(torch.from_numpy(updated).to(device=emb.weight.device, dtype=emb.weight.dtype))
    invalidate = getattr(model, "invalidate_eval_cache", None)
    if callable(invalidate):
        invalidate()
    return int(len(idx))


if __name__ == "__main__":
    out = build_priors_from_decomp()
    print(f"Generated {DEFAULT_PRIORS_PATH} with {len(out)} entity priors (dim={PRIOR_DIM}).")
