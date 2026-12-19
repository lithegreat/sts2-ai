"""Strict-POMDP observation enums, protocol limits, and immutable DTOs (schema v4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class ObservationFormatError(ValueError):
    """Raised when an observation violates the protocol or its limits."""


class ScreenKind(IntEnum):
    COMBAT = 0
    MAP = 1
    EVENT = 2
    SHOP = 3
    REWARD = 4
    REST_SITE = 5
    CARD_SELECT = 6
    GAME_OVER = 7


class RunOutcome(IntEnum):
    NONE = 0
    VICTORY = 1
    DEFEAT = 2
    ABANDONED = 3


class CardCostKind(IntEnum):
    NORMAL = 0
    X = 1
    UNPLAYABLE = 2


class CardTargetKind(IntEnum):
    NONE = 0
    ENEMY = 1
    ALLY = 2
    SELF = 3
    ALL_ENEMIES = 4
    ALL_ALLIES = 5
    OTHER = 6
    ANY_PLAYER = 7


class VisibleIntentKind(IntEnum):
    UNKNOWN = 0
    ATTACK = 1
    DEFEND = 2
    BUFF = 3
    DEBUFF = 4
    ESCAPE = 5
    HEAL = 6
    SUMMON = 7
    SLEEP = 8
    STUN = 9
    STATUS_CARD = 10
    DEATH_BLOW = 11


class MapNodeKind(IntEnum):
    UNKNOWN = 0
    MONSTER = 1
    ELITE = 2
    BOSS = 3
    REST_SITE = 4
    SHOP = 5
    TREASURE = 6
    EVENT = 7
    ANCIENT = 8


class OptionKind(IntEnum):
    PROCEED = 0
    SKIP = 1
    LEAVE = 2
    EVENT_OPTION = 3
    CARD_REWARD = 4
    RELIC_REWARD = 5
    POTION_REWARD = 6
    GOLD_REWARD = 7
    SHOP_CARD = 8
    SHOP_RELIC = 9
    SHOP_POTION = 10
    SHOP_CARD_REMOVAL = 11
    REST_OPTION = 12
    CARD_SELECT_CHOICE = 13
    CONFIRM = 14
    MAP_CHOICE = 15


MAX_HAND_CARDS = 10
MAX_DRAW_ENTRIES = 256
MAX_DRAW_CARDS = 1024
MAX_PILE_CARDS = 256
MAX_ALLIES = 8
MAX_ENEMIES = 12
MAX_POWERS = 64
MAX_POTIONS = 12
MAX_ORBS = 10
MAX_RELICS = 64
MAX_MAP_NODES = 128
MAX_MAP_EDGES = 512
MAX_CHOICES = 64
MAX_TARGET_PREVIEWS = 120
MAX_PARENT_ITEMS = 16
NO_MAP_NODE = 0xFFFF


@dataclass(frozen=True)
class SummaryState:
    screen_kind: int = ScreenKind.COMBAT
    act_index: int = 0
    ascension_level: int = 0
    run_outcome: int = RunOutcome.NONE
    act_floor: int = 0
    total_floor: int = 0
    context_id: int = 0
    select_min: int = 0
    select_max: int = 0
    selected_count: int = 0
    player_count: int = 1
    boss_encounter_id: int = 0
    second_boss_encounter_id: int = 0
    shop_removal_count: int = 0
    shop_removal_price: int = 0
    act_combats_done: int = 0
    act_elites_done: int = 0
    last_elite_id: int = 0
    history_room_steps: int = 0
    history_last_action: int = 0
    history_declined_rewards: int = 0


@dataclass(frozen=True)
class PotionToken:
    potion_id: int = 0
    target_kind: int = CardTargetKind.NONE
    usable: int = 0
    discardable: int = 0


@dataclass(frozen=True)
class OrbToken:
    orb_id: int
    passive_value: int
    evoke_value: int


@dataclass(frozen=True)
class PowerToken:
    power_id: int
    amount: int
    display_amount: int


@dataclass(frozen=True)
class RelicToken:
    relic_id: int
    stack_count: int
    counter: int
    used_up: int
    trigger_armed: int = 0


@dataclass(frozen=True)
class CardToken:
    card_id: int
    upgrade_level: int
    cost_kind: int
    cost: int
    target_kind: int
    playable: int
    preview_damage: int
    preview_block: int
    preview_hits: int
    flags: int
    enchantment_id: int
    affliction_id: int


@dataclass(frozen=True)
class DrawPileEntry:
    card_id: int
    upgrade_level: int
    count: int


@dataclass(frozen=True)
class VisibleIntent:
    kind: int
    damage: int
    hits: int
    block: int
    intent_flags: int = 0


@dataclass(frozen=True)
class AllyToken:
    monster_id: int
    is_player: int
    hp: int
    max_hp: int
    block: int
    powers: tuple[PowerToken, ...]


@dataclass(frozen=True)
class EnemyToken:
    monster_id: int
    hp: int
    max_hp: int
    block: int
    powers: tuple[PowerToken, ...]
    visible_intent: VisibleIntent
    passive_turn_damage: int = 0
    passive_lethal: int = 0
    forecast_damage: int = 0
    forecast_attack_pct: int = 0
    forecast_buff_pct: int = 0
    forecast_debuff_pct: int = 0


@dataclass(frozen=True)
class HandTargetPreview:
    hand_slot: int
    enemy_slot: int
    damage: int
    lethal: int = 0


@dataclass(frozen=True)
class MapNodeToken:
    col: int
    row: int
    kind: int
    visited: int


@dataclass(frozen=True)
class MapEdge:
    from_local: int
    to_local: int


@dataclass(frozen=True)
class OptionToken:
    option_kind: int
    entity_id: int
    upgrade_level: int
    price: int
    enabled: int
    amount: int
    selected: int = 0
    enchantment_id: int = 0
    option_flags: int = 0
    preview_cost_delta: int = 0
    preview_damage_delta: int = 0
    preview_block_delta: int = 0


@dataclass(frozen=True)
class PlayerState:
    character_id: int = 0
    hp: int = 0
    max_hp: int = 0
    block: int = 0
    energy: int = 0
    max_energy: int = 0
    stars: int = 0
    orb_slots: int = 0
    arrow_slots: int = 0
    available_arrows: int = 0
    gold: int = 0
    potion_slots: tuple[PotionToken, ...] = ()
    powers: tuple[PowerToken, ...] = ()
    relics: tuple[RelicToken, ...] = ()
    orbs: tuple[OrbToken, ...] = ()
    master_deck: tuple[CardToken, ...] = ()


@dataclass(frozen=True)
class CombatView:
    turn_number: int = 0
    round_number: int = 0
    hand: tuple[CardToken, ...] = ()
    draw_pile: tuple[DrawPileEntry, ...] = ()
    discard_pile: tuple[CardToken, ...] = ()
    exhaust_pile: tuple[CardToken, ...] = ()
    allies: tuple[AllyToken, ...] = ()
    enemies: tuple[EnemyToken, ...] = ()
    target_previews: tuple[HandTargetPreview, ...] = ()


@dataclass(frozen=True)
class MapState:
    nodes: tuple[MapNodeToken, ...] = ()
    edges: tuple[MapEdge, ...] = ()
    current_node: int = NO_MAP_NODE


@dataclass(frozen=True)
class ChoiceState:
    options: tuple[OptionToken, ...] = ()
    parent_screen_kind: int = ScreenKind.COMBAT
    parent_item_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class ObservationSnapshot:
    summary: SummaryState = field(default_factory=SummaryState)
    player: PlayerState = field(default_factory=PlayerState)
    combat: CombatView = field(default_factory=CombatView)
    map: MapState = field(default_factory=MapState)
    choices: ChoiceState = field(default_factory=ChoiceState)
