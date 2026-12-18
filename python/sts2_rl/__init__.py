"""STS2 strict-POMDP training package (schema v2 observation & action contract)."""

from .action_mask import (
    ACTION_COUNT,
    ACTION_MASK_BYTES,
    action_mask_bytes,
    build_action_mask,
    discard_potion_action,
    play_card_action,
    select_option_action,
    use_potion_action,
)
from .observation import (
    ObservationFormatError,
    ObservationSnapshot,
    canonicalize,
    decode_observation,
    encode_observation,
)
from .protocol import ProtocolError, pack_frame, unpack_frame
from .vocab import NONE_ID, UNKNOWN_ID, VocabTable

__all__ = [
    "ACTION_COUNT",
    "ACTION_MASK_BYTES",
    "NONE_ID",
    "UNKNOWN_ID",
    "ObservationFormatError",
    "ObservationSnapshot",
    "ProtocolError",
    "VocabTable",
    "action_mask_bytes",
    "build_action_mask",
    "canonicalize",
    "decode_observation",
    "discard_potion_action",
    "encode_observation",
    "pack_frame",
    "play_card_action",
    "select_option_action",
    "unpack_frame",
    "use_potion_action",
]
