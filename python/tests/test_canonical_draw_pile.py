from __future__ import annotations

import dataclasses
import random

import pytest

from sts2_rl.observation import (
    DrawPileEntry,
    ObservationFormatError,
    canonicalize,
    decode_observation,
    encode_observation,
)
import fixture_support as fs


def test_canonical_draw_pile_100_shuffles_zero_change() -> None:
    base = fs.create_visible_base()
    reference = encode_observation(base)
    canonical = canonicalize(base)
    assert canonical.combat.draw_pile == (
        DrawPileEntry(11, 0, 2),
        DrawPileEntry(11, 1, 2),
        DrawPileEntry(12, 0, 1),
        DrawPileEntry(13, 0, 1),
    )

    entries = [
        fs.entry(13, 0, 1),
        fs.entry(11, 1, 1),
        fs.entry(12, 0, 1),
        fs.entry(11, 0, 1),
        fs.entry(11, 1, 1),
        fs.entry(11, 0, 1),
    ]
    rng = random.Random(20261218)

    for iteration in range(100):
        shuffled = entries.copy()
        rng.shuffle(shuffled)
        candidate = dataclasses.replace(
            base,
            combat=dataclasses.replace(base.combat, draw_pile=tuple(shuffled)),
        )
        frame = encode_observation(candidate)
        assert frame == reference, f"draw order leaked on iteration {iteration}"
        assert canonicalize(candidate) == canonical
        assert decode_observation(frame) == canonical

    # Positive control: changing the visible multiset (not order) must change bytes.
    changed = dataclasses.replace(
        base,
        combat=dataclasses.replace(
            base.combat,
            draw_pile=(DrawPileEntry(11, 0, 1), DrawPileEntry(11, 1, 2),
                       DrawPileEntry(12, 0, 1), DrawPileEntry(13, 0, 2)),
        ),
    )
    assert encode_observation(changed) != reference


def test_draw_pile_limits_and_positive_counts() -> None:
    base = fs.create_visible_base()
    with pytest.raises(ObservationFormatError, match="count must be positive"):
        canonicalize(dataclasses.replace(
            base,
            combat=dataclasses.replace(base.combat, draw_pile=(DrawPileEntry(11, 0, 0),)),
        ))
    with pytest.raises(ObservationFormatError, match="too many draw pile entries"):
        canonicalize(dataclasses.replace(
            base,
            combat=dataclasses.replace(
                base.combat, draw_pile=tuple(DrawPileEntry(i, 0, 1) for i in range(257))
            ),
        ))
    with pytest.raises(ObservationFormatError, match="card count exceeds limit"):
        canonicalize(dataclasses.replace(
            base,
            combat=dataclasses.replace(
                base.combat,
                draw_pile=(DrawPileEntry(1, 0, 600), DrawPileEntry(2, 0, 425)),
            ),
        ))
