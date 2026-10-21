"""Shared synthetic fixtures (no PDF, no model downloads, no LLM)."""

from __future__ import annotations

import pytest

from amtgraph.chunking import Chunk


@pytest.fixture
def toy_chunks() -> list[Chunk]:
    texts = [
        ("Hydraulic Systems > Accumulators", "The accumulator is charged with nitrogen. An engine-driven pump (EDP) supplies the accumulator."),
        ("Hydraulic Systems > Pumps", "The EDP is mounted on the engine gearbox. A shear section protects the pump drive."),
        ("Landing Gear > Brakes", "The brake accumulator is an emergency source of power for the brakes."),
        ("Landing Gear > Tires", "Tires are inflated with dry nitrogen to prevent corrosion inside the wheel."),
        ("Landing Gear > Steering", "Nose wheel steering uses a metering valve and a compensator."),
    ]
    return [Chunk(f"1-{i + 1:03d}", 1, sec, "1-1", txt, f"Toy > {sec}") for i, (sec, txt) in enumerate(texts)]
