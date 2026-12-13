import numpy as np

from rvla.ram import RamSearch


def test_finds_a_16_bit_value_at_an_odd_address_across_a_byte_carry():
    rng = np.random.default_rng(0)

    def memory(value):
        mem = rng.integers(0, 256, 4096, dtype=np.uint8)
        mem[1001:1003] = [value & 255, value >> 8]
        return mem

    search = RamSearch(memory(250))
    value = 250
    # 250 -> 252 leaves the high byte alone, so the high byte by itself must not match.
    steps = [("up", 252), ("up", 260), ("same", 260), ("down", 240), ("up", 600), ("down", 250)]
    for comparison, value in steps * 6:
        search.filter(comparison, memory(value))
    assert [(c.offset, c.width, c.value) for c in search.candidates(5)] == [(1001, 2, value)]
