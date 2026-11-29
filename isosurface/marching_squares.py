"""2-D marching-squares connection table for a single quad face.

A face has cyclic corners c0..c3 and cyclic edges e0..e3, where edge ``et``
joins corner ``t`` to corner ``(t+1) mod 4``.  Bit t of the pattern is set when
corner t is inside.

Non-ambiguous patterns have a unique pairing.  The two diagonally-opposite
patterns (0101 and 1010) are ambiguous: their pairing is selected by the
bilinear asymptotic decider (saddle inside vs outside).
"""

from typing import Tuple

# Each value is a tuple of edge-index pairs (one isocline segment per pair).
# Ambiguous patterns store (saddle_inside_pairing, saddle_outside_pairing).
MS = {
    0b0000: (),
    0b1111: (),
    # single inside corner: pair the two edges meeting at that corner.
    0b0001: ((3, 0),),
    0b0010: ((0, 1),),
    0b0100: ((1, 2),),
    0b1000: ((2, 3),),
    # single outside corner: same two edges wrap that corner.
    0b1110: ((3, 0),),
    0b1101: ((0, 1),),
    0b1011: ((1, 2),),
    0b0111: ((2, 3),),
    # adjacent pair of inside corners: two segments, one at each run end.
    0b0011: ((3, 0), (1, 2)),
    0b0110: ((0, 1), (2, 3)),
    0b1100: ((0, 3), (1, 2)),
    0b1001: ((0, 1), (2, 3)),
    # diagonally opposite inside corners (ambiguous): decider selects.
    0b0101: (
        ((0, 3), (1, 2)),   # saddle inside: caps around inside corners c0,c2
        ((0, 1), (2, 3)),   # saddle outside: outer ring
    ),
    0b1010: (
        ((0, 1), (2, 3)),   # saddle inside: caps around inside corners c1,c3
        ((0, 3), (1, 2)),   # saddle outside: outer ring
    ),
}


def face_segments(pattern: int, saddle_inside: bool
                  ) -> Tuple[Tuple[int, int], ...]:
    entry = MS[pattern]
    if not entry:
        return ()
    if pattern in (0b0101, 0b1010):
        return entry[0] if saddle_inside else entry[1]
    return entry
