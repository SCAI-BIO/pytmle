"""Seed plumbing shared by the package.

All package-owned randomness is derived from the single root seed passed to
``PyTMLE.fit(seed=...)``.  :func:`_spawn` splits that root into independent
``np.random.SeedSequence`` streams, and :func:`_seed_int` converts a stream
into the plain non-negative integer that scikit-learn's ``random_state`` and
``torch.manual_seed`` expect.

``None`` is propagated unchanged everywhere, so omitting the seed keeps the
historical fresh-entropy behaviour.
"""

import numbers
from typing import List, Optional, Union

import numpy as np

#: Internal seed value: a root integer or a spawned ``SeedSequence`` child.
SeedLike = Optional[Union[int, np.integer, np.random.SeedSequence]]


def _validate_seed(seed) -> Optional[int]:
    """Normalize a user-facing seed and reject values NumPy cannot use."""
    if seed is None:
        return None
    if isinstance(seed, bool):
        raise TypeError("seed must be None or a non-negative integer, got bool.")
    if isinstance(seed, np.integer):
        seed = int(seed)
    if not isinstance(seed, numbers.Integral):
        raise TypeError(
            "seed must be None or a non-negative integer, "
            f"got {type(seed).__name__}."
        )
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed}.")
    return seed


def _spawn(seed: SeedLike, n: int) -> List[Optional[np.random.SeedSequence]]:
    """Spawn ``n`` independent children from a seed.

    ``None`` yields ``n`` ``None`` children without constructing a
    ``SeedSequence``.  An existing ``SeedSequence`` is spawned directly -- it
    must never be wrapped in ``SeedSequence(...)`` again, because a child
    carries a nonzero ``spawn_key`` and re-wrapping would collapse streams.

    The ``i``-th child depends only on the parent and ``i``, not on ``n`` or on
    what is spawned later, so appending a new stream does not change existing
    results.
    """
    if seed is None:
        return [None] * n
    if isinstance(seed, np.random.SeedSequence):
        return list(seed.spawn(n))
    if isinstance(seed, np.integer):
        seed = int(seed)
    if not isinstance(seed, numbers.Integral):
        raise TypeError(
            "seed must be None, an integer, or a numpy SeedSequence, "
            f"got {type(seed).__name__}."
        )
    return list(np.random.SeedSequence(int(seed)).spawn(n))


def _seed_int(seed: SeedLike) -> Optional[int]:
    """Convert a seed stream to an integer usable by sklearn and torch."""
    if seed is None:
        return None
    if isinstance(seed, np.random.SeedSequence):
        return int(seed.generate_state(1, dtype=np.uint32)[0])
    if isinstance(seed, np.integer):
        seed = int(seed)
    if not isinstance(seed, numbers.Integral):
        raise TypeError(
            "seed must be None, an integer, or a numpy SeedSequence, "
            f"got {type(seed).__name__}."
        )
    seed = int(seed)
    if 0 <= seed < 2**32:
        return seed
    return int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint32)[0])


def _seed_torch(seed: SeedLike) -> None:
    """Seed torch's global RNG, if torch is installed and a seed is given."""
    if seed is None:
        return
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(_seed_int(seed))
