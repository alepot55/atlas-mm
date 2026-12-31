import numpy as np
import pytest

from atlas_mm.market.exact import Model, Rules
from atlas_mm.market.kernel import Kernel


def small_kernel(n: int = 5) -> Kernel:
    """A market of five lots with rates written by hand, quick to solve."""
    r = np.random.default_rng(3)
    shape = (3, n, n)
    lots = np.arange(n)
    q, v = lots[None, :, None, None], lots[None, None, None, :]
    noise = lambda *s: 0.5 + r.random(s)  # noqa: E731
    add = 2.0 * noise(*shape, n) * (v > 0) * 0.5**v
    shrink = noise(*shape, n) * (v <= q) * 0.5**v
    restart = noise(n, n)
    jump = np.array([0, 0, 0, 0.9, 0.1, 0, 0, 0])
    return Kernel(
        1.0, add, shrink * (v > 0), 0.6 * shrink, 0.3 * shrink * (v > 0),
        0.8 * noise(*shape) / (1 + lots[None, :, None]), 0.02 * noise(*shape, n),
        restart / restart.sum(), jump,
    )  # fmt: skip


@pytest.fixture(scope="session")
def small() -> Model:
    return Model(small_kernel(), Rules(latency=0.05, risk=0.02, maker_fee=-0.3, max_held=2))
