# atlas-mm

A small simulated exchange in Python, and two market makers on it: programs that keep offering to buy and to sell, to earn the gap between their two prices. One follows a formula, the other was trained with reinforcement learning (PPO).

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/held-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/held-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/held-wide-light.svg">
  <img src=".github/readme/held-narrow-light.svg" width="100%" alt="Units held at each of 5,000 steps of the same market. The formula stays at 0 for 1,594 steps, falls to minus 41, comes back near 0 and ends at minus 51, with 370 trades. PPO goes back and forth between 0 and 5 for 1,500 steps, falls to minus 30 and stays there, with 2,488 trades.">
</picture></p>

Units held during one run, below zero when more were sold than bought. The further from zero, the more a change in price can cost. The grey block is PPO buying 5 units at one step and selling them at the next. The formula holds 5 units or fewer for 86 percent of the run, PPO for 39. Both lose money: the formula 1.51 and PPO 37.67, where one unit costs about 100. An agent that picks its prices at random loses 5.70.

## Try it

It needs Python 3.11 or later, and no GPU.

```bash
git clone https://github.com/alepot55/atlas-mm
cd atlas-mm
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 90 passed
pytest -q

# the four checks with Z3
python scripts/run_verification.py
```

The runs of the figure load the trained model, which needs PyTorch:

```bash
# on Linux: the smaller build, without CUDA
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[rl]"
python scripts/run_simulation.py --output-dir results
```

This takes about half a minute, prints the first two rows of the table below and draws four plots in `results/`.

## PPO loses more than random prices

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/profit-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/profit-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/profit-wide-light.svg">
  <img src=".github/readme/profit-narrow-light.svg" width="100%" alt="Profit over the same 5,000 steps. The formula ends at minus 1.51, the agent with random prices at minus 5.70. PPO is at minus 37.27 after 1,500 steps and ends at minus 37.67.">
</picture></p>

| Seed 42 | Profit | Trades | Units held, std. dev. |
| --- | --- | --- | --- |
| Formula | -1.51 | 370 | 7.27 |
| PPO | -37.67 | 2,488 | 15.17 |
| Random | -5.70 | 688 | 42.49 |

PPO was trained for 500,000 steps. Its reward is the change in profit minus a penalty for the units it holds. In this run the penalty averages 5 per step and the profit moves by about 0.02, so the units it holds weigh far more than the money it loses.

It holds fewer units than the random agent, and trades 3.6 times as often. The buying and selling of 5 units fills most of its first 1,500 steps, and by then it has lost 37.27. After step 2,477 it makes no more trades.

In 2,479 of its 2,488 trades its order met an offer that was already there. Compared with the market price of the moment, those trades cost it 38.55. The random agent made 653 of them, for 6.52.

With seeds 0 to 9 PPO ends last in all ten runs, and the formula ends ahead of the random agent in seven. The ten runs are [in the reference](#reference).

The first published run, of February 2026, lost count of part of the trades and gave PPO the volatility in other units than in training, so PPO was trained and the runs were done again in December 2026. The old run ended at -1.69 for the formula, -19.23 for PPO and -5.78 for random.

**PPO was trained once, and another training gives another result.** The model of the first published run had the same settings and was trained before the correction. On the corrected simulation it ends the run above at -6.81, and with seeds 0 to 9 it ends ahead of the random agent in six.

## What Z3 checks

Z3 is a solver that can prove a statement for every input. Here it proves four statements about a simplified model, written by hand in [properties.py](src/atlas_mm/verification/properties.py). It does not read the code of the engine.

| Statement | What the check covers |
| --- | --- |
| The best offer to buy stays below the best offer to sell | One order at a fixed price arrives. If it does not trade, Z3 works out the result. If it trades, the result is written into the model |
| The formula sells above the price at which it buys | Every positive setting, before the prices are rounded to the cent. It takes as given that the logarithm of a number above 1 is positive |
| Holding units, the formula lowers its prices. Owing units, it raises them | Every positive setting, before rounding. This does not bring the units back to zero: the run above ends at -51 |
| The better price trades first | It is written into the model as a rule, so the check only rules out a contradiction |

The model has no cancellations, no orders without a price limit and no queue of orders at the same price. The engine has all three, and 23 of the 90 tests are on it.

## Limits

- **PPO was trained on four price histories**, seeds 42 to 45, repeated until the end. The first 3,000 prices of the figure are among them.
- **Nobody in the run trades on what the price is doing.** `MomentumTrader` should, but it waits for a move of 0.1 percent in 20 steps. The largest one is 0.01 percent, so it never trades.
- **The orders of the other traders are never cancelled**, because `cancel_rate` has no effect. When the formula's run ends, 46,115 orders are waiting.
- **The engine is plain Python**: 134,000 orders per second when it was measured in February 2026, and between 114,000 and 196,000 on a shared server in December. `python scripts/benchmark_engine.py` measures it on your machine.

## Reference

<details>
<summary>The runs on seeds 0 to 9</summary>
<br>

Profit at the end of each run. A seed fixes the prices and the orders of the other traders, and the model of PPO is the same in all ten. `python scripts/run_simulation.py --seed 0 --output-dir results` gives the formula and PPO.

| Seed | Formula | PPO | Random |
| --- | --- | --- | --- |
| 0 | -3.49 | -62.89 | -5.33 |
| 1 | 0.38 | -79.60 | -6.57 |
| 2 | -4.02 | -43.61 | -3.18 |
| 3 | -3.33 | -93.35 | -7.41 |
| 4 | 1.62 | -73.02 | -8.94 |
| 5 | -4.48 | -63.86 | -2.31 |
| 6 | -2.85 | -56.51 | -3.58 |
| 7 | -0.51 | -98.36 | -11.02 |
| 8 | -10.40 | -45.79 | -4.80 |
| 9 | -0.68 | -73.03 | -10.30 |

</details>

<details>
<summary>Use the order book from Python</summary>
<br>

```python
from atlas_mm.engine.matching import MatchingEngine
from atlas_mm.engine.orders import OrderType, Side

engine = MatchingEngine(tick_size=0.01)
first, _ = engine.process_order(Side.ASK, 100.02, 5, "ann")
engine.process_order(Side.ASK, 100.01, 5, "bob")
engine.process_order(Side.BID, 99.99, 5, "cat")

# dan buys 8 at any price: 5 from the better offer, 3 from the next
_, fills = engine.process_order(Side.BID, None, 8, "dan", OrderType.MARKET)
print([(fill.price, fill.quantity) for fill in fills])
# [(100.01, 5), (100.02, 3)]

engine.cancel(first)
print(engine.book.get_book_state(depth=5))
# {'bids': [(99.99, 5)], 'asks': [], 'mid_price': None, 'spread': None}
```

The best price trades first, and at the same price the oldest order. Prices are rounded to `tick_size`. An order at any price trades what it can, and the rest is dropped.

</details>

<details>
<summary>Write your own market maker</summary>
<br>

A market maker is a class with a `quote` method. It gets the state of the market and returns its two prices and quantities. `state` also has `best_bid`, `best_ask`, `volatility_estimate`, `order_imbalance` and `time_remaining`. Save this in the folder of the repository:

```python
import sys

sys.path.insert(0, "scripts")
from run_simulation import run_agent_simulation

from atlas_mm.agents.base import MarketMakingAgent, Quote


class TwoCents(MarketMakingAgent):
    """Buys two cents below the market price, sells two cents above it."""

    def quote(self, state):
        bid = self.snap_to_tick(state.mid_price - 0.02)
        ask = self.snap_to_tick(state.mid_price + 0.02)
        buy = 5 if self.inventory < self.max_inventory else 0
        sell = 5 if self.inventory > -self.max_inventory else 0
        return Quote(bid, ask, bid_quantity=buy, ask_quantity=sell)


run = run_agent_simulation(TwoCents("two-cents", max_inventory=50), n_steps=5000, seed=42)
print(run["n_fills"], "trades, profit", round(run["pnl_series"][-1], 2))
print("units at the end:", run["inventory_series"][-1])
```

```
15 trades, profit 2.08
units at the end: -50
```

It trades 15 times and earns a little on the market where the other three lose. It ends at its limit of 50 units.

</details>

<details>
<summary>The formula and its settings</summary>
<br>

The formula is the one of Avellaneda and Stoikov, from 2008.

```
middle = price - held * gamma * sigma^2 * tau
spread = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / kappa)
```

It buys at `middle - spread / 2` and sells at `middle + spread / 2`, rounded to the cent.

| Name | What it is | In the run |
| --- | --- | --- |
| `gamma` | how much it dislikes holding units | 50 |
| `kappa` | how fast the chance of a trade falls with the distance from the price | 50 |
| `sigma` | volatility over the last 20 steps, per year | median 0.0126 |
| `tau` | share of the run that is left | from 1 to 0 |

Holding 10 units at the start of the run, it lowers both prices by 8 cents. The shift shrinks with `tau`. In the last 150 steps it is under half a cent, while prices are rounded to the cent, and the units go from -1 to -51.

It offers 5 units on each side and stops buying at 50 units, or selling at -50. PPO and the random agent have the same limits. The limit is checked before an order of 5 is sent, so the random agent reaches 53.

</details>

<details>
<summary>What PPO sees and does, and how to train it</summary>
<br>

| PPO | |
| --- | --- |
| It sees | units held, volatility, gap between the best offers, time left, balance of the orders in the five best prices of each side, profit |
| It chooses | the distance of its prices from the market price, 1 to 5 cents, and a shift of both, -2 to 2 cents |
| Reward per step | change in profit - 0.01 x units held^2 |
| At the end | a penalty of about 0.10 for each unit held |

[environment.py](src/atlas_mm/simulation/environment.py) is a Gymnasium environment, `MarketMakingEnv`, with these settings in `EnvConfig`.

```bash
pip install -e ".[rl]"
python scripts/train_rl.py --timesteps 500000
```

The model of the figure took 23 minutes on one CPU core, with PyTorch 2.16.0 and Stable-Baselines3 2.9.2. The result goes to `models/ppo_mm.zip`, in the place of the model of the figure. To keep that one use `--output models/new`. With other versions of PyTorch and Stable-Baselines3 the same seed gives another model, so the numbers above will not come back.

</details>

<details>
<summary>Commands and files</summary>
<br>

| In `scripts` | What it does |
| --- | --- |
| `run_simulation.py` | Runs the formula and PPO on the same market. Takes `--n-steps` (5000), `--seed` (42) and `--output-dir` (`assets`) |
| `run_verification.py` | Runs the four checks with Z3 |
| `benchmark_engine.py` | Times 100,000 orders |
| `train_rl.py` | Trains PPO. Takes `--timesteps` (500000), `--n-envs` (4), `--seed` (42) and `--output` |

`run_simulation.py` looks for `models/ppo_mm.zip` in the current folder, and picks prices at random if there is none. This is how the third row of the table is made, and it needs no PyTorch:

```bash
cd results
python ../scripts/run_simulation.py --output-dir .
```

| Folder in `src/atlas_mm` | What is there |
| --- | --- |
| `engine` | the order book and the matching |
| `simulation` | the price (a random walk with GARCH volatility), the orders of the other traders, the training environment |
| `agents` | the formula and PPO |
| `verification` | the four checks |
| `evaluation` | the metrics and the plots |

[draw.py](.github/readme/draw.py) replays the three runs, prints their numbers and draws the two figures. With seeds after the font it prints the numbers of those runs.

</details>

<details>
<summary>References and citation</summary>
<br>

- M. Avellaneda and S. Stoikov (2008). High-frequency trading in a limit order book. Quantitative Finance, 8(3), 217-224.
- O. Guéant, C.-A. Lehalle and J. Fernandez-Tapia (2013). Dealing with the inventory risk: a solution to the market making problem. Mathematics and Financial Economics, 7(4), 477-507.
- T. Spooner, J. Fearnley, R. Savani and A. Koukorinis (2018). Market making via reinforcement learning. AAMAS 2018.

```bibtex
@software{potenza2026atlasmm,
  author = {Potenza, Alessandro},
  title = {atlas-mm: a limit order book simulator with two market makers},
  year = {2026},
  url = {https://github.com/alepot55/atlas-mm}
}
```

</details>

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/atlas-mm/).
