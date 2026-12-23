# atlas-mm

A small simulated exchange in Python, and two market makers on it: programs that keep offering to buy and to sell, to earn the gap between their two prices. One follows a formula, the other was trained with reinforcement learning (PPO).

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/held-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/held-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/held-wide-light.svg">
  <img src=".github/readme/held-narrow-light.svg" width="100%" alt="Units held at each of 5,000 steps of the same market. The formula stays at 0 for 1,594 steps, falls to minus 38, comes back near 0 and ends at minus 51, with 284 trades. PPO moves between minus 53 and 10, ends at 10, and makes 1,424 trades.">
</picture></p>

Units held during one run, below zero when more were sold than bought. The further from zero, the more a change in price can cost. The formula holds 5 units or fewer for 85 percent of the run, PPO for 24. Both lose money: the formula 1.69 and PPO 19.23, where one unit costs about 100. An agent that picks its prices at random loses 5.78.

## Try it

It needs Python 3.11 or later, and no GPU.

```bash
git clone https://github.com/alepot55/atlas-mm
cd atlas-mm
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# 85 passed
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

## In this run PPO loses more than random prices

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/profit-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/profit-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/profit-wide-light.svg">
  <img src=".github/readme/profit-narrow-light.svg" width="100%" alt="Profit over the same 5,000 steps. The formula ends at minus 1.69, the agent with random prices at minus 5.78, PPO at minus 19.23.">
</picture></p>

| Seed 42 | Profit | Trades | Units held, std. dev. |
| --- | --- | --- | --- |
| Formula | -1.69 | 284 | 7.19 |
| PPO | -19.23 | 1,424 | 22.40 |
| Random | -5.78 | 672 | 40.97 |

PPO was trained for 500,000 steps. Its reward is the change in profit minus a penalty for the units it holds. In this run the penalty averages 5 per step and the profit moves by about 0.01, so training mostly reduced the penalty.

It holds fewer units than the random agent, and trades twice as often. In 1,421 of its 1,424 trades its order met an offer that was already there. Compared with the market price of the moment, those trades cost it 19.20. The random agent made 643 of them, for 6.56.

**One run does not say which of PPO and random loses more.** With seeds 0 to 9 the formula ends ahead of PPO in eight runs, and PPO ends behind the random agent in seven.

The simulation also loses count of some trades. When an order that waits is traded in part, the script forgets it, and what is left of it can still trade. It misses 75 trades of the formula and 3 of PPO. The cause is two lines, [190 and 194 of run_simulation.py](scripts/run_simulation.py#L190-L194). Without them the run above ends at -1.51 for the formula, -3.52 for PPO and -5.70 for random, and PPO ends behind random in five of the ten seeds.

## What Z3 checks

Z3 is a solver that can prove a statement for every input. Here it proves four statements about a simplified model, written by hand in [properties.py](src/atlas_mm/verification/properties.py). It does not read the code of the engine.

| Statement | What the check covers |
| --- | --- |
| The best offer to buy stays below the best offer to sell | One order at a fixed price arrives. If it does not trade, Z3 works out the result. If it trades, the result is written into the model |
| The formula sells above the price at which it buys | Every positive setting, before the prices are rounded to the cent. It takes as given that the logarithm of a number above 1 is positive |
| Holding units, the formula lowers its prices. Owing units, it raises them | Every positive setting, before rounding. This does not bring the units back to zero: the run above ends at -51 |
| The better price trades first | It is written into the model as a rule, so the check only rules out a contradiction |

The model has no cancellations, no orders without a price limit and no queue of orders at the same price. The engine has all three, and 23 of the 85 tests are on it.

## Limits

- **PPO reads the volatility in other units than in training.** `run_simulation.py` gives it the volatility per year, `environment.py` trained it on the volatility per step, about 2,400 times smaller. So the run above is not a fair test of what it learned.
- **PPO was trained on four price histories**, seeds 42 to 45, repeated until the end. The first 3,000 prices of the figure are among them. Training miscounts trades in the same way as the simulation.
- **Nobody in the run trades on what the price is doing.** `MomentumTrader` should, but it waits for a move of 0.1 percent in 20 steps. The largest one is 0.01 percent, so it never trades.
- **The orders of the other traders are never cancelled**, because `cancel_rate` has no effect. When the formula's run ends, 46,123 orders are waiting.
- **The engine is plain Python**: 134,000 orders per second when it was measured in February 2026. `python scripts/benchmark_engine.py` measures it on your machine.

## Reference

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

It offers 5 units on each side and stops buying at 50 units, or selling at -50. PPO and the random agent have the same limits. The limit is checked before an order of 5 is sent, so PPO reaches -53.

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
pip install -e ".[rl]" rich
python scripts/train_rl.py --timesteps 500000
```

This takes about half an hour on one CPU core. `rich` draws the progress bar, and training does not start without it. The result goes to `models/ppo_mm.zip`, in the place of the model of the figure. To keep that one use `--output models/new`. With other versions of PyTorch and Stable-Baselines3 the same seed gives another model, so the numbers above will not come back.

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

[draw.py](.github/readme/draw.py) replays the three runs, prints their numbers and draws the two figures.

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
