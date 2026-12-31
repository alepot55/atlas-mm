# atlas-mm

A market maker is a program that keeps offering to buy and to sell, to earn the gap between its two prices. This repository measures a real market from ten recorded days, computes the best a market maker can do in it, and compares that with a known formula and with reinforcement learning (PPO). Then it plays them on other recorded days.

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/choices-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/choices-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/choices-wide-light.svg">
  <img src=".github/readme/choices-narrow-light.svg" width="100%" alt="A grid of 16 by 16 squares, one for each pair of queues. The best policy wants only to buy when the queue of buyers is long and the queue of sellers is shorter, only to sell in the opposite case, both at two pairs in the middle, and nothing when both are very short or very long.">
</picture></p>

What the best policy wants when it holds nothing and has no orders, for each pair of queues at the two best prices. A lot is 50,000 coins. It waits on the side with more orders, because the price tends to move away from that side, and only where the queue is already long: a short queue is often about to run out.

The market is DOGEUSDT, a perpetual future on Binance, in October 2023. The gap between its best prices is one step of the price, a *tick*, more than 99 percent of the time, so what a market maker decides is when to wait in a queue and when to leave it.

## In the measured market only the computed policy earns

| Policy | Score | Profit | Trades |
| --- | --- | --- | --- |
| Best possible | +4.0 | +5.8 | 67 |
| Formula | -51.4 | -48.7 | 247 |
| Formula, not in short queues | -1.5 | -1.5 | 5 |
| Always both orders | -97.2 | -81.3 | 362 |
| PPO, seed 0 | 0.0 | 0.0 | 0 |
| PPO, seed 1 | 0.0 | 0.0 | 0 |
| PPO, seed 2 | 0.0 | 0.0 | 0 |
| PPO, seed 3 | 0.0 | 0.0 | 0 |
| PPO, seed 4 | 0.0 | 0.0 | 0 |

Ticks per hour and trades per hour in the measured market, for one small order on each side. One tick was 0.017 percent of the price. The score is the profit minus a penalty for the units held, 0.001 x units^2 per second. A program that never trades scores 0. These numbers are computed from linear equations over all the 395,136 states of the market, not simulated. What is uncertain is the measured market itself.

- **Best possible** is found by policy iteration on those equations. No other way to place these orders scores more in this market.
- **Formula** is what is left of Avellaneda and Stoikov (2008) when the gap is one tick: stop buying at a number of units held, stop selling at the opposite. The best number was 1. The version that also stays out of short queues is the best of 18.
- **PPO** learns not to trade, with all five seeds. The network is not what stops it: taught to copy the best policy, the same network scores +3.8. The settings were chosen among about 20 tried with seed 0. Stopped earlier, or paid more for each trade in training, PPO traded and lost.

**It depends on a rebate.** The table assumes that the exchange pays the market maker 0.3 ticks for each trade, half of a hundredth of a percent. This is an assumption, not the fee of an account. With no rebate the best policy is not to trade:

| Rebate, ticks | Score | Trades |
| --- | --- | --- |
| 0.6 | +47.5 | 217 |
| 0.5 | +28.4 | 169 |
| 0.4 | +13.7 | 123 |
| 0.3 | +4.0 | 67 |
| 0.25 | +1.3 | 42 |
| 0.2 | 0.0 | 4 |
| 0.15 | 0.0 | 0 |
| 0 | 0.0 | 0 |

**It depends on speed.** The time between a decision and its effect, with the rebate of 0.3 ticks:

| Delay, milliseconds | Score | Trades |
| --- | --- | --- |
| 1 | +4.8 | 72 |
| 3 | +4.6 | 69 |
| 10 | +4.0 | 67 |
| 30 | +3.0 | 59 |
| 100 | +1.6 | 49 |
| 300 | +0.4 | 33 |

## On recorded days it earns only in a calm market

<p><picture>
  <source media="(min-width: 1100px) and (prefers-color-scheme: dark)" srcset=".github/readme/days-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/days-narrow-dark.svg">
  <source media="(min-width: 1100px)" srcset=".github/readme/days-wide-light.svg">
  <img src=".github/readme/days-narrow-light.svg" width="100%" alt="Profit of the best policy added up from 2 October to 30 November 2023. Measured once, it ends at -52,539 ticks. Measured again every day, it ends at +1,608.">
</picture></p>

**Measured once, the best policy stops working when the market changes.** On the ten days it was measured on it made +7.3 ticks per hour. On 16 other days of October it made -18.2: a profit on 7 of the 8 days before 23 October, a day of large moves, and a loss on all 8 days after it.

**Measured again every day, it stays out.** Each day the rates are counted again on the day before, and the best policy is computed again. After 23 October it finds that the rebate no longer pays for the moves, and hardly trades.

| Policy | October, ticks per hour | November, ticks per hour | Days with a profit |
| --- | --- | --- | --- |
| Best, measured every day | +4.1 | -1.9 | 22 of 60 |
| Best, measured once | -9.7 | -63.3 | 16 of 60 |
| Formula | -136.0 | -483.4 | 6 of 60 |
| Always both orders | -216.2 | -668.0 | 5 of 60 |

From 2 October to 30 November 2023. The order waits behind the quantity that was really in the queue, real trades use up what is in front of it, and decisions take effect 10 milliseconds later. "Measured once" uses 9 to 18 October. Measuring every day was decided after seeing October, so November is its test: those days were downloaded and played once, after everything was fixed. There it avoids the losses and earns nothing.

## The first model promised a profit that was not there

A first model promised a profit of +179 ticks per hour. On the ten days it was measured on, its best policy made -25. The model was the usual one, where the rates of a queue depend on the two queues (Huang, Lehalle and Rosenbaum, 2015). The recorded days showed what was missing:

- **After a large trade the price often moves.** After a trade of three lots or more, the next move is against the order just filled 86 percent of the time. The queues alone said about 60.
- **A new queue is short only for a moment.** After a move it starts at one or two lots and has about ten within a tenth of a second.

The model here has both. An order filled just before a move is most of what a market maker loses, and the first model left it out.

## The exchange is checked with Z3

[exchange.py](src/atlas_mm/exchange.py) is a small exchange: orders with and without a price, cancellations, the best price first and then the oldest order. Z3 is a solver that can prove a statement for every input. [proof.py](src/atlas_mm/proof.py) runs the code of the exchange itself, with unknown prices and quantities in place of numbers, and follows every path the code can take. On each path it compares the trades and the waiting orders with a plain statement of the rules.

It holds for all 4,544 sequences of 5 messages, for every price and quantity, along 93,396 paths. It says nothing about longer sequences. The tests put five faults in the exchange, one at a time, and the check finds each of them.

## Try it

It needs Python 3.11 or later and no GPU. The measured market is in the repository, so only the replay needs the recorded days.

```bash
git clone https://github.com/alepot55/atlas-mm
cd atlas-mm
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q
python -m atlas_mm.study prove
```

Score a policy of your own. A policy is an array with a choice for each state:

```python
from atlas_mm.market import rules
from atlas_mm.market.exact import Model
from atlas_mm.market.kernel import Kernel
from atlas_mm.study import BASE

model = Model(Kernel.load(), BASE)
policy = rules.inventory(model, limit=1)
print(model.evaluate(policy, tol=1e-6).score * 3600, "ticks per hour")
# -51.4 ticks per hour
```

`atlas_mm.market.env.MarketMakingEnv` is the same market for Gymnasium.

## Limits

- **One coin and one month.** Nothing here says that the numbers hold for another market or another year. The public archive of best prices stops in March 2024.
- **The rebate is an assumption**, 0.3 ticks on every day and in both months.
- **The order is assumed too small to matter.** Nobody reacts to it.
- **The place in the queue is an estimate.** The recorded data gives the total quantity at the best price, not the single orders, so cancellations are taken in proportion from the front and from the back.
- **Only the best prices are used.** The market maker never waits further away, and it holds at most 3 units.
- **After a move it stays out for a tenth of a second**, in the model and in the replay.

## Reference

<details>
<summary>Commands and files</summary>
<br>

Each command writes a file in `results/`, and the tests stop if a table of this page is not what the files say.

| `python -m atlas_mm.study ...` | What it does |
| --- | --- |
| `calibrate` | Measures the market on ten recorded days |
| `rules` | Scores the simple policies |
| `fees`, `latency` | The best policy for each rebate and each delay |
| `learn` | Trains PPO five times and scores it |
| `copy` | Teaches the same network the best policy and scores it |
| `days` | Plays the policies on recorded days |
| `daily` | Measures the market again every day and plays the next one |
| `plain` | The same with the model without the two additions |
| `prove` | Checks the exchange with Z3. `--messages` sets the length of the sequences |
| `speed` | Orders and events per second on your machine |

`calibrate`, `days`, `daily` and `plain` download the recorded days, about 2 GB, from the [public archive of Binance](https://data.binance.vision) and need `pip install -e ".[data]"`. `learn` needs `pip install -e ".[learn]"`.

| In `src/atlas_mm` | What is there |
| --- | --- |
| `exchange.py`, `proof.py` | the exchange and its check |
| `market/kernel.py` | the rates of the market, counted from the recorded days |
| `market/exact.py` | the best policy and the score of any policy |
| `market/env.py`, `market/ppo.py` | the market one event at a time, and PPO |
| `market/replay.py` | a policy on a recorded day |

On a shared server with 4 cores the exchange takes about 1.5 million messages per second, in plain Python, and the market of `env.py` plays about 21 million events per second.

</details>

<details>
<summary>The earlier version of this repository</summary>
<br>

Until December 2026 the market was invented: a random walk with the orders of simulated traders. On it the formula ended a run at -1.51 and PPO at -37.67, where one unit cost about 100. Those numbers cannot be compared with the ones above: the market, the units and the policies are different. In that simulation the orders of the other traders were never cancelled, and the one trader who should have followed the price never traded. The code is at commit [`3962223`](https://github.com/alepot55/atlas-mm/tree/3962223).

</details>

<details>
<summary>References and citation</summary>
<br>

- M. Avellaneda and S. Stoikov (2008). High-frequency trading in a limit order book. Quantitative Finance, 8(3), 217-224.
- W. Huang, C.-A. Lehalle and M. Rosenbaum (2015). Simulating and analyzing order book data: the queue-reactive model. Journal of the American Statistical Association, 110(509), 107-122.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov (2017). Proximal policy optimization algorithms. arXiv:1707.06347.

For other tools: [hftbacktest](https://github.com/nkaz001/hftbacktest) replays full order books with queue position and delay, and JaxMARL-HFT ([arXiv:2511.02136](https://arxiv.org/abs/2511.02136)) trains many agents on a GPU.

```bibtex
@software{potenza2026atlasmm,
  author = {Potenza, Alessandro},
  title = {atlas-mm: the best a market maker can do in a measured market},
  year = {2026},
  url = {https://github.com/alepot55/atlas-mm}
}
```

</details>

[MIT licence](LICENSE). Written by [Alessandro Potenza](https://alepot55.github.io/alepot55/projects/atlas-mm/).
