# negmas-elicit

[![PyPI version](https://badge.fury.io/py/negmas-elicit.svg)](https://badge.fury.io/py/negmas-elicit)
[![Tests](https://github.com/autoneg/negmas-elicit/actions/workflows/test.yml/badge.svg)](https://github.com/autoneg/negmas-elicit/actions/workflows/test.yml)
[![Documentation](https://github.com/autoneg/negmas-elicit/actions/workflows/docs.yml/badge.svg)](https://autoneg.github.io/negmas-elicit/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)

A library for preference elicitation during automated negotiations. This module was extracted from the [negmas](https://github.com/yasserfarouk/negmas) library to provide a focused, standalone package for elicitation capabilities.

## Features

- **Multiple Elicitation Strategies**: Pandora-based elicitors, Value of Information (VOI) elicitors, and baseline implementations
- **Query System**: Flexible query types including range, rank, comparison, and marginal neutrality constraints
- **User Modeling**: Simulate users with different response behaviors and costs
- **Expector Functions**: Various strategies for handling uncertainty (mean, max, min, balanced, aspiring)
- **Mechanism Integration**: `SAOElicitingMechanism` for running negotiations with preference elicitation

## Installation

### From PyPI

```bash
pip install negmas-elicit
```

### From Source

```bash
git clone https://github.com/autoneg/negmas-elicit.git
cd negmas-elicit
pip install -e .
```

## Quick Start

```python
from negmas_elicit import SAOElicitingMechanism

# Generate a random-but-controlled negotiation scenario, then plug in an elicitor.
config = SAOElicitingMechanism.generate_config(
    cost=0.02,  # what the user charges per query
    n_outcomes=10,
    n_steps=100,
    conflict=1.0,
    own_utility_uncertainty=0.2,  # how uncertain the elicitor's prior ufun is
    own_reserved_value=0.1,
    opponent_type="limited_outcomes",
)
mech = SAOElicitingMechanism(
    **config, elicitor_type="voi", elicitation_strategy="bisection"
)
mech.run()

s = mech.elicitation_state
print("agreement:", s["agreement"])
print("elicitor utility:", round(s["elicitor_utility"], 3))
print("elicitation cost:", round(s["elicitation_cost"], 3))
print("queries asked:", s["n_queries"])
```

See the [documentation](https://autoneg.github.io/negmas-elicit/) for a
guided tour, a manual `User` + `EStrategy` + elicitor example, and the full API.

## Command-line evaluations

Installing the package provides a `negmas-elicit` command for reproducing the
paper-style experiments (sweeping elicitors and reporting utility, elicitation
cost, number of queries and Pareto distance):

```bash
negmas-elicit list                                   # available elicitors & strategies
negmas-elicit run --elicitor voi --n-outcomes 10     # a single session
negmas-elicit evaluate --repetitions 20 --out out.csv  # compare all elicitors
```

## Sample results

The table below is the output of a full tournament sweeping every elicitor
over 20 repetitions (420 sessions, 21 elicitor types, no failures). It was produced with:

```bash
negmas-elicit evaluate --repetitions 20 --n-outcomes 10 --n-steps 100 \
    --cost 0.02 --uncertainty 0.2 --conflict 1.0 --opponent limited_outcomes \
    --out out.csv --raw out_raw.csv
```

i.e. 10 outcomes, a per-query cost of 0.02, prior utility uncertainty of 0.2,
full conflict (`conflict=1.0`), and a `limited_outcomes` opponent. `method` is
the elicitor's family: **Pandora's-box** (Baarslag & Gerding 2015, the deep
"open-the-box" `pandora` original), **Pandora's-box benchmark** (the comparison
strategies from Sec. 5.2 of that paper), **Practical Pandora's-box** (Mohammad &
Nakadai 2018, the shallow elicitation-strategy variants), **VOI** (Value of
Information), **VOI benchmark** (the comparison strategies from Sec. 4.2 of
Baarslag & Kaisers 2017, plus the random-question baseline of Mohammad &
Nakadai 2019), and **Baseline** (the no-elicitation oracle and other
non-paper references). The `class` column gives the implementing class in
`negmas_elicit`.

| method                  | variant                 | class                         | utility (mean±std) | welfare | elic. cost | n_queries | pareto dist | steps | time (s) |
| ----------------------- | :---------------------: | ----------------------------- | :----------------: | :-----: | :--------: | :-------: | :---------: | :---: | :------: |
| Baseline                |    **full_knowledge**   | FullKnowledgeElicitor         | **0.790 ± 0.158**  |  1.399  |   0.000    |    0.0    |    0.178    |  2.85 |  0.0002  |
| VOI benchmark           |      perfect_model      | PerfectModelElicitor          |   0.790 ± 0.158    |  1.399  |   0.000    |    0.0    |    0.178    |  2.85 |  0.0002  |
| VOI                     |     voi_approximate     | ApproximateVOIElicitor        |   0.776 ± 0.186    |  1.422  |   0.000    |    0.0    |    0.136    |  2.85 |  0.0003  |
| VOI                     |       voi_optimal       | OptimalVOIElicitor            |   0.776 ± 0.186    |  1.422  |   0.000    |    0.0    |    0.136    |  2.85 |  0.0003  |
| VOI                     |         voi_fast        | FastVOIElicitor               |   0.776 ± 0.186    |  1.422  |   0.000    |    0.0    |    0.136    |  2.85 |  0.0004  |
| VOI benchmark           |       no_questions      | NoQuestionsElicitor           |   0.776 ± 0.186    |  1.422  |   0.000    |    0.0    |    0.136    |  2.85 |  0.0003  |
| VOI                     |        voi (OQA)        | OptimalQueryElicitor          |   0.776 ± 0.186    |  1.422  |   0.000    |    0.0    |    0.136    |  2.85 |  0.0006  |
| Pandora's-box benchmark |      expected_value     | ExpectedValueElicitor         |   0.725 ± 0.191    |  1.368  |   0.056    |    2.8    |    0.206    |  2.95 |  0.0005  |
| Practical Pandora's-box |       pessimistic       | PessimisticElicitor           |   0.711 ± 0.166    |  1.258  |   0.046    |    2.3    |    0.262    |  2.85 |  0.0006  |
| Pandora's-box benchmark | expected_value_incoming | ExpectedValueIncomingElicitor |   0.704 ± 0.207    |  1.328  |   0.061    |    3.0    |    0.182    |  2.80 |  0.0005  |
| VOI benchmark           |       random_query      | RandomQueryElicitor           |   0.685 ± 0.227    |  1.312  |   0.021    |    1.1    |    0.207    |  3.05 |  0.0016  |
| Pandora's-box benchmark |          random         | RandomElicitor                |   0.684 ± 0.201    |  1.280  |   0.060    |    3.0    |    0.230    |  2.70 |  0.0004  |
| Practical Pandora's-box |           mean          | MeanElicitor                  |   0.684 ± 0.162    |  1.237  |   0.045    |    2.2    |    0.345    |  2.80 |  0.0010  |
| Practical Pandora's-box |           fast          | FastElicitor                  |   0.684 ± 0.162    |  1.237  |   0.045    |    2.2    |    0.345    |  2.80 |  0.0009  |
| Pandora's-box           |         original        | PandoraElicitor               |   0.676 ± 0.161    |  1.215  |   0.053    |    2.6    |    0.361    |  2.80 |  0.0005  |
| Pandora's-box benchmark |    perfect_foresight    | PerfectForesightElicitor      |   0.675 ± 0.164    |  1.214  |   0.054    |    2.7    |    0.360    |  2.80 |  0.0007  |
| Practical Pandora's-box |         balanced        | BalancedElicitor              |   0.675 ± 0.165    |  1.239  |   0.044    |    2.2    |    0.331    |  2.80 |  0.0005  |
| Practical Pandora's-box |        optimistic       | OptimisticElicitor            |   0.675 ± 0.165    |  1.239  |   0.044    |    2.2    |    0.331    |  2.80 |  0.0006  |
| VOI benchmark           |      entropy (k=10)     | EntropyQueryElicitor          |   0.650 ± 0.256    |  1.297  |   0.110    |    5.5    |    0.177    |  2.65 |  0.0060  |
| Baseline                |       random_index      | RandomIndexElicitor           |   0.628 ± 0.181    |  1.174  |   0.086    |    4.3    |    0.281    |  3.05 |  0.0010  |
| Pandora's-box benchmark |           full          | FullElicitor                  |   0.463 ± 0.186    |  1.109  |   0.313    |    15.7   |    0.232    |  2.85 |  0.0028  |

A few things to note:

- **`full_knowledge`** is the top performer — as the no-query oracle it should
  be: it knows the true utility and pays no elicitation cost, so it bounds
  everyone from above. (It underperforming elicitors would indicate a
  configuration bug; here it correctly leads.)
- All **VOI** variants (`voi`, `voi_fast`, `voi_optimal`, `voi_approximate`)
  decline to elicit at `cost=0.02`. The expected value of information never
  clears the cost, so they ask zero queries and tie with their own no-query
  benchmark `no_questions` (0.776). Likewise, `perfect_model` (OQA that
  uses the true utilities) ties with `full_knowledge`.
- The **Entropy Query Agent** (`entropy`, k=10) spends its queries on making
  the user model more accurate rather than on improving the outcome, and ends
  below `no_questions` (0.650 vs 0.776). Its query count is all-or-nothing:
  9 of 20 sessions ended after 2 steps with no query asked, and the other 11
  asked exactly 10.
- `random_query` (the AAMAS 2019 random-question baseline) asks about one
  question per session. Most sessions end before it has asked much, so it
  stays near `no_questions` (0.685 here; 0.668 at 100 outcomes, below
  `no_questions`' 0.675).
- Among the **Pandora's-box benchmarks**, the greedy `expected_value` (0.725)
  edges out the original `pandora` (0.676) in this short-negotiation setting,
  and `expected_value_incoming` (0.704) pays a little more to verify incoming
  offers. `random` (the paper's one-outcome-per-round baseline, 0.684) beats
  the old random-index loop (`random_index`, 0.628). `full` is crushed by its
  15.7 queries. `perfect_foresight` is not an upper bound here (0.675, the
  same as `pandora`): the `limited_outcomes` opponent accepts stochastically,
  so even a perfect model only knows acceptance *probabilities*, and bids come
  from the base negotiator rather than the paper's Algorithm 1.
- Only `pandora` (and its benchmarks) are from Baarslag & Gerding (IJCAI 2015);
  `fast`, `mean`, `balanced`, `optimistic`, `pessimistic` are Mohammad &
  Nakadai's practical elicitation strategies (IEEE SMC 2018). `pessimistic`
  leads the eliciting practical variants here (0.711). They elicit ~2–3
  queries but land near or below the no-query baselines because, with the
  default `toughness`, the base negotiator concedes quickly to early (often
  dominated) agreements, so elicitation mostly adds cost. Raising `toughness`
  (a slower-conceding base negotiator) lets elicitation pay off.
- **`full`** elicits every outcome (15.7 queries, highest cost 0.313), so the
  cost dominates. It ends with the lowest utility (0.463).

### 100-outcome tournament

At 100 outcomes the readily-accepting `limited_outcomes` opponent used above
ends negotiations in 2–3 rounds, so lazy elicitors barely elicit and every
method ties. To make elicitation *matter* at scale we use a slower-conceding
(boulware `aspiration`) opponent, higher prior uncertainty (0.6), and a lower
per-query cost (0.01); `voi` is omitted because its dynamic-query construction
is O(D⁴) and impractically slow at this scale. Produced with:

```bash
negmas-elicit evaluate --repetitions 20 --n-outcomes 100 \
    --opponent aspiration --uncertainty 0.6 --cost 0.01 \
    --elicitors full_knowledge pandora random full expected_value \
                expected_value_incoming perfect_foresight fast mean balanced \
                optimistic pessimistic random_index entropy no_questions \
                perfect_model voi_fast voi_optimal voi_approximate random_query \
    --out out.csv --raw out_raw.csv
```

400 sessions:

| method                  | variant                 | class                         | utility (mean±std) | welfare | elic. cost | n_queries | pareto dist | steps | time (s) |
| ----------------------- | :---------------------: | ----------------------------- | :----------------: | :-----: | :--------: | :-------: | :---------: | :---: | :------: |
| Practical Pandora's-box |     **pessimistic**     | PessimisticElicitor           | **0.855 ± 0.090**  |  1.815  |   0.023    |    2.3    |    0.000    |  3.00 |  0.0014  |
| Baseline                |      full_knowledge     | FullKnowledgeElicitor         |   0.738 ± 0.142    |  1.484  |   0.000    |    0.0    |    0.220    |  2.75 |  0.0007  |
| VOI benchmark           |      perfect_model      | PerfectModelElicitor          |   0.738 ± 0.142    |  1.484  |   0.000    |    0.0    |    0.220    |  2.75 |  0.0004  |
| Pandora's-box benchmark |      expected_value     | ExpectedValueElicitor         |   0.696 ± 0.180    |  1.449  |   0.047    |    4.7    |    0.255    |  3.05 |  0.0020  |
| Pandora's-box           |         original        | PandoraElicitor               |   0.691 ± 0.177    |  1.445  |   0.051    |    5.2    |    0.264    |  3.05 |  0.0024  |
| Practical Pandora's-box |           mean          | MeanElicitor                  |   0.681 ± 0.181    |  1.407  |   0.029    |    2.9    |    0.277    |  3.00 |  0.0022  |
| Practical Pandora's-box |           fast          | FastElicitor                  |   0.681 ± 0.181    |  1.407  |   0.029    |    2.9    |    0.277    |  3.00 |  0.0020  |
| VOI benchmark           |       no_questions      | NoQuestionsElicitor           |   0.675 ± 0.211    |  1.426  |   0.000    |    0.0    |    0.232    |  2.65 |  0.0015  |
| VOI benchmark           |       random_query      | RandomQueryElicitor           |   0.668 ± 0.215    |  1.420  |   0.006    |    0.7    |    0.223    |  2.65 |  0.3033  |
| VOI                     |         voi_fast        | FastVOIElicitor               |   0.652 ± 0.214    |  1.416  |   0.015    |    1.5    |    0.219    |  2.65 |  0.0786  |
| Practical Pandora's-box |         balanced        | BalancedElicitor              |   0.649 ± 0.211    |  1.401  |   0.025    |    2.5    |    0.290    |  2.65 |  0.0006  |
| Practical Pandora's-box |        optimistic       | OptimisticElicitor            |   0.649 ± 0.211    |  1.401  |   0.025    |    2.5    |    0.291    |  2.65 |  0.0006  |
| VOI benchmark           |      entropy (k=10)     | EntropyQueryElicitor          |   0.630 ± 0.224    |  1.381  |   0.045    |    4.5    |    0.234    |  2.65 |  2.1237  |
| Pandora's-box benchmark |          random         | RandomElicitor                |   0.617 ± 0.226    |  1.355  |   0.046    |    4.6    |    0.225    |  2.50 |  0.0016  |
| Pandora's-box benchmark | expected_value_incoming | ExpectedValueIncomingElicitor |   0.582 ± 0.232    |  1.346  |   0.065    |    6.5    |    0.171    |  3.10 |  0.0021  |
| Pandora's-box benchmark |    perfect_foresight    | PerfectForesightElicitor      |   0.576 ± 0.172    |  1.321  |   0.177    |    17.8   |    0.253    |  3.00 |  0.0062  |
| VOI                     |     voi_approximate     | ApproximateVOIElicitor        |   0.552 ± 0.347    |  1.304  |   0.122    |    12.2   |    0.250    |  2.65 |  0.0088  |
| VOI                     |       voi_optimal       | OptimalVOIElicitor            |   0.516 ± 0.352    |  1.268  |   0.159    |    15.8   |    0.272    |  2.65 |  0.0131  |
| Baseline                |       random_index      | RandomIndexElicitor           |   0.510 ± 0.145    |  1.243  |   0.236    |    23.6   |    0.256    |  2.75 |  0.0069  |
| Pandora's-box benchmark |           full          | FullElicitor                  |   0.100 ± 0.000    |    —    |   3.000    |   300.0   |      —      |  2.00 |  0.0000  |

Now elicitation clearly separates the methods (spread ≈ 0.75 including `full`).
`pessimistic` leads (0.855, reaching the Pareto frontier because its
conservative offers suit the conceding opponent), ahead of the no-query oracles
`full_knowledge`/`perfect_model` (0.738). `expected_value` (0.696) and
`pandora` (0.691, the deep Pandora's-box original) are next, followed by the
shallow practical variants (~0.65–0.68). Among the VOI family, `no_questions`
(0.675) beats every eliciting VOI method here: `voi_fast` asks ~1.5 queries
(0.652), while `voi_optimal`/`voi_approximate` over-elicit at this
cost/uncertainty (~12–16 queries, high variance). The `entropy` agent (0.630)
is again below `no_questions`; it is also the slowest method (~2 s/session),
because every query re-runs OQA's O(D³) policy update. `random`,
`expected_value_incoming`, `random_index` and `full` are punished for spraying
queries. `perfect_foresight` (0.576, ~18 queries) does worse than `pandora`
here. Its oracle reports which offers the conceding `aspiration` opponent
would accept *now*, and each time that set grows (by dozens of outcomes in a
single round), Pandora's rule eagerly elicits the newly "certain" offers. An
accept-now oracle is not the paper's fixed acceptance set, so this is not an
upper bound. `voi` is omitted, as above.

## Available Elicitors

Each elicitor is tagged with its method family and the paper that introduced it.
Class names follow the method names used in those papers.

- **Pandora's-box**: Baarslag & Gerding, [IJCAI 2015](https://www.ijcai.org/Proceedings/15/Papers/008.pdf). The original optimal incremental (Pandora's-rule) elicitor, plus the benchmarks from Sec. 5.2 of that paper.
- **Practical Pandora's-box**: Mohammad & Nakadai, [IEEE SMC 2018](https://doi.org/10.1109/SMC.2018.00525). Extends the optimal elicitation algorithm to the practical case, where queries reduce (rather than remove) uncertainty, using different expectation strategies.
- **VOI** (Value of Information): Baarslag & Kaisers, [AAMAS 2017](https://ifaamas.org/Proceedings/aamas2017/pdfs/p391.pdf) (OQA, plus that paper's benchmarks); Mohammad & Nakadai, [PRIMA 2018](https://link.springer.com/chapter/10.1007/978-3-030-03098-8_42) (FastVOI) and [AAMAS 2019](https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p242.pdf) (Optimal VOI).

### Baseline Elicitors

- `FullKnowledgeElicitor` (`full_knowledge`): knows the user's true utilities, so it asks nothing and pays nothing. It is the no-query upper bound used in the tournaments: "full knowledge" in SMC 2018, and "ideal" in AAMAS 2019 (alias `IdealElicitor`).
- `DummyElicitor` (`dummy`): never elicits and negotiates on the prior.
- `RandomIndexElicitor` (`random_index`): the Pandora loop with a random index instead of the z-index. It keeps eliciting while the random index beats the cutoff. This class was called `RandomElicitor` before; that name now belongs to the paper's random baseline below.

### Pandora's-box elicitors: Baarslag & Gerding (IJCAI 2015)

- `PandoraElicitor` (`pandora`): Pandora's rule with deep elicitation. SMC 2018 calls it "optimal" (alias `OptimalElicitor`).
- Benchmarks from Sec. 5.2 of the paper:
  - `RandomElicitor` (`random`): elicits one randomly chosen outcome per round. This is also the "random elicitation" baseline of SMC 2018.
  - `FullElicitor` (`full`): elicits every outcome up front. This is also the "full elicitation" baseline of SMC 2018.
  - `ExpectedValueElicitor` (`expected_value`): elicits the outcome that maximizes E(x^v) − c, a first-order approximation of Pandora's rule.
  - `ExpectedValueIncomingElicitor` (`expected_value_incoming`): the same, but it also elicits every offer it receives.
  - `PerfectForesightElicitor` (`perfect_foresight`): the paper's upper bound. It is Pandora's rule with a perfect opponent model (`OracleAcceptanceModel`) and it still pays to elicit. It is a true upper bound only in the paper's setting, where the opponent has a fixed acceptable set and bids follow the paper's Algorithm 1. Here, a `limited_outcomes` opponent accepts stochastically, so the oracle can only know the true acceptance *probabilities*, and bids come from the base negotiator. Against a deterministic opponent such as `aspiration`, the oracle answers whether an offer would be accepted *now*, not whether it will be accepted later. The index is rebuilt each round. In the result tables above it does not beat `pandora`: it ties at 10 outcomes and over-elicits at 100.

### Practical Pandora's-box elicitors: Mohammad & Nakadai (IEEE SMC 2018)

- `MeanElicitor` (`mean`): the paper's "mean" extension of the optimal algorithm.
- `BalancedElicitor` (`balanced`): the paper's proposed "balanced" algorithm.
- Further expectation variants that the paper does not name: `FastElicitor` (`fast`; no deep elicitation), `OptimisticElicitor` (`optimistic`), `PessimisticElicitor` (`pessimistic`), `AspiringElicitor`, and `OptimalIncrementalElicitor` (their common shallow base class).

### VOI Elicitors: Value-of-Information methods

- `OptimalQueryElicitor` (`voi`; alias `OQA`): the Optimal Query Agent (Baarslag & Kaisers, AAMAS 2017).
- Benchmarks from Sec. 4.2 of that paper. They are `OptimalQueryElicitor`s that differ only in how they query. (In this package offers always come from the base negotiator, so `no_questions` and `perfect_model` behave like `dummy` and `full_knowledge`.)
  - `EntropyQueryElicitor` (`entropy`, or `entropy<k>` such as `entropy5`): the Entropy Query Agent. It asks k queries (default 10), each time choosing from Q = {"is u(ω) > c?" : c ∈ {0.1, …, 0.9}} the query whose P(yes) is closest to ½.
  - `NoQuestionsElicitor` (`no_questions`): never queries, so it relies on the prior only.
  - `PerfectModelElicitor` (`perfect_model`): uses the user's true utilities, so it never queries.
- `FastVOIElicitor` (`voi_fast`): FastVOI (Mohammad & Nakadai, PRIMA 2018).
- `OptimalVOIElicitor` (`voi_optimal`): the paper's "Optimal" variant (Mohammad & Nakadai, AAMAS 2019). It searches every query threshold (`prune=False`).
- `ApproximateVOIElicitor` (`voi_approximate`): the paper's "Approximate" variant (`prune=True`).
- `RandomQueryElicitor` (`random_query`): the random elicitation baseline of AAMAS 2019. Each round it asks one question, "is u(ω) > x?", with ω drawn at random from the outcomes that are still uncertain and x drawn uniformly from ω's current belief. The paper does not fix how often it asks; one question per round matches the other random baselines.
- `VOINoUncertaintyElicitor`: VOI without uncertainty modeling.

> **Renamed in this version (old names removed):** `VOIElicitor` → `OptimalQueryElicitor`,
> `VOIFastElicitor` → `FastVOIElicitor`, `VOIOptimalElicitor` → `OptimalVOIElicitor`
> (now `prune=False` by default; the old `prune=True` default is
> `ApproximateVOIElicitor`), and the old `RandomElicitor` → `RandomIndexElicitor`. The CLI type
> `random` now runs the paper's random baseline; the old behaviour is `random_index`.

## References

The elicitation algorithms implemented in this library are based on the following papers:

| Algorithm                        | Paper                                                                                                                                                                           |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pandora's Box                    | Baarslag, T., & Gerding, E. H. (2015). [Optimal incremental preference elicitation during negotiation](https://www.ijcai.org/Proceedings/15/Papers/008.pdf). IJCAI'15.          |
| Practical elicitation strategies | Mohammad, Y., & Nakadai, S. (2018). [Utility elicitation during negotiation with practical elicitation strategies](https://doi.org/10.1109/SMC.2018.00525). IEEE SMC'18.        |
| VOI / OQA                        | Baarslag, T., & Kaisers, M. (2017). [The Value of Information in Automated Negotiation](https://ifaamas.org/Proceedings/aamas2017/pdfs/p391.pdf). AAMAS'17.                     |
| FastVOI                          | Mohammad, Y., & Nakadai, S. (2018). [FastVOI: Efficient utility elicitation during negotiations](https://link.springer.com/chapter/10.1007/978-3-030-03098-8_42). PRIMA'18.     |
| Optimal VOI                      | Mohammad, Y., & Nakadai, S. (2019). [Optimal Value of Information Based Elicitation During Negotiation](https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p242.pdf). AAMAS'19. |

### BibTeX

```bibtex
@inproceedings{baarslag2015optimal,
    title={Optimal incremental preference elicitation during negotiation},
    author={Baarslag, Tim and Gerding, Enrico H},
    booktitle={Proceedings of the 24th International Conference on Artificial Intelligence},
    pages={3--9},
    year={2015},
    organization={AAAI Press},
    url={https://www.ijcai.org/Proceedings/15/Papers/008.pdf}
}

@inproceedings{mohammad2018practical,
    title={Utility elicitation during negotiation with practical elicitation strategies},
    author={Mohammad, Yasser and Nakadai, Shinji},
    booktitle={2018 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
    pages={3100--3107},
    year={2018},
    organization={IEEE},
    doi={10.1109/SMC.2018.00525},
    url={https://doi.org/10.1109/SMC.2018.00525}
}

@inproceedings{baarslag2017value,
    title={The value of information in automated negotiation: A decision model for eliciting user preferences},
    author={Baarslag, Tim and Kaisers, Michael},
    booktitle={Proceedings of the 16th Conference on Autonomous Agents and MultiAgent Systems},
    pages={391--400},
    year={2017},
    organization={IFAAMAS},
    url={https://ifaamas.org/Proceedings/aamas2017/pdfs/p391.pdf}
}

@inproceedings{mohammad2018fastvoi,
    title={FastVOI: Efficient utility elicitation during negotiations},
    author={Mohammad, Yasser and Nakadai, Shinji},
    booktitle={International Conference on Principles and Practice of Multi-Agent Systems},
    pages={560--567},
    year={2018},
    organization={Springer},
    doi={10.1007/978-3-030-03098-8_42},
    url={https://link.springer.com/chapter/10.1007/978-3-030-03098-8_42}
}

@inproceedings{mohammad2019optimal,
    title={Optimal value of information based elicitation during negotiation},
    author={Mohammad, Yasser and Nakadai, Shinji},
    booktitle={Proceedings of the 18th International Conference on Autonomous Agents and MultiAgent Systems},
    pages={242--250},
    year={2019},
    organization={IFAAMAS},
    url={https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p242.pdf}
}
```

## Documentation

Full documentation is available at [https://autoneg.github.io/negmas-elicit/](https://autoneg.github.io/negmas-elicit/)

## Requirements

- Python 3.12+
- negmas >= 0.15.2

## License

This project is licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See the [LICENSE](LICENSE) file for details.

## Citation

If you use this library in your research, please cite the negmas library:

```bibtex
@inproceedings{negmas2019,
  title={NegMAS: A Platform for Automated Negotiation},
  author={Mohammad, Yasser and Greenwald, Amy and Nakadai, Shinji},
  booktitle={International Conference on Principles and Practice of Multi-Agent Systems},
  pages={343--351},
  year={2019},
  organization={Springer},
  doi={10.1007/978-3-030-69322-0_23},
  url={https://link.springer.com/chapter/10.1007/978-3-030-69322-0_23}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
