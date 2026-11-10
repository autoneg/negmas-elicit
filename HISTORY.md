# History

## Unreleased

**Bug Fixes:**

- [pandora] `BasePandoraElicitor.z_index` returned `None` for an empty unknown
  list. After an opponent-model update, the next `can_elicit()` then rebuilt
  the list with every outcome, so outcomes that were already known could be
  elicited again. It now returns the empty list.
- [pandora] `RandomIndexElicitor` (formerly `RandomElicitor`) lost its random
  order: opponent-model updates replaced the random indices of the updated
  outcomes with Weitzman indices and dropped the break-off entry. It now
  ignores opponent-model updates, since its index does not depend on them.
- [benchmarks] `PerfectForesightElicitor` rebuilds its index from the
  oracle every round. Before, against an opponent whose acceptance changes
  over time, outcomes not reported by the opponent-model callbacks kept their
  indices from the start of the negotiation.
- [deps] The lock now pins negmas GitHub `main` at 453732f, which fixes
  `PeekingDiscreteAcceptanceModel` (it raised `TypeError` on negmas 0.17.0
  because it passed a removed `offer` argument to `respond_`).
  `OracleAcceptanceModel` uses that model to probe deterministic opponents.

**New Features:**

- Benchmarks from Baarslag & Gerding (IJCAI 2015), in the new `benchmarks`
  module: `RandomElicitor` (one random outcome elicited per round),
  `ExpectedValueElicitor`, `ExpectedValueIncomingElicitor`, and
  `PerfectForesightElicitor` (Pandora's rule with the new
  `OracleAcceptanceModel`). The CLI types are `random`, `expected_value`,
  `expected_value_incoming` and `perfect_foresight`.
- Benchmarks from Baarslag & Kaisers (AAMAS 2017): `EntropyQueryElicitor`
  (`entropy` / `entropy<k>`), `NoQuestionsElicitor` (`no_questions`) and
  `PerfectModelElicitor` (`perfect_model`).
- The random-question baseline of Mohammad & Nakadai (AAMAS 2019):
  `RandomQueryElicitor` (`random_query`).
- `ApproximateVOIElicitor` (`voi_approximate`), the pruned "Approximate"
  variant of Optimal VOI.
- Aliases under other paper names: `OptimalElicitor` (`PandoraElicitor`) and
  `IdealElicitor` (`FullKnowledgeElicitor`).

**Breaking Changes:**

- Classes renamed to the method names in their papers; the old names are
  removed:
  - `VOIElicitor` → `OptimalQueryElicitor` (the `OQA` alias is kept)
  - `VOIFastElicitor` → `FastVOIElicitor`
  - `VOIOptimalElicitor` → `OptimalVOIElicitor`, which now defaults to
    `prune=False` (the old `prune=True` default is `ApproximateVOIElicitor`)
  - `RandomElicitor` → `RandomIndexElicitor` (the name `RandomElicitor` now
    belongs to the IJCAI 2015 random baseline)
- The CLI and mechanism type `random` now runs the IJCAI 2015 random baseline.
  The old behaviour is `random_index`.
