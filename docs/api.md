# API Reference

Everything documented here is importable directly from `negmas_elicit`
(e.g. `from negmas_elicit import OptimalQueryElicitor`).

## Mechanism

::: negmas_elicit.SAOElicitingMechanism
    options:
      show_root_heading: true
      heading_level: 3

## User model

::: negmas_elicit.User
    options:
      show_root_heading: true
      heading_level: 3

::: negmas_elicit.ElicitationRecord
    options:
      show_root_heading: true
      heading_level: 3

## Elicitation strategy

::: negmas_elicit.EStrategy
    options:
      show_root_heading: true
      heading_level: 3

## Queries and constraints

::: negmas_elicit.Query
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.Answer
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.QResponse
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.Constraint
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.RangeConstraint
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.ComparisonConstraint
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.RankConstraint
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.MarginalNeutralConstraint
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.CostEvaluator
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.next_query
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.possible_queries
    options: { show_root_heading: true, heading_level: 3 }

## Elicitors

### Base class

::: negmas_elicit.BaseElicitor
    options: { show_root_heading: true, heading_level: 3 }

### Baseline elicitors

::: negmas_elicit.DummyElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.FullKnowledgeElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.IdealElicitor
    options: { show_root_heading: true, heading_level: 3 }

### Pandora's-box elicitors (Baarslag & Gerding, IJCAI 2015)

::: negmas_elicit.BasePandoraElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.PandoraElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OptimalElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.weitzman_index_uniform
    options: { show_root_heading: true, heading_level: 3 }

### Pandora's-box benchmarks (Baarslag & Gerding, IJCAI 2015)

::: negmas_elicit.RandomElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.FullElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.ExpectedValueElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.ExpectedValueIncomingElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.PerfectForesightElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OracleAcceptanceModel
    options: { show_root_heading: true, heading_level: 3 }

### Practical Pandora's-box elicitors (Mohammad & Nakadai, IEEE SMC 2018)

::: negmas_elicit.OptimalIncrementalElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.MeanElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.BalancedElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.AspiringElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.PessimisticElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OptimisticElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.FastElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.RandomIndexElicitor
    options: { show_root_heading: true, heading_level: 3 }

### Value-of-information elicitors

::: negmas_elicit.BaseVOIElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OptimalQueryElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OQA
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.EntropyQueryElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.NoQuestionsElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.PerfectModelElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.FastVOIElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.OptimalVOIElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.ApproximateVOIElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.RandomQueryElicitor
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.VOINoUncertaintyElicitor
    options: { show_root_heading: true, heading_level: 3 }

## Expectors

::: negmas_elicit.Expector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.StaticExpector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.MeanExpector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.MaxExpector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.MinExpector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.BalancedExpector
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.AspiringExpector
    options: { show_root_heading: true, heading_level: 3 }

## Command-line interface

::: negmas_elicit.cli.run_session
    options: { show_root_heading: true, heading_level: 3 }

::: negmas_elicit.cli.main
    options: { show_root_heading: true, heading_level: 3 }
