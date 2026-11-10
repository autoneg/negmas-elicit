"""
Benchmark elicitors from Baarslag & Gerding (IJCAI 2015).

Section 5.2 of the paper compares the optimal Pandora's-rule elicitor
(`negmas_elicit.PandoraElicitor`) against these strategies:

- `RandomElicitor`: elicits one randomly chosen outcome at every negotiation
  round. This is a baseline, and it is also the "random elicitation" baseline
  of Mohammad & Nakadai (SMC 2018).
- `negmas_elicit.FullElicitor`: elicits every outcome. This is a baseline, and
  it is the "full elicitation" baseline of Mohammad & Nakadai (SMC 2018).
- `ExpectedValueElicitor`: elicits the unknown outcome with the highest
  expected negotiation value minus its cost,
  :math:`\\max_\\omega E(x^v_\\omega) - c(\\omega)`. This is a first-order
  approximation of Pandora's rule.
- `ExpectedValueIncomingElicitor`: the same, but it also elicits every offer
  it receives.
- `PerfectForesightElicitor`: the theoretical upper bound. It is Pandora's
  rule with a perfect opponent model, and it still pays the elicitation costs.

`OracleAcceptanceModel` is the perfect opponent model that
`PerfectForesightElicitor` uses.

References
----------
.. [BaarslagGerding2015] Baarslag, T., & Gerding, E. H. (2015).
   Optimal incremental preference elicitation during negotiation.
   In Proceedings of the 24th International Joint Conference on Artificial
   Intelligence (IJCAI'15), 3-9. AAAI Press.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from heapq import heapify
from typing import TYPE_CHECKING

from negmas.common import MechanismState, Value
from negmas.models.acceptance import (
    DiscreteAcceptanceModel,
    PeekingDiscreteAcceptanceModel,
)
from negmas.outcomes import Outcome

from negmas_elicit.common import _loc, _scale
from negmas_elicit.pandora import BasePandoraElicitor, PandoraElicitor

if TYPE_CHECKING:
    from negmas.helpers.prob import Distribution
    from negmas.preferences import IPUtilityFunction
    from negmas.sao import SAONegotiator

    from negmas_elicit.strategy import EStrategy
    from negmas_elicit.user import User

__all__ = [
    "RandomElicitor",
    "ExpectedValueElicitor",
    "ExpectedValueIncomingElicitor",
    "PerfectForesightElicitor",
    "OracleAcceptanceModel",
]


def _mean(u: Value) -> float:
    """The mean of a utility value (a float or a distribution)."""
    if isinstance(u, (int, float)):
        return float(u)
    try:
        return float(u.mean())
    except Exception:
        # uniform distributions: loc is the lower bound, scale the width
        return _loc(u) + 0.5 * _scale(u)


class RandomElicitor(BasePandoraElicitor):
    """
    Elicits one outcome, chosen uniformly at random from the outcomes that are
    still unknown, at every negotiation round.

    This is the first baseline in Baarslag & Gerding (IJCAI 2015, Sec. 5.2): "a
    policy in which the agent elicits an offer at random at every negotiation
    round". It is also the "random elicitation" baseline of Mohammad & Nakadai
    (SMC 2018), which "elicited one outcome (randomly selected) whenever it is
    asked to offer an outcome".

    Each elicitation is deep by default, so the outcome's utility becomes
    (approximately) known. Like every elicitor here, it stops eliciting once
    the best attainable utility minus the cost paid so far falls to the
    reserved value or below (see `BaseElicitor.elicit`).

    Args:
        strategy: The elicitation strategy used to query the user.
        user: The user to elicit.
        **kwargs: Passed to `BasePandoraElicitor`. `deep_elicitation` defaults
                  to `True`. `single_elicitation_per_round` is always `True`.
    """

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates a `RandomElicitor`. See the class docstring."""
        kwargs.setdefault("deep_elicitation", True)
        kwargs["single_elicitation_per_round"] = True
        super().__init__(strategy=strategy, user=user, **kwargs)
        self._last_elicitation_step: int | None = None

    def init_elicitation(
        self, preferences: IPUtilityFunction | Distribution | None, **kwargs
    ):
        """Initializes elicitation and resets the per-round guard."""
        super().init_elicitation(preferences=preferences, **kwargs)
        self._last_elicitation_step = None

    def init_unknowns(self) -> None:
        """Every outcome starts unknown. The order is irrelevant because the
        next outcome to elicit is picked at random."""
        self.unknown = [(0.0, i) for i in range(self._nmi.n_outcomes)]

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """Does nothing, since no index is kept."""

    def on_opponent_model_updated(
        self, outcomes: list[Outcome], old: list[float], new: list[float]
    ) -> None:
        """Does nothing. The random order does not depend on the opponent model."""

    def elicit_single(self, state: MechanismState):
        """Elicits one random unknown outcome, at most once per round.

        `propose` and `best_offer` can both call `elicit` in the same round,
        so a step guard makes sure that only one outcome is elicited per
        round.

        Returns:
            `True` if an outcome was elicited, and `False` otherwise.
        """
        if self.unknown is None:
            self.init_unknowns()
        if state is not None and state.step == self._last_elicitation_step:
            return False
        if not self.unknown:
            return False
        _, index = self.unknown.pop(random.randrange(len(self.unknown)))
        self._last_elicitation_step = state.step if state is not None else None
        outcome = self._nmi.outcomes[index]
        u = self.do_elicit(outcome, state)
        self.preferences.distributions[outcome] = u
        if outcome not in self.offerable_outcomes:
            self.offerable_outcomes.append(outcome)
        if not isinstance(u, float):
            # shallow elicitation: still uncertain, so keep it as a candidate
            self.unknown.append((0.0, index))
        self.elicitation_history.append(
            (outcome, u, state.step if state is not None else None)
        )
        return True


class ExpectedValueElicitor(BasePandoraElicitor):
    """
    Elicits the unknown outcome with the highest expected negotiation value
    minus the elicitation cost, :math:`\\max_\\omega E(x^v_\\omega) - c(\\omega)`.

    This is the "reasonable benchmark strategy" of Baarslag & Gerding
    (IJCAI 2015, Sec. 5.2). It is a first-order approximation of Pandora's
    rule, since the Weitzman index (Eq. 3) reduces to
    :math:`E(x^v_\\omega) - c(\\omega)` when the elicitation cost is high enough.

    It differs from `PandoraElicitor` only in the index. The negotiation value
    :math:`x^v_\\omega = p_\\omega x_\\omega + (1 - p_\\omega) r` is built the same
    way as in `BasePandoraElicitor.z_index`, and the stopping rule is the same:
    stop once the best index falls below the value of the best known offer.

    Args:
        strategy: The elicitation strategy used to query the user.
        user: The user to elicit.
        **kwargs: Passed to `BasePandoraElicitor`. The defaults are those of
                  `PandoraElicitor`: deep elicitation, mean expector, and the
                  user model used in the index.
    """

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates an `ExpectedValueElicitor`. See the class docstring."""
        for k, v in dict(
            deep_elicitation=True,
            single_elicitation_per_round=False,
            assume_uniform=True,
            user_model_in_index=True,
        ).items():
            kwargs.setdefault(k, v)
        super().__init__(strategy=strategy, user=user, **kwargs)

    def _ev_index(self, outcome_index: int, u: Value) -> float:
        """Returns E(x^v) - c for the outcome at `outcome_index`, given its
        current utility belief `u`."""
        m = _mean(u)
        if self.user_model_in_index and self.opponent_model is not None:
            p = self.opponent_model.probability_of_acceptance(
                self._nmi.outcomes[outcome_index]
            )
            m = p * m + (1 - p) * self.reserved_value
        return m - self.user.cost_of_asking()

    def z_index(self, updated_outcomes: list[Outcome] | None = None):
        """Builds or updates the heap of `(-index, outcome_index)` records,
        using E(x^v) - c as the index."""
        unknown = self.unknown
        if unknown is None:
            unknown = [(0.0, _) for _ in range(self._nmi.n_outcomes)]
            updated = None
        else:
            unknown = [_ for _ in unknown if _[1] is not None]
            updated = (
                None
                if updated_outcomes is None
                else {self.indices[_] for _ in updated_outcomes}
            )
        if len(unknown) == 0:
            return unknown
        dists = list(self.preferences.distributions.values())
        for j, (_, i) in enumerate(unknown):
            if updated is not None and i not in updated:
                continue
            unknown[j] = (-self._ev_index(i, dists[i]), i)
        heapify(unknown)
        return unknown

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """Re-indexes the top record after a shallow elicitation step."""
        if self.unknown is None:
            self.init_unknowns()
        i = self.unknown[0][1]
        self.unknown[0] = (-self._ev_index(i, u), i)
        heapify(self.unknown)


class ExpectedValueIncomingElicitor(ExpectedValueElicitor):
    """
    `ExpectedValueElicitor` that also elicits every offer it receives.

    This is the variant from Baarslag & Gerding (IJCAI 2015, Sec. 5.2), which
    "in addition, elicits all incoming offers". The paper notes that eliciting
    incoming offers is safer when costs are high, because the opponent is
    sure to accept those offers.

    When an offer arrives whose utility is still unknown, it is deep-elicited
    (at the usual cost) and becomes offerable before the elicitor responds.
    Because the offer is then offerable, `BaseElicitor.respond` does not query
    it a second time.
    """

    def _elicit_incoming(self, outcome: Outcome, state: MechanismState) -> None:
        """Deep-elicits `outcome`, makes it offerable, and removes it from the
        unknown heap."""
        strt = time.perf_counter()
        index = self.indices[outcome]
        u = self.do_elicit(outcome, state)
        self.preferences.distributions[outcome] = u
        self.offerable_outcomes.append(outcome)
        if self.unknown is None:
            self.init_unknowns()
        if isinstance(u, float):
            self.unknown = [_ for _ in self.unknown if _[1] != index]
            heapify(self.unknown)
        else:
            self.unknown = self.z_index(updated_outcomes=[outcome])
        self.elicitation_history.append(
            (outcome, u, state.step if state is not None else None)
        )
        self._elicitation_time += time.perf_counter() - strt

    def respond(self, state: MechanismState, source: str | None = None):
        """Elicits the incoming offer if it is still unknown, then responds as
        `BaseElicitor.respond` does."""
        offer = state.current_offer
        if (
            offer is not None
            and offer in self.indices
            and offer not in self.offerable_outcomes
        ):
            self._elicit_incoming(offer, state)
        return super().respond(state=state, source=source)


class OracleAcceptanceModel(DiscreteAcceptanceModel):
    """
    A perfect opponent model, which reads the opponent's real acceptance
    behaviour.

    - If the opponent accepts stochastically from a known table of
      probabilities (for example `LimitedOutcomesNegotiator` or
      `LimitedOutcomesAcceptor`), the model returns those probabilities. It
      never calls the opponent, so it does not consume the opponent's random
      draws.
    - Otherwise, it delegates to negmas's `PeekingDiscreteAcceptanceModel`,
      which asks the opponent whether it would accept the outcome now and
      returns 1 for accept and 0 otherwise. This is exact only for opponents
      that respond deterministically, and it needs a negmas that includes
      the `PeekingDiscreteAcceptanceModel` fix (commit 453732f, after
      0.17.0).

    Args:
        outcomes: The outcomes of the negotiation.
        opponent: The opponent negotiator. If it is `None`, `resolver` is
                  called whenever the opponent is needed.
        resolver: A callable that returns the opponent (or `None`). It is
                  used when the opponent is not yet known at construction
                  time.
    """

    def __init__(
        self,
        outcomes,
        opponent: SAONegotiator | None = None,
        resolver: Callable[[], SAONegotiator | None] | None = None,
    ):
        """Creates an `OracleAcceptanceModel`. See the class docstring."""
        super().__init__(outcomes=outcomes)
        self._opponent = opponent
        self._resolver = resolver
        self._peeker: PeekingDiscreteAcceptanceModel | None = None

    @property
    def opponent(self) -> SAONegotiator | None:
        """The modeled opponent, resolved lazily if needed."""
        if self._opponent is None and self._resolver is not None:
            self._opponent = self._resolver()
        return self._opponent

    def probability_of_acceptance_indx(self, outcome_index: int) -> float:
        """The opponent's real probability of accepting this outcome."""
        outcome = self.outcomes[outcome_index]
        opp = self.opponent
        if outcome is None or opp is None:
            return 0.0
        acceptance = getattr(opp, "_acceptance", None)
        prob = getattr(acceptance, "prob", None) if acceptance is not None else None
        if isinstance(prob, dict):
            return float(prob.get(outcome, 0.0))
        if isinstance(prob, (int, float)):
            return float(prob)
        nmi = getattr(opp, "_nmi", None)
        if nmi is None or nmi.state is None or not nmi.state.running:
            # nothing to ask before the negotiation starts (the index is
            # rebuilt every round, see `PerfectForesightElicitor`)
            return 0.0
        if self._peeker is None or self._peeker.opponents[0] is not opp:
            self._peeker = PeekingDiscreteAcceptanceModel(
                outcomes=self.outcomes, opponents=opp
            )
        return self._peeker.probability_of_acceptance_indx(outcome_index)

    def update_rejected_indx(self, outcome_index: int):
        """Does nothing. The oracle is always exact."""

    def update_offered_indx(self, outcome_index: int):
        """Does nothing. The oracle is always exact."""


class PerfectForesightElicitor(PandoraElicitor):
    """
    The theoretical upper bound of Baarslag & Gerding (IJCAI 2015, Sec. 5.2):
    "the maximum utility that can be obtained by an elicitation strategy with
    perfect foresight; i.e., the agent pays elicitation costs, but is allowed
    to cheat by using a perfect opponent model".

    It runs Pandora's rule (`PandoraElicitor`) with an `OracleAcceptanceModel`
    instead of a learned opponent model. Do not confuse it with
    `FullKnowledgeElicitor` or `PerfectModelElicitor`, which have a perfect
    model of the *user* and ask no questions.

    Args:
        strategy: The elicitation strategy used to query the user.
        user: The user to elicit.
        opponent: The opponent negotiator. If it is not given, the opponent is
                  found among the negotiators of the mechanism the first time
                  it is needed.
        **kwargs: Passed to `PandoraElicitor`. Any `opponent_model_factory` is
                  replaced by the oracle.
    """

    def __init__(
        self,
        strategy: EStrategy,
        user: User,
        opponent: SAONegotiator | None = None,
        **kwargs,
    ) -> None:
        """Creates a `PerfectForesightElicitor`. See the class docstring."""
        kwargs.pop("opponent_model_factory", None)
        super().__init__(strategy=strategy, user=user, **kwargs)
        self._oracle_opponent = opponent
        self.opponent_model_factory = lambda nmi: OracleAcceptanceModel(
            outcomes=nmi.outcomes,
            opponent=self._oracle_opponent,
            resolver=self._find_opponent,
        )

    def before_eliciting(self):
        """Rebuilds the whole index from the oracle before each round.

        A deterministic opponent's acceptance changes over time, for example
        as an aspiration opponent concedes. The base class re-indexes only the
        outcomes that the opponent-model callbacks report, so without this
        rebuild the indices of every other outcome would keep their values
        from the start of the negotiation. The oracle reports whether an offer
        would be accepted *now*, not whether it will be accepted later.
        """
        if self.unknown is not None:
            self.unknown = self.z_index(updated_outcomes=None)
        super().before_eliciting()

    def _find_opponent(self) -> SAONegotiator | None:
        """Finds the other negotiator in this elicitor's mechanism."""
        mechanism = getattr(self._nmi, "_mechanism", None)
        if mechanism is None:
            return None
        for negotiator in mechanism.negotiators:
            if negotiator is not self:
                return negotiator
        return None
