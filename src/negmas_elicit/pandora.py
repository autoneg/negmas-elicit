"""Pandora's-box and practical preference elicitation.

This module contains two related families of elicitors:

- The **Pandora's-box** elicitors of Baarslag & Gerding (2015):

      Baarslag, T., & Gerding, E. H. (2015). Optimal incremental preference
      elicitation during negotiation. In *Proceedings of the 24th
      International Joint Conference on Artificial Intelligence (IJCAI'15)*,
      pp. 3--9. https://www.ijcai.org/Proceedings/15/Papers/008.pdf

  implemented by `PandoraElicitor` and `OptimalIncrementalElicitor`.

- The **practical elicitation strategies** of Mohammad & Nakadai (2018), which
  extend the optimal elicitation algorithm to the case where queries reduce
  (rather than remove) uncertainty in the utility function:

      Mohammad, Y., & Nakadai, S. (2018). Utility elicitation during
      negotiation with practical elicitation strategies. In *2018 IEEE
      International Conference on Systems, Man, and Cybernetics (SMC)*,
      pp. 3100--3107. https://doi.org/10.1109/SMC.2018.00525

  implemented by `FastElicitor`, `MeanElicitor`, `BalancedElicitor`,
  `AspiringElicitor`, `OptimisticElicitor`, and `PessimisticElicitor`
  (`FullElicitor` and `RandomIndexElicitor` are baselines built on the same
  framework).
"""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable
from heapq import heapify, heappop
from math import sqrt
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.optimize as opt
from negmas.common import MechanismState, Value
from negmas.models.acceptance import AdaptiveDiscreteAcceptanceModel
from negmas.negotiators.helpers import PolyAspiration
from negmas.outcomes import Outcome
from negmas.sao import AspirationNegotiator, SAONegotiator

from negmas_elicit.base import BaseElicitor
from negmas_elicit.common import _loc, _scale
from negmas_elicit.expectors import (
    AspiringExpector,
    BalancedExpector,
    MaxExpector,
    MeanExpector,
    MinExpector,
)

if TYPE_CHECKING:
    from negmas.common import NegotiatorMechanismInterface
    from negmas.helpers.prob import Distribution
    from negmas.models.acceptance import DiscreteAcceptanceModel
    from negmas.preferences import IPUtilityFunction

    from negmas_elicit.expectors import Expector
    from negmas_elicit.strategy import EStrategy
    from negmas_elicit.user import User

__all__ = [
    "BasePandoraElicitor",
    "PandoraElicitor",
    "OptimalElicitor",
    "OptimalIncrementalElicitor",
    "FullElicitor",
    "RandomIndexElicitor",
    "weitzman_index_uniform",
    "FastElicitor",
    "MeanElicitor",
    "BalancedElicitor",
    "AspiringElicitor",
    "PessimisticElicitor",
    "OptimisticElicitor",
]


def weitzman_index_uniform(
    loc: float, scale: float, cost: float, time_discount: float = 1.0
) -> float:
    """Implements Weitzman's 1979 Bandora's Box index calculation.

    Args:
        loc: Loc of the uniform distribution to update
        scale: Scale of the uniform distribution to update
        cost: cost of opening a box
        time_discount: time discount. Assumed unity (no discounting) for
                       negotiation.

    Returns:
        The index value of this distribution.

    """
    # assume zi < l
    end = loc + scale
    z = time_discount * (loc + end) / 2.0 - cost

    b = -2 * (end + scale * (1.0 - time_discount) / time_discount)
    c = end * end - 2 * scale * cost / time_discount

    d = b * b - 4 * c
    if d < 0:
        z1 = z2 = -1.0
    else:
        d = sqrt(d)
        z1 = (d - b) / 2.0
        z2 = -(d + b) / 2.0

    if z <= loc and not loc < z1 <= end and not loc < z2 <= end:
        return z
    if z > loc and loc < z1 <= end and not loc < z2 <= end:
        return z1
    if z > loc and not loc < z1 <= end and loc < z2 <= end:
        return z2

    if z <= loc or (z - loc) < 1e-5:
        return z
    elif loc < z1 <= end:
        return z1
    elif loc < z2 <= end:
        return z2
    for _ in (z1, z2):
        if abs(_ - loc) < 1e-5 or abs(_ - end) < 1e-3:
            return _
    print(
        f"No solutions are found for (l={loc}, s={scale}, c={cost}, time_discount={time_discount}) [{z}, {z1}, {z2}]"
    )
    return 0.0


class BasePandoraElicitor(BaseElicitor):
    """
    The base class of all Pandora's box based algorithms.

    These algorithms are based on the Pandora's Box problem from optimal search
    theory, first introduced by Weitzman (1979). In the context of negotiation,
    this approach treats the unknown utility values as "boxes" that can be opened
    (elicited) at a cost.

    The Pandora's box approach to preference elicitation during negotiation was
    introduced by Baarslag and Gerding (2015).

    References
    ----------
    .. [Weitzman1979] Weitzman, M. L. (1979). Optimal Search for the Best Alternative.
       Econometrica, 47(3), 641-654.
       https://doi.org/10.2307/1910412

       BibTeX::

           @article{weitzman1979optimal,
               title={Optimal search for the best alternative},
               author={Weitzman, Martin L},
               journal={Econometrica: Journal of the Econometric Society},
               pages={641--654},
               year={1979},
               publisher={JSTOR}
           }

    .. [BaarslagGerding2015] Baarslag, T., & Gerding, E. H. (2015).
       Optimal incremental preference elicitation during negotiation.
       In Proceedings of the 24th International Conference on Artificial
       Intelligence (IJCAI'15), 3-9. AAAI Press.
       https://dl.acm.org/doi/10.5555/2832249.2832250

       BibTeX::

           @inproceedings{baarslag2015optimal,
               title={Optimal incremental preference elicitation during negotiation},
               author={Baarslag, Tim and Gerding, Enrico H},
               booktitle={Proceedings of the 24th International Conference on Artificial Intelligence},
               pages={3--9},
               year={2015},
               organization={AAAI Press}
           }

    Args:
        user: A `User` object that can be elicited
        strategy: An elicitation strategy that determines the questions to
                  be asked and their order.
        base_negotiator: The base negotiator used for responding and proposing
        deep_elicitation: If True, a single elicitation act (`elicit_single`)
                          will elicit the utility value of an outcome until
                          its uncertainty is under `epsilon`.
        opponent_model_factory: A callable to create opponent models. An opponent model is
                                used to estimate acceptance probability of outcomes.
        expector_factory: A callable to create an `Expector`
        single_elicitation_per_round: If True, only a single elicitation act (call to
                                      `elicit_single` is allowed per negotiation round.
        continue_eliciting_past_reserved_val: If True, continue elicitation even if the
                                              estimated utility is under the reserved value.
        epsilon: A small number to represent small uncertainty after which no more elicitation
                 is done.
        true_utility_on_zero_cost: If `True`, zero cost will force the final elicited
                                   value of any outcome to exactly match the utility
                                   function. If `False`, the final utility value after
                                   elicitation may be within `epsilon` from the true
                                   value.
        assume_uniform: If True, assume that all utility distributions are uniform
        user_model_in_index: Use the user model in the index
        precalculated_index: The index is calculated once and never updated
                             when the opponent model probabilities of acceptance
                             change.
        incremental: Only valid if `precalculated_index` is not set. If set,
                     only the outcomes for which the opponemt model acceptance
                     probability have changed will be updated whenever such
                     a change occures. Otherwise, all outcomes will be updated
                     on every change.
        max_aspiration: Maximum aspiration.
        aspiration_type: Aspiration type. Can be "boulware", "linear", "conceder" or a numric
                         exponent.
    """

    def __init__(
        self,
        user: User,
        strategy: EStrategy,
        *,
        base_negotiator: SAONegotiator = AspirationNegotiator(),
        deep_elicitation: bool,
        opponent_model_factory: None
        | (
            Callable[[NegotiatorMechanismInterface], DiscreteAcceptanceModel]
        ) = lambda x: AdaptiveDiscreteAcceptanceModel.from_negotiation(nmi=x),
        expector_factory: Expector | Callable[..., Expector] = MeanExpector,
        single_elicitation_per_round=False,
        continue_eliciting_past_reserved_val=False,
        epsilon=0.001,
        true_utility_on_zero_cost=False,
        assume_uniform=True,
        user_model_in_index=True,
        precalculated_index=False,
        incremental=True,
        max_aspiration=0.99,
        aspiration_type="boulware",
    ) -> None:
        """Creates a Pandora's-box-based elicitor. See the class docstring
        for the meaning of all parameters.
        """
        super().__init__(
            strategy=strategy,
            user=user,
            opponent_model_factory=opponent_model_factory,
            expector_factory=expector_factory,
            single_elicitation_per_round=single_elicitation_per_round,
            continue_eliciting_past_reserved_val=continue_eliciting_past_reserved_val,
            epsilon=epsilon,
            true_utility_on_zero_cost=true_utility_on_zero_cost,
            base_negotiator=base_negotiator,
        )
        self.add_capabilities(
            {
                "propose": True,
                "respond": True,
                "propose-with-value": False,
                "max-proposals": None,  # indicates infinity
            }
        )
        self.my_last_proposals: Outcome | None = None
        self.deep_elicitation = deep_elicitation
        self.elicitation_history: list = []
        self.cutoff_utility: float = 0.0
        self.opponent_model: DiscreteAcceptanceModel | None = None
        self._elicitation_time: float = 0.0
        self.offerable_outcomes: list[Outcome] = []
        self.unknown: list[tuple[float, int]] | None = None
        self.assume_uniform = assume_uniform
        self.user_model_in_index = user_model_in_index
        self.precalculated_index = precalculated_index
        self.incremental = incremental
        self.__asp = PolyAspiration(max_aspiration, aspiration_type)

    def utility_at(self, x):
        """Returns the aspiration level (in `[0, 1]`) at relative time `x`,
        used as the utility of rejection.

        Args:
            x: The relative time (between 0 and 1) at which to evaluate the
               aspiration curve.

        Returns:
            The aspiration level at `x`.
        """
        return self.__asp.utility_at(x)

    def utility_on_rejection(self, outcome: Outcome, state: MechanismState) -> Value:
        """Uses the aspiration level as the utility of rejection.

        Remarks:
            - This does not depend on using `AspirationNegotiator` as the
              base_negotiator.
        """
        return self.utility_at(state.relative_time)

    def update_cutoff_utility(self) -> None:
        r"""
        Updates the cutoff utility under which no elicitation is done.

        Remarks:
            - By default it uses :math:`max_{o \in \Omega \cup \phi}{u(o)}` for
              all outcomes :math:`o \in \Omega` and the None outcome representing
              reserved value
        """
        self.cutoff_utility = self.reserved_value
        expected_utilities = [
            self.user_preferences(outcome) for outcome in self.offerable_outcomes
        ]
        if len(expected_utilities) > 0:
            self.cutoff_utility = max(expected_utilities)

    def do_elicit(self, outcome: Outcome, state: MechanismState) -> Value:
        """
        Does a real elicitation step.

        Args:
            outcome: The outcome to elicit
            state: The state at which elicitation is happening

        Remarks:
            - If `deep_elicitation` is set, the strategy is applied until the
              uncertainty in the utility value for `outcome` is less than the
              accuracty limit otherwise, apply it once.
        """
        if not self.deep_elicitation:
            return self.strategy.apply(user=self.user, outcome=outcome)[0]

        while True:
            u, _ = self.strategy.apply(user=self.user, outcome=outcome)
            if isinstance(u, float):
                break
            if u.scale < self.acc_limit:
                u = float(u)
                break

        # we do that after the normal elicitation so that the elicitation time
        # is recorded correctly
        # TODO find a way to avoid calling deep elicitation in this case
        # for speedup. The problem is that I need to calcualate the elicitation
        # time correctly (at least estimate it)
        if self.user.cost_of_asking() == 0.0 and self.true_utility_on_zero_cost:
            return self.user.ufun(outcome)
        return u

    def z_index(self, updated_outcomes: list[Outcome] | None = None):
        """
        Update the internal z-index or create it if needed.

        Args:
            updated_outcomes: A list of the outcomes with updated utility values.
        """
        n_outcomes = self._nmi.n_outcomes
        outcomes = self._nmi.outcomes
        unknown = self.unknown
        if unknown is None:
            unknown = [(-self.reserved_value, _) for _ in range(n_outcomes)]
        else:
            unknown = [_ for _ in unknown if _[1] is not None]

        xw = list(self.preferences.distributions.values())
        if len(unknown) == 0:
            # Return the (empty) list, not None: `on_opponent_model_updated`
            # assigns the result to `self.unknown`, and a `None` there makes
            # the next `can_elicit()`/`offer_to_elicit()` call `init_unknowns`,
            # which rebuilds the heap with *every* outcome and re-elicits
            # outcomes that are already known.
            return unknown
        unknown_indices = [_[1] for _ in unknown if _[1] is not None]
        if updated_outcomes is None:
            updated_outcomes = unknown_indices
        else:
            updated_outcomes = [self.indices[_] for _ in updated_outcomes]
            updated_outcomes = list(set(unknown_indices).intersection(updated_outcomes))
        if len(updated_outcomes) == 0:
            return unknown
        z = unknown
        if self.assume_uniform:
            for j, (u, i) in enumerate(unknown):
                if i is None or i not in updated_outcomes:
                    continue
                loc = xw[i].loc if not isinstance(xw[i], float) else xw[i]
                scale = xw[i].scale if not isinstance(xw[i], float) else 0.0
                if self.user_model_in_index:
                    p = self.opponent_model.probability_of_acceptance(outcomes[i])
                    current_loc = loc
                    loc = p * loc + (1 - p) * self.reserved_value
                    scale = (
                        p * (current_loc + scale) + (1 - p) * self.reserved_value - loc
                    )
                cost = self.user.cost_of_asking()
                z[j] = (-weitzman_index_uniform(loc, scale, cost=cost), i)
        else:

            def qualityfun(z, distribution, cost):
                """Qualityfun.

                Args:
                    z: Z.
                    distribution: Distribution.
                    cost: Cost.
                """
                c_estimate = distribution.expect(lambda x: x - z, lb=z, ub=1.0)
                if self.user_model_in_index:
                    p = self.opponent_model.probability_of_acceptance(outcomes[i])
                    c_estimate = p * c_estimate + (1 - p) * self.reserved_value
                return sqrt(c_estimate - cost)

            for j, (u, i) in enumerate(unknown):
                if i is None or i not in updated_outcomes:
                    continue
                cost = self.user.cost_of_asking()
                f = functools.partial(qualityfun, distribution=xw[i], cost=cost)
                z[j] = (
                    -opt.minimize(
                        f, x0=np.asarray([u]), bounds=[(0.0, 1.0)], method="L-BFGS-B"
                    ).x[0],
                    i,
                )
                # we always push the reserved value for the outcome None representing breaking
        heapify(z)
        return z

    def init_unknowns(self):
        """
        Initializes the unknowns list which is a list of Tuples [-u(o), o] for o in outcomes.
        """
        self.unknown = self.z_index(updated_outcomes=None)

    def offer_to_elicit(self) -> tuple[float, int | None]:
        """
        Returns the maximum estimaged utility and the corresponding outocme


        Remarks:
            - This method assumes that each element of the unkown list is a
              `tuple` of negative the utility value and the outcome.
            - It also assumest that the first item in the unknown list contains
              the outocme with maximum estimated utility and the negative
              of the corresponding estimated utility.
        """
        if self.unknown is None:
            self.init_unknowns()
        unknowns = self.unknown
        if len(unknowns) > 0:
            return -unknowns[0][0], unknowns[0][1]
        return self.reserved_value, None

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """
        Updates the unknown list (and makes sure it is a heap) given the given utility
        value for the given outcome.
        """
        if self.unknown is None:
            self.init_unknowns()
        self.unknown[0] = (
            -weitzman_index_uniform(_loc(u), _scale(u), self.user.cost_of_asking()),
            self.unknown[0][1],
        )
        heapify(self.unknown)

    def remove_best_offer_from_unknown_list(self) -> tuple[float, int]:
        """
        Removes the best offer from the unkonwn list and returns it.
        """
        if self.unknown is None:
            self.init_unknowns()
        return heappop(self.unknown)

    def elicit_single(self, state: MechanismState):
        """
        Does a single elicitation act

        Args:
            state: mechanism state

        Remarks:
            The process goes as follows:

            1. Find the offer to elicit using `offer_to_elicit`.
            2. If the utility of that offer is less than the cutoff utility,
               or the best offer to elicit is `None`, stop eliciting and return.
            3. call `do_elicit` once.
            4. update the distribution of the elicited outcome
            5. add the elicited outcome to the offerable outcomes
            6. If the utility of the best outcome is a number, remove it
               from the unknown outcomes list otherwise jsut update it
            7. Update the cutoff utility and elicitation history.
        """
        z, best_index = self.offer_to_elicit()
        if z < self.cutoff_utility:
            return False
        if best_index is None:
            return self.continue_eliciting_past_reserved_val
        outcome = self._nmi.outcomes[best_index]
        u = self.do_elicit(outcome, None)
        self.preferences.distributions[outcome] = u
        expected_value = self.offering_utility(outcome, state=state)
        # TODO confirm that offerable_outcomes need not be unique or use
        # a set for it.
        self.offerable_outcomes.append(outcome)
        if isinstance(u, float):
            self.remove_best_offer_from_unknown_list()
        else:
            self.update_best_offer_utility(outcome, u)
        self.cutoff_utility = max(
            (self.cutoff_utility, self.expect(expected_value, state=state))
        )
        self.elicitation_history.append((outcome, u, state.step))
        return True

    def init_elicitation(
        self, preferences: IPUtilityFunction | Distribution | None, **kwargs
    ):
        """
        Initializes the elicitation process (called only once).

        Remarks:

            - After calling the parent's `init_elicitation`, this method calls
              `init_unknowns` to initialize the unknown list.
        """
        super().init_elicitation(preferences=preferences, **kwargs)
        strt_time = time.perf_counter()
        self.cutoff_utility = self.reserved_value
        self.unknown = None  # needed as init_unknowns uses unknown
        self.init_unknowns()
        self._elicitation_time += time.perf_counter() - strt_time

    def before_eliciting(self):
        """Called before starting elicitation at every negotiation round.

        Remarks:
            - It just updates cutoff utility
        """
        self.update_cutoff_utility()

    def can_elicit(self) -> bool:
        """
        Checks whether there are any unknowns in the unknowns list.
        """
        if self.unknown is None:
            self.init_unknowns()
        return len(self.unknown) > 0

    def on_opponent_model_updated(
        self, outcomes: list[Outcome], old: list[float], new: list[float]
    ) -> None:
        """
        Called when the opponent model is updated.

        Args:
            outcomes: changed outcomes
            old: old probabilities of acceptance
            new: new probabilities of acceptance

        Remarks:
            Updates the unknown list only if precalculated_index was not set.
        """
        if not self.precalculated_index:
            self.unknown = self.z_index(
                updated_outcomes=outcomes if self.incremental else None
            )


class FullElicitor(BasePandoraElicitor):
    """
    Does full deep elicitation in the first call to `elicit`.
    """

    def __init__(
        self,
        strategy: EStrategy,
        user: User,
        epsilon=0.001,
        true_utility_on_zero_cost=False,
        base_negotiator: SAONegotiator = AspirationNegotiator(),
        **kwargs,
    ) -> None:
        """Creates a `FullElicitor` (always uses `deep_elicitation=True`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            epsilon: A small number used to stop elicitation once the
                     uncertainty in the utility value is under it.
            true_utility_on_zero_cost: If `True`, zero cost forces the final
                                       elicited value to exactly match the
                                       utility function.
            base_negotiator: The base negotiator used for proposing/responding.
            **kwargs: Additional keyword arguments passed to
                      `BasePandoraElicitor.__init__`.
        """
        kwargs["deep_elicitation"] = True
        super().__init__(
            strategy=strategy,
            user=user,
            epsilon=epsilon,
            true_utility_on_zero_cost=true_utility_on_zero_cost,
            base_negotiator=base_negotiator,
            **kwargs,
        )
        self.elicited = False

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """Does nothing since `FullElicitor` elicits every outcome at once
        in `elicit` rather than maintaining an incrementally-updated index.

        Args:
            outcome: The outcome whose utility changed (unused).
            u: The new utility value (unused).
        """
        pass

    def init_elicitation(
        self, preferences: IPUtilityFunction | Distribution | None, **kwargs
    ):
        """Initializes elicitation and resets the `elicited` flag so that
        `elicit` performs full elicitation once at the start of the
        negotiation.

        Args:
            preferences: The (uncertain) prior utility function.
            **kwargs: Additional keyword arguments (unused; parent is called
                      without them).
        """
        super().init_elicitation(preferences=preferences)
        strt_time = time.perf_counter()
        self.elicited = False
        self._elicitation_time += time.perf_counter() - strt_time

    def elicit(self, state: MechanismState):
        """Elicits the exact utility of every outcome the first time it is
        called, then does nothing on subsequent calls.

        Args:
            state: The mechanism state.
        """
        if not self.elicited:
            outcomes = self._nmi.outcomes
            utilities = [
                self.expect(self.do_elicit(outcome, state=state), state=state)
                for outcome in self._nmi.outcomes
            ]
            self.offerable_outcomes = list(outcomes)
            self.elicitation_history = [zip(outcomes, utilities)]
            self.elicited = True

    def init_unknowns(self) -> None:
        """Sets the unknown list to empty since `FullElicitor` elicits all
        outcomes at once in `elicit` instead of maintaining a Weitzman-index
        based unknown list.

        Returns:
            An empty list.
        """
        self.unknown = []


class RandomIndexElicitor(BasePandoraElicitor):
    """
    Uses a random index instead of the optimal z-index used by the Pandora's
    box solution.

    This is *not* the random baseline of Baarslag & Gerding (2015) or
    Mohammad & Nakadai (2018) (which elicit one random outcome per round; see
    `negmas_elicit.RandomElicitor`): it keeps eliciting, in random order,
    while the random index exceeds the cutoff utility.
    """

    def __init__(
        self,
        strategy: EStrategy,
        user: User,
        deep_elicitation=True,
        true_utility_on_zero_cost=False,
        base_negotiator: SAONegotiator = AspirationNegotiator(),
        opponent_model_factory: None
        | (
            Callable[[NegotiatorMechanismInterface], DiscreteAcceptanceModel]
        ) = lambda x: AdaptiveDiscreteAcceptanceModel.from_negotiation(nmi=x),
        single_elicitation_per_round=False,
        **kwargs,
    ) -> None:
        """Creates a `RandomIndexElicitor`.

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            deep_elicitation: If `True`, each elicitation act narrows an
                              outcome's utility down to `epsilon` accuracy
                              rather than doing a single query.
            true_utility_on_zero_cost: If `True`, zero cost forces the final
                                       elicited value to exactly match the
                                       utility function.
            base_negotiator: The base negotiator used for proposing/responding.
            opponent_model_factory: A callable used to create the opponent model.
            single_elicitation_per_round: If `True`, only a single elicitation
                                          act is allowed per negotiation round.
            **kwargs: Additional keyword arguments passed to
                      `BasePandoraElicitor.__init__`.
        """
        kwargs["epsilon"] = 0.001
        super().__init__(
            strategy=strategy,
            user=user,
            deep_elicitation=deep_elicitation,
            true_utility_on_zero_cost=true_utility_on_zero_cost,
            opponent_model_factory=opponent_model_factory,
            single_elicitation_per_round=single_elicitation_per_round,
            base_negotiator=base_negotiator,
            **kwargs,
        )

    def init_unknowns(self) -> None:
        """Builds the unknown list with a uniformly random index (instead of
        the Weitzman z-index) for every outcome plus one entry (mapped to
        `None`) representing breaking the negotiation."""
        n = self._nmi.n_outcomes
        z: list[tuple[float, int | None]] = list(
            zip((-random.random() for _ in range(n + 1)), range(n + 1))
        )
        z[-1] = (z[-1][0], None)
        heapify(z)
        self.unknown = z

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """Does nothing since indices here are random and do not depend on
        the elicited utility value.

        Args:
            outcome: The outcome whose utility changed (unused).
            u: The new utility value (unused).
        """
        pass

    def on_opponent_model_updated(
        self, outcomes: list[Outcome], old: list[float], new: list[float]
    ) -> None:
        """Does nothing, since the random index does not depend on the
        opponent model.

        The inherited handler recomputed `z_index` for the updated outcomes.
        That replaced their random indices with Weitzman indices and dropped
        the `None` (break-off) entry, so after the first opponent offer the
        elicitor was no longer random.

        Args:
            outcomes: The outcomes whose acceptance probability changed (unused).
            old: The old acceptance probabilities (unused).
            new: The new acceptance probabilities (unused).
        """


class PandoraElicitor(BasePandoraElicitor):
    """
    Implements the Pandora's box based elicitation algorithm for negotiation.

    This algorithm treats the unknown utility values of outcomes as "boxes" that
    can be opened (elicited) at a cost. It uses the Weitzman index to determine
    the optimal order in which to elicit preferences, balancing the expected
    benefit of learning the true utility against the cost of elicitation.

    The algorithm was introduced by Baarslag and Gerding (2015) and is based on
    Weitzman's (1979) solution to the Pandora's Box problem from optimal search
    theory.

    References
    ----------
    .. [BaarslagGerding2015] Baarslag, T., & Gerding, E. H. (2015).
       Optimal incremental preference elicitation during negotiation.
       In Proceedings of the 24th International Conference on Artificial
       Intelligence (IJCAI'15), 3-9. AAAI Press.
       https://dl.acm.org/doi/10.5555/2832249.2832250

       BibTeX::

           @inproceedings{baarslag2015optimal,
               title={Optimal incremental preference elicitation during negotiation},
               author={Baarslag, Tim and Gerding, Enrico H},
               booktitle={Proceedings of the 24th International Conference on Artificial Intelligence},
               pages={3--9},
               year={2015},
               organization={AAAI Press}
           }

    .. [Weitzman1979] Weitzman, M. L. (1979). Optimal Search for the Best Alternative.
       Econometrica, 47(3), 641-654.
       https://doi.org/10.2307/1910412

       BibTeX::

           @article{weitzman1979optimal,
               title={Optimal search for the best alternative},
               author={Weitzman, Martin L},
               journal={Econometrica: Journal of the Econometric Society},
               pages={641--654},
               year={1979},
               publisher={JSTOR}
           }

    Args:
        strategy: The elicitation strategy
        user: The user to elicit
    """

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates a `PandoraElicitor` with the standard Pandora's box
        settings (deep elicitation, mean expector, aspiration negotiator,
        adaptive opponent model).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments overriding the defaults,
                      passed to `BasePandoraElicitor.__init__`.
        """
        # Respect an explicitly-passed base negotiator (e.g. the one the
        # mechanism configures from `toughness`); only default to a fresh
        # AspirationNegotiator when none is given. Previously this always
        # overrode the caller's base_negotiator, which gave the Pandora family
        # a different (boulware) concession curve than the other elicitors and
        # made the tournament compare concession strategies, not elicitors.
        kwargs.setdefault("base_negotiator", AspirationNegotiator())
        # These are PandoraElicitor's *defaults*, not overrides. Subclasses
        # (FastElicitor, MeanElicitor, BalancedElicitor, ...) set their own
        # `deep_elicitation`/`expector_factory`/... before calling super();
        # using `setdefault` (not `update`) lets those subclass values win.
        # Previously `kwargs.update(...)` clobbered every subclass override, so
        # the whole family collapsed to (deep=True, MeanExpector) -- which is
        # why the tournament rows for pandora/fast/mean/balanced/optimistic/
        # pessimistic were byte-identical.
        for _k, _v in dict(
            opponent_model_factory=lambda x: AdaptiveDiscreteAcceptanceModel.from_negotiation(
                nmi=x
            ),
            expector_factory=MeanExpector,
            deep_elicitation=True,
            single_elicitation_per_round=False,
            continue_eliciting_past_reserved_val=False,
            epsilon=0.001,
            assume_uniform=True,
            user_model_in_index=True,
            precalculated_index=False,
            incremental=True,
            true_utility_on_zero_cost=False,
        ).items():
            kwargs.setdefault(_k, _v)
        super().__init__(strategy=strategy, user=user, **kwargs)


OptimalElicitor = PandoraElicitor
"""Alias for `PandoraElicitor`, under the name used in Mohammad & Nakadai
(SMC 2018): "the optimal elicitation algorithm with deep elicitation"."""


class FastElicitor(PandoraElicitor):
    """
    Same as `PandoraElicitor` but does not use deep elicitation.

    This is one of the practical elicitation strategies of Mohammad & Nakadai
    (2018), which extend the optimal (Pandora's-box) elicitation of Baarslag &
    Gerding (2015) to the case where queries reduce, rather than remove, the
    uncertainty in the utility function.

    References
    ----------
    .. [MohammadNakadai2018] Mohammad, Y., & Nakadai, S. (2018). Utility
       elicitation during negotiation with practical elicitation strategies.
       In *2018 IEEE International Conference on Systems, Man, and Cybernetics
       (SMC)*, 3100--3107. https://doi.org/10.1109/SMC.2018.00525
    """

    def __init__(self, *args, **kwargs):
        """Creates a `FastElicitor` (forces `deep_elicitation=False`).

        Args:
            *args: Positional arguments passed to `PandoraElicitor.__init__`.
            **kwargs: Additional keyword arguments passed to
                      `PandoraElicitor.__init__`.
        """
        kwargs["deep_elicitation"] = False
        super().__init__(*args, **kwargs)

    def update_best_offer_utility(self, outcome: Outcome, u: Value):
        """We need not do anything here as we will remove the outcome anyway to the known list"""

    def do_elicit(self, outcome: Outcome, state: MechanismState):
        """Elicits a single (shallow) query for `outcome` then reduces the
        resulting utility distribution to a real number using `expect`.

        Args:
            outcome: The outcome to elicit.
            state: The mechanism state.

        Returns:
            The expected (real-valued) utility estimate for `outcome`.
        """
        return self.expect(super().do_elicit(outcome, state), state=state)


class OptimalIncrementalElicitor(FastElicitor):
    """
    Same as `FastElicitor` but uses incremental elicitation which simply
    means that it only updates the index for outcomes that are affected
    by changes in the opponent model.

    This is the optimal incremental elicitation method of Baarslag & Gerding
    (2015) (the "optimal" variant of the Pandora's-box approach), built here
    on top of the practical `FastElicitor`.

    References
    ----------
    .. [BaarslagGerding2015] Baarslag, T., & Gerding, E. H. (2015). Optimal
       incremental preference elicitation during negotiation. In
       *Proceedings of the 24th International Conference on Artificial
       Intelligence (IJCAI'15)*, 3--9. AAAI Press.
       https://www.ijcai.org/Proceedings/15/Papers/008.pdf
    """

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates an `OptimalIncrementalElicitor` (forces `incremental=True`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments passed to
                      `FastElicitor.__init__`.
        """
        kwargs.update(dict(incremental=True))
        super().__init__(strategy=strategy, user=user, **kwargs)


class MeanElicitor(OptimalIncrementalElicitor):
    """Same as `OptimalIncrementalElicitor` using `MeanExpector` for
    estimating utilities"""

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates a `MeanElicitor` (forces `expector_factory=MeanExpector`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments passed to
                      `OptimalIncrementalElicitor.__init__`.
        """
        kwargs.update(dict(expector_factory=MeanExpector))
        super().__init__(strategy=strategy, user=user, **kwargs)


class BalancedElicitor(OptimalIncrementalElicitor):
    """Same as `OptimalIncrementalElicitor` using `BalancedExpector` for
    estimating utilities"""

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates a `BalancedElicitor` (forces
        `expector_factory=BalancedExpector`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments passed to
                      `OptimalIncrementalElicitor.__init__`.
        """
        kwargs.update(dict(expector_factory=BalancedExpector))
        super().__init__(strategy=strategy, user=user, **kwargs)


class AspiringElicitor(OptimalIncrementalElicitor):
    """
    Same as `OptimalIncrementalElicitor` using aspiration level for
    estimating utilities.
    """

    def __init__(
        self,
        strategy: EStrategy,
        user: User,
        *,
        max_aspiration: float = 1.0,
        aspiration_type: float | Literal["linear", "conceder", "boulware"] = "linear",
        **kwargs,
    ) -> None:
        """Creates an `AspiringElicitor` using an `AspiringExpector` with the
        given aspiration parameters.

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            max_aspiration: The aspiration level at the start of the
                            negotiation, between 0 and 1.
            aspiration_type: The shape of the aspiration curve: `"boulware"`,
                             `"linear"`, `"conceder"`, or a numeric exponent.
            **kwargs: Additional keyword arguments passed to
                      `OptimalIncrementalElicitor.__init__`.
        """
        # `expector_factory` is called as `expector_factory(nmi)` (see
        # base.py::join), so the lambda must accept the nmi. Previously it took
        # no args and captured `self._nmi` (None at construction time); it was
        # never exercised because PandoraElicitor.__init__ used to clobber this
        # override back to MeanExpector.
        kwargs.setdefault(
            "expector_factory",
            lambda nmi: AspiringExpector(
                max_aspiration=max_aspiration,
                aspiration_type=aspiration_type,
                nmi=nmi,
            ),
        )
        super().__init__(
            strategy=strategy,
            user=user,
            max_aspiration=max_aspiration,
            aspiration_type=aspiration_type,
            **kwargs,
        )


class PessimisticElicitor(OptimalIncrementalElicitor):
    """Same as `OptimalIncrementalElicitor` using the minimum to estimate
    utilities."""

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates a `PessimisticElicitor` (forces
        `expector_factory=MinExpector`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments passed to
                      `OptimalIncrementalElicitor.__init__`.
        """
        kwargs.update(dict(expector_factory=MinExpector))
        super().__init__(strategy=strategy, user=user, **kwargs)


class OptimisticElicitor(OptimalIncrementalElicitor):
    """Same as `OptimalIncrementalElicitor` using the maximum to estimate
    utilities."""

    def __init__(self, strategy: EStrategy, user: User, **kwargs) -> None:
        """Creates an `OptimisticElicitor` (forces
        `expector_factory=MaxExpector`).

        Args:
            strategy: The elicitation strategy.
            user: The user to elicit.
            **kwargs: Additional keyword arguments passed to
                      `OptimalIncrementalElicitor.__init__`.
        """
        kwargs.update(dict(expector_factory=MaxExpector))
        super().__init__(strategy=strategy, user=user, **kwargs)
