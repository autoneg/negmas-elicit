"""
Implements all Value-of-Information based elicitation methods.
"""

from __future__ import annotations

import copy
import random
import time
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable
from heapq import heapify, heappop, heappush
from typing import TYPE_CHECKING

import numpy as np
from negmas.common import MechanismState, Value
from negmas.models.acceptance import AdaptiveDiscreteAcceptanceModel
from negmas.outcomes import Outcome
from negmas.sao import AspirationNegotiator, SAONegotiator
from sortedcontainers import SortedList

from negmas_elicit.base import BaseElicitor
from negmas_elicit.common import _loc, _scale, argmax
from negmas_elicit.expectors import Expector, MeanExpector
from negmas_elicit.queries import Answer, Query, RangeConstraint
from negmas_elicit.strategy import EStrategy

if TYPE_CHECKING:
    from negmas.common import NegotiatorMechanismInterface
    from negmas.helpers.prob import Distribution
    from negmas.models.acceptance import DiscreteAcceptanceModel
    from negmas.preferences import IPUtilityFunction

    from negmas_elicit.user import User

__all__ = [
    "BaseVOIElicitor",
    "OptimalQueryElicitor",
    "EntropyQueryElicitor",
    "NoQuestionsElicitor",
    "PerfectModelElicitor",
    "RandomQueryElicitor",
    "FastVOIElicitor",
    "VOINoUncertaintyElicitor",
    "OptimalVOIElicitor",
    "ApproximateVOIElicitor",
    "OQA",
]


class BaseVOIElicitor(BaseElicitor):
    """
    Base class for all Value of Information (VOI) elicitation algorithms.

    VOI-based elicitation algorithms evaluate the expected value of acquiring
    information about uncertain utility values and compare it against the cost
    of elicitation. They elicit preferences when the expected benefit exceeds
    the cost.

    This approach was introduced to negotiation by Baarslag and Kaisers (2017).

    References
    ----------
    .. [BaarslagKaisers2017] Baarslag, T., & Kaisers, M. (2017).
       The Value of Information in Automated Negotiation: A Decision Model
       for Eliciting User Preferences. In Proceedings of the 16th Conference
       on Autonomous Agents and MultiAgent Systems (AAMAS '17), 391-400.
       International Foundation for Autonomous Agents and Multiagent Systems.
       https://dl.acm.org/doi/10.5555/3091125.3091185

       BibTeX::

           @inproceedings{baarslag2017value,
               title={The value of information in automated negotiation: A decision model for eliciting user preferences},
               author={Baarslag, Tim and Kaisers, Michael},
               booktitle={Proceedings of the 16th Conference on Autonomous Agents and MultiAgent Systems},
               pages={391--400},
               year={2017},
               organization={IFAAMAS}
           }

    Args:
        strategy: The elicitation strategy. It is only used if `dynamic_query_set`
                  is set. In that case, the strategy is used to compile
                  the set of all possible queries during construction. If
                  using `dynamic_query_set` pass `None` for the strategy.
        user: The `User` to elicit.
        base_negotiator: The base negotiator used for proposing and responding.
        dynamic_query_set: If given, the user of the object is supposed to
                           manage the `queries` manually and the strategy is
                           not used.
        queries: An optinal list of queries to use.
        adaptive_answer_probabilities: If `True`, answer probabilities will not
                                       be considered equal for all possible
                                       answers. The probability of getting an
                                       answer will be based on the current
                                       estimate of the utility value distribution.
        expector_factory: A `Callable` used to estimate real-valued utilities given
                          a distribution.
        opponent_model_factory: A `Callable` used to construct the opponent model.
        single_elicitation_per_round: If set, a single query is allowed per round.
        continue_eliciting_past_reserved_val: If set, elicition will continue
                                              even if the estimated utility
                                              of an outcome is less than the
                                              reserved value.
        epsilon: A small number used to stop elicitation when the uncertainty
                 in the utility value is within it.
        true_utility_on_zero_cost: If set, the true utility will be elicited
                                   for outcomes if the elicitation cost is zero.
        each_outcome_once: If set, each outcome is to be offered exactly once.
        update_related_queries: If set, queries that are related to one that
                                was asked and answered will get updated based
                                on the answer.
    """

    def __init__(
        self,
        strategy: EStrategy,
        user: User,
        *,
        dynamic_query_set=False,
        queries: list[tuple[Outcome | None, Query | None, float | None]] | None = None,
        adaptive_answer_probabilities=True,
        each_outcome_once=False,
        update_related_queries=True,
        **kwargs,
    ) -> None:
        """Creates a VOI-based elicitor. See the class docstring for the
        meaning of all parameters.
        """
        super().__init__(strategy=strategy, user=user, **kwargs)
        self.eeu_query = None
        self.query_index_of_outcome = None
        self.dynamic_query_set = dynamic_query_set
        self.adaptive_answer_probabilities = adaptive_answer_probabilities
        self.current_eeu = None
        self.eus = None
        self.queries: list[tuple[Outcome | None, Query | None, float | None]] = (
            queries if queries is not None else []
        )
        self.outcome_in_policy = None
        self.each_outcome_once = each_outcome_once
        self.queries_of_outcome = None
        self.update_related_queries = update_related_queries
        self.total_voi = 0.0

    @abstractmethod
    def _query_eeu(
        self, query, qindex, outcome, cost, outcome_index, eu_policy, eeu
    ) -> float:
        """
        Find the eeu value associated with this query and return it with
        the query index.

        Args:
            query: The query object
            qindex: The index of the query in the queries list
            outcome: The outcome about which is this query
            cost: The cost of asking the query
            outcome_index: The index of the outcome in the outcomes list
            eu_policy: The expected utility policy
            eeu: The current EEU

        Remarks:
            - Should return - EEU

        """

    def init_query_eeus(self) -> None:
        """Updates the heap eeu_query which has records of (-EEU, quesion)"""
        queries = self.queries
        eu_policy, eeu = self.eu_policy, self.current_eeu
        eeu_query = []
        for qindex, current in enumerate(queries):
            outcome, query, cost = current
            if query is None or outcome is None:
                continue
            outcome_index = self.indices[outcome]
            qeeu = self._query_eeu(
                query, qindex, outcome, cost, outcome_index, eu_policy, eeu
            )
            eeu_query.append((qeeu, qindex))
        heapify(eeu_query)
        self.eeu_query = eeu_query

    @abstractmethod
    def init_optimal_policy(self) -> None:
        """Computes the optimal offering policy (order in which to offer
        outcomes) given the negotiator's current utility priors.

        The optimal policy should be sorted ascendingly
        on -EU or -EU * Acceptance"""

    def init_elicitation(
        self,
        preferences: IPUtilityFunction | Distribution | None,
        queries: list[tuple[Outcome | None, Query | None, float | None]] | None = None,
        **kwargs,
    ) -> None:
        """
        Initializes the elicitation process once.

        Remarks:
            - After calling parent, it checks that `dynamic_query_set`, `queries`
              and `strategy` settings are consistent.
            - It then calls, `init_optimal_policy` to initialize the optimal
              policy
            - The set of queries is updated from the strategy if needed and
              a mapping from outcomes to their queries is created if `update_related_queries`
              is set to be used for updating related queries later.
            - It then calls `init_query_eeus` to initialize the EEU of all
              queries.
        """
        super().init_elicitation(preferences=preferences)
        strt_time = time.perf_counter()
        nmi = self._nmi
        self.eus = np.array([_.mean() for _ in self.utility_distributions()])
        self.offerable_outcomes = nmi.outcomes
        if self.dynamic_query_set and not isinstance(self.strategy, EStrategy):
            raise ValueError(
                f"The strategy must be a EStrategy for {self.__class__.__name__}"
            )
        if not self.dynamic_query_set and self.strategy is not None:
            raise ValueError(
                "If you are not using a dynamic query set, then you cannot pass a strategy. It will not be used"
            )
        if not self.dynamic_query_set and self.queries is None and queries is None:
            raise ValueError(
                "If you are not using a dynamic query set then you must pass a set of queries"
            )
        if self.dynamic_query_set and queries is not None:
            raise ValueError(
                "You cannot pass a set of queries if you use dynamic ask sets"
            )
        if not self.dynamic_query_set and queries is not None:
            assert self.queries is not None
            self.queries += queries
        self.init_optimal_policy()
        if self.dynamic_query_set:
            assert (
                self.strategy is not None
                and nmi is not None
                and nmi.outcomes is not None
            )
            # NOTE: the per-query cost must be the real cost of asking, NOT 0.0.
            # It is baked into the query's EEU (qeeu = cost - E[EEU_after]) and
            # drives the ask/stop gate in `elicit_single`. With 0.0 the gate
            # degenerates from "ask iff VOI > cost" to "ask iff VOI > 0",
            # causing runaway over-elicitation.
            self.queries = [
                (outcome, self.strategy.next_query(outcome), self.user.cost_of_asking())
                for outcome in nmi.outcomes
            ]
        else:
            if self.update_related_queries:
                queries_of_outcome = defaultdict(list)
                for i, (_o, _q, _c) in enumerate(self.queries):
                    queries_of_outcome[_o].append(i)
                self.queries_of_outcome = queries_of_outcome
        self.init_query_eeus()
        self._elicitation_time += time.perf_counter() - strt_time

    def best_offer(self, state: MechanismState) -> tuple[Outcome | None, float]:
        """
        The best offer and its corresponding utility

        Args:
            state: The mechanism state

        Remarks:
            - It will return (`None`, reserved-value) if the best outcome has
              a utility less than the reserved value.
            - It uses the internal eu_policy heap to find the best outcome.
            - If each-outcome-once is set, the best outcome is popped from the
              heap which prevents it from ever being selected again.

        """
        if self.each_outcome_once:
            # TODO this needs correction. When I opp from the eu_policy, all eeu_query become wrong
            if len(self.eu_policy) < 1:
                self.init_optimal_policy()
            _, outcome_index = self.eu_policy.pop()
        else:
            outcome_index = self.eu_policy[0][1]
        if self.eus[outcome_index] < self.reserved_value:
            return None, self.reserved_value
        return (
            self._nmi.outcomes[outcome_index],
            self.expect(
                self.preferences(self._nmi.outcomes[outcome_index]), state=state
            ),
        )

    def can_elicit(self) -> bool:
        """Always can elicit"""
        return True

    def best_offers(
        self, n: int, state: MechanismState
    ) -> list[tuple[Outcome | None, float]]:
        """Returns the best offer repeated n times"""
        return [self.best_offer(state)] * n

    def before_eliciting(self):
        """Called every round before trying to elicit. Does nothing"""

    def on_opponent_model_updated(
        self, outcomes: list[Outcome], old: list[float], new: list[float]
    ) -> None:
        """
        Called whenever the opponent model is updated.

        Args:
            outcomes: The updated outomes. None means all outcomes
            old: The old acceptance probabilities
            new: The new acceptance probabilities

        Remarks:
            It calls `init_optimal_policy` and `init_query_eeus` if any old
            value is not equal to a new value.
        """
        if any(o != n for o, n in zip(old, new)):
            self.init_optimal_policy()
            self.init_query_eeus()

    def update_optimal_policy(
        self, index: int, outcome: Outcome, oldu: float, newu: float
    ):
        """Updates the optimal policy after a change to the utility value
        of some outcome.

        Args:
            outcome: The outcome whose utiltiy have changed
            oldu: The old utility
            newu: The new utility

        Remarks:
            It just calls `update_optimal_policy`

        """
        if oldu != newu:
            self.init_optimal_policy()

    def add_query(self, qeeu: tuple[float, int]) -> None:
        """Adds a query to the heap of queries

        Args:
            qeeu: A Tuple giving (-EEU, query_index)

        Remarks:
            - Note that the first member of the tuple is **minus** the EEU
            - The sedond member of the tuple is an index of the query in
              the queries list (not the query itself).
        """
        heappush(self.eeu_query, qeeu)

    def elicit_single(self, state: MechanismState):
        """
        Called to conduct a single eliciataion act.

        Args:
            state: The mechanism state

        Remarks:
            - It returns False ending eliciatation if eeu_query is empty or
              `can_elicit` returns False
            - The algorithm outline is as follows:

                1. Pops the top query with its EEU from the heap
                2. elicitation is stopped if the top query is None, the eeu
                   is less than the current EEU, or the EEU after asking will
                   be less than the reserved value.
                3. If dynamic_query_set, the strategy is invoked to get
                   the next query, otherwise, the user is asked the top
                   query and the related queries are updated.
                4. The expected utility is updated base on the answer received
                   from the user and `update_optimal_policy` is called followed
                   by `init_query_eeus`.
        """
        if self.eeu_query is not None and len(self.eeu_query) < 1:
            return False
        if not self.can_elicit():
            return False
        eeu, q = heappop(self.eeu_query)
        # `-eeu` == E[EEU after asking] - this query's cost (cost is baked into
        # qeeu). Gate 1: ask iff VOI > cost, i.e. (-eeu) > current EEU.
        if q is None or -eeu <= self.current_eeu:
            return False
        # Gate 2 (reserved-value backstop): `-eeu` already accounts for this
        # query's cost, so only the *accumulated* elicitation cost is subtracted
        # here (subtracting cost_of_asking again would double-count).
        if (not self.continue_eliciting_past_reserved_val) and (
            -eeu - self.elicitation_cost < self.reserved_value
        ):
            return False
        outcome, query, cost = self.queries[q]
        if query is None:
            return False
        self.queries[q] = (None, None, None)
        oldu = self.preferences.distributions[outcome]
        if _scale(oldu) < 1e-7:
            return False
        if self.dynamic_query_set:
            newu, u = self.strategy.apply(user=self.user, outcome=outcome)
        else:
            u = self.user.ask(query)
            newu = u.answer.constraint.marginal(outcome)
            newu = self._prune_related_queries(outcome, newu, oldu)
        self.total_voi += -eeu - self.current_eeu
        outcome_index = self.indices[outcome]
        if _scale(newu) < 1e-7:
            self.preferences.distributions[outcome] = newu
        else:
            self.preferences.distributions[outcome] = newu & oldu
        eu = float(newu)
        self.eus[outcome_index] = eu
        self.update_optimal_policy(
            index=outcome_index, outcome=outcome, oldu=float(oldu), newu=eu
        )
        if self.dynamic_query_set:
            # real cost, not 0.0 (see note in init_elicitation) so the newly
            # queued query's EEU carries its cost into the ask/stop gate.
            o, q, c = (
                outcome,
                self.strategy.next_query(outcome),
                self.user.cost_of_asking(),
            )
            if not (o is None or q is None):
                self.queries.append((o, q, c))
                qeeu = self._query_eeu(
                    query,
                    len(self.queries) - 1,
                    outcome,
                    cost,
                    outcome_index,
                    self.eu_policy,
                    self.current_eeu,
                )
                self.add_query((qeeu, len(self.queries) - 1))
        self.init_query_eeus()
        self.elicitation_history.append((query, newu, state.step, self.current_eeu))
        return True

    def utility_on_rejection(self, outcome: Outcome, state: MechanismState) -> Value:
        """Not applicable to VOI elicitors: they compute the optimal
        offering policy and its EEU directly rather than modeling a
        per-outcome utility of rejection.

        Args:
            outcome: Outcome to evaluate (unused).
            state: Current mechanism state (unused).

        Raises:
            ValueError: Always raised; this method should never be called
                        on a VOI elicitor.
        """
        raise ValueError("utility_on_rejection should never be called on VOI Elicitors")


class OptimalQueryElicitor(BaseVOIElicitor):
    """
    The Optimal Query Agent (OQA) for preference elicitation during negotiation.

    This algorithm evaluates the value of information for each possible query
    and selects queries that maximize the expected utility improvement minus
    the elicitation cost. It computes an optimal offering policy and updates
    it as new information is acquired.

    The algorithm was introduced by Baarslag and Kaisers (2017).

    References
    ----------
    .. [BaarslagKaisers2017] Baarslag, T., & Kaisers, M. (2017).
       The Value of Information in Automated Negotiation: A Decision Model
       for Eliciting User Preferences. In Proceedings of the 16th Conference
       on Autonomous Agents and MultiAgent Systems (AAMAS '17), 391-400.
       International Foundation for Autonomous Agents and Multiagent Systems.
       https://dl.acm.org/doi/10.5555/3091125.3091185

       BibTeX::

           @inproceedings{baarslag2017value,
               title={The value of information in automated negotiation: A decision model for eliciting user preferences},
               author={Baarslag, Tim and Kaisers, Michael},
               booktitle={Proceedings of the 16th Conference on Autonomous Agents and MultiAgent Systems},
               pages={391--400},
               year={2017},
               organization={IFAAMAS}
           }
    """

    def eeu(self, policy: np.ndarray, eus: np.ndarray) -> float:
        """Computes the Expected Expected Utility (EEU) of following `policy`
        (the negotiator's own offering order), i.e. the expected utility
        obtained from offering outcomes in `policy` order given the
        opponent's acceptance probabilities, discounted by the probability
        that earlier offers in the policy were rejected."""
        p = np.ones(len(policy) + 1)
        m = self.opponent_model.acceptance_probabilities()[policy]
        r = 1 - m
        eup = -eus * m
        p[1:-1] = np.cumprod(r[:-1])
        try:
            result = np.sum(eup * p[:-1])
        except FloatingPointError:
            result = 0.0
            try:
                result = eup[0] * p[0]
                for i in range(1, len(eup)):
                    try:
                        result += eup[0] * p[i]
                    except Exception:
                        break
            except FloatingPointError:
                result = 0.0
        return round(float(result), 6)

    def init_optimal_policy(self) -> None:
        """Computes the optimal offering policy (order in which to offer
        outcomes) given the negotiator's current utility priors and the
        opponent model's acceptance probabilities."""
        nmi = self._nmi
        n_outcomes = nmi.n_outcomes
        # remaining_steps = nmi.remaining_steps if nmi.remaining_steps is not None else nmi.n_outcomes
        D = n_outcomes
        indices = set(list(range(n_outcomes)))
        p = self.opponent_model.acceptance_probabilities()
        eus = self.eus
        eeus1outcome = eus * p
        best_indx = argmax(eeus1outcome)
        eu_policy = [(-eus[best_indx], best_indx)]
        indices.remove(best_indx)
        D -= 1
        best_eeu = eus[best_indx]
        for _ in range(D):
            if len(indices) < 1:
                break
            candidate_policies = [copy.copy(eu_policy) for _ in indices]
            best_index, best_eeu, eu_policy = None, -10.0, None
            for i, candidate_policy in zip(indices, candidate_policies):
                heappush(candidate_policy, (-eus[i], i))
                # now we have the sorted list of outcomes as a candidate policy
                _policy = np.array([_[1] for _ in candidate_policy])
                _eus = np.array([_[0] for _ in candidate_policy])
                current_eeu = self.eeu(policy=_policy, eus=_eus)
                if (
                    current_eeu > best_eeu
                ):  # all numbers are negative so really that means current_eeu > best_eeu
                    best_eeu, best_index, eu_policy = current_eeu, i, candidate_policy
            if best_index is not None:
                indices.remove(best_index)
        self.outcome_in_policy = {}
        for i, (_, outcome) in enumerate(eu_policy):
            self.outcome_in_policy[outcome] = i
        heapify(eu_policy)
        self.eu_policy, self.current_eeu = eu_policy, best_eeu

    def _query_eeu(
        self, query, qindex, outcome, cost, outcome_index, eu_policy, eeu
    ) -> float:
        current_util = self.preferences(outcome)
        answers = query.answers
        answer_probabilities = query.probs
        answer_eeus = []
        for answer in answers:
            self.init_optimal_policy()
            policy_record_index = self.outcome_in_policy[outcome_index]
            eu_policy = copy.deepcopy(self.eu_policy)
            new_util = (
                -float(answer.constraint.marginal(outcome) & current_util),
                outcome_index,
            )
            eu_policy[policy_record_index] = new_util
            heapify(eu_policy)
            _policy = np.array([_[1] for _ in eu_policy])
            _eus = np.array([_[0] for _ in eu_policy])
            answer_eeus.append(self.eeu(policy=_policy, eus=_eus))
        return cost - sum(a * b for a, b in zip(answer_probabilities, answer_eeus))


#: Cutoffs of the query set used by Baarslag & Kaisers (AAMAS 2017, Sec. 4.1):
#: Q = {"is u(w) > c?" | w in outcomes, c in {0.1, ..., 0.9}}.
BK2017_CUTOFFS: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(1, 10))


def _threshold_query(outcome: Outcome, cutoff: float) -> Query:
    """Builds the boolean query "is u(outcome) > cutoff?".

    The query itself costs nothing (`Query.cost == 0`). `User.ask` charges the
    user's per-question cost, so asking k of these queries costs exactly
    k x `User.cost`.
    """
    return Query(
        answers=[
            Answer(
                outcomes=[outcome],
                constraint=RangeConstraint(rng=(cutoff, 1.0)),
                name="yes",
            ),
            Answer(
                outcomes=[outcome],
                constraint=RangeConstraint(rng=(0.0, cutoff)),
                name="no",
            ),
        ],
        cost=0.0,
        probs=[0.5, 0.5],
        name=f"{outcome}>{cutoff}",
    )


class NoQuestionsElicitor(OptimalQueryElicitor):
    """
    The "No Questions" baseline of Baarslag & Kaisers (AAMAS 2017, Sec. 4.2).
    It "does not perform any queries and thus relies solely on prior utility
    information".

    It is an `OptimalQueryElicitor` (the Optimal Query Agent, OQA) that never
    queries the user, so it negotiates exactly as OQA does at zero queries.
    It is the lower bound that OQA reaches when queries become prohibitively
    expensive.

    In this package all elicitors make their offers through the base
    negotiator, and OQA's offering policy only drives the accept decision in
    `respond`. In practice this class therefore behaves like `DummyElicitor`
    (the benchmark tables show identical results). It exists so that the
    AAMAS 2017 baseline has its own name and shares OQA's code path.

    Args:
        strategy: Ignored. It is accepted so that every elicitor can be
                  created with the same arguments.
        user: The user (never asked).
        **kwargs: Passed to `OptimalQueryElicitor`. `dynamic_query_set` and
                  `queries` are ignored.
    """

    def __init__(self, strategy: EStrategy | None = None, user: User = None, **kwargs):
        """Creates the elicitor. See the class docstring."""
        kwargs.pop("dynamic_query_set", None)
        kwargs.pop("queries", None)
        super().__init__(
            strategy=None, user=user, dynamic_query_set=False, queries=None, **kwargs
        )

    def init_query_eeus(self) -> None:
        """No queries, so there is no EEU heap to build."""
        self.eeu_query = []

    def _query_eeu(
        self, query, qindex, outcome, cost, outcome_index, eu_policy, eeu
    ) -> float:
        return 0.0

    def elicit_single(self, state: MechanismState):
        """Never asks anything."""
        return False

    def _ask_threshold_query(
        self, outcome: Outcome, query: Query, state: MechanismState | None
    ) -> None:
        """Asks `query` about `outcome`, intersects the answer with the
        current belief, and updates the offering policy. Used by the
        query-asking subclasses."""
        oldu = self.preferences.distributions[outcome]
        response = self.user.ask(query)
        if response.answer is None:
            return
        newu = response.answer.constraint.marginal(outcome)
        if _scale(newu) < 1e-7:
            self.preferences.distributions[outcome] = newu
        else:
            self.preferences.distributions[outcome] = newu & oldu
        outcome_index = self.indices[outcome]
        neweu = float(self.preferences.distributions[outcome])
        self.eus[outcome_index] = neweu
        self.update_optimal_policy(
            index=outcome_index, outcome=outcome, oldu=float(oldu), newu=neweu
        )
        self.elicitation_history.append(
            (query, newu, state.step if state is not None else None, self.current_eeu)
        )


class PerfectModelElicitor(NoQuestionsElicitor):
    """
    The "Perfect Model" baseline (theoretical upper bound) of Baarslag &
    Kaisers (AAMAS 2017, Sec. 4.2). It has "by momentarily inspecting the
    user's real utilities, perfect knowledge ... and hence it does not require
    additional information from the user".

    It is a `NoQuestionsElicitor` that uses the user's true utilities instead
    of the prior. It never queries and pays no elicitation cost.

    It is the AAMAS 2017 counterpart of `FullKnowledgeElicitor` ("full
    knowledge" in Mohammad & Nakadai, SMC 2018; "ideal" in AAMAS 2019), and
    in this package it behaves the same, because offers come from the base
    negotiator for both. It should not be confused with
    `PerfectForesightElicitor`, which has a perfect *opponent* model and
    still pays to elicit.
    """

    def init_elicitation(self, preferences, queries=None, **kwargs) -> None:
        """Initializes from the prior, then replaces every belief with the
        user's true (point) utility and recomputes the offering policy."""
        super().init_elicitation(preferences=preferences, queries=queries, **kwargs)
        strt = time.perf_counter()
        outcomes = self._nmi.outcomes
        true_utils = [float(self.user.ufun(o)) for o in outcomes]
        for o, u in zip(outcomes, true_utils):
            self.preferences.distributions[o] = u
        self.eus = np.array(true_utils)
        self.init_optimal_policy()
        self._elicitation_time += time.perf_counter() - strt


class EntropyQueryElicitor(NoQuestionsElicitor):
    """
    The Entropy Query Agent benchmark of Baarslag & Kaisers (AAMAS 2017,
    Sec. 4.2).

    For a given k, it "incrementally selects those queries from Q that
    maximize entropy in the user model by dividing the posterior in half. That
    is, in each state p, it selects the query
    :math:`\\arg\\min_{q \\in Q} |P(yes \\mid p, q) - 1/2|`. The user response
    is used to update p, followed by another query selected by the same
    principle, until a total of k queries have been posed."

    The query set is the paper's
    :math:`Q = \\{q_{\\omega,c} \\mid \\omega \\in \\Omega, c \\in \\{0.1, \\ldots,
    0.9\\}\\}` of boolean queries "is :math:`u_\\omega > c`?" (see `cutoffs`). Each
    query costs the user's per-question cost. Apart from how it chooses
    queries, it is identical to `OptimalQueryElicitor`, as in the paper's
    setup, where all strategies negotiate the same way. The criterion improves the accuracy of
    the user model and ignores how the information affects the outcome.

    :math:`P(yes)` is computed from the current belief, which is uniform on
    its support. A query whose cutoff is outside the current support of its
    outcome is uninformative and is skipped. Elicitation stops after k
    queries, or earlier if no informative query is left.

    Args:
        strategy: Ignored. It is accepted so that every elicitor can be
                  created with the same arguments.
        user: The user to elicit.
        n_queries: k, the total number of queries to ask during the
                   negotiation.
        cutoffs: The cutoff values c of the query set.
        **kwargs: Passed to `OptimalQueryElicitor`.
    """

    def __init__(
        self,
        strategy: EStrategy | None = None,
        user: User = None,
        *,
        n_queries: int = 10,
        cutoffs: tuple[float, ...] = BK2017_CUTOFFS,
        **kwargs,
    ):
        """Creates an `EntropyQueryElicitor`. See the class docstring."""
        super().__init__(strategy=strategy, user=user, **kwargs)
        self.n_queries = n_queries
        self.cutoffs = tuple(cutoffs)
        self.n_queries_asked = 0
        self._cutoff_of_query: list[float] = []

    def init_elicitation(self, preferences, queries=None, **kwargs) -> None:
        """Builds the query set Q and resets the query counter."""
        outcomes = list(self._nmi.outcomes)
        self.queries = []
        self._cutoff_of_query = []
        built = []
        for o in outcomes:
            for c in self.cutoffs:
                built.append((o, _threshold_query(o, c), 0.0))
                self._cutoff_of_query.append(c)
        self.n_queries_asked = 0
        super().init_elicitation(preferences=preferences, queries=built, **kwargs)

    def _best_entropy_query(self) -> int | None:
        """The index of the query whose P(yes) is closest to 1/2."""
        best, best_score = None, float("inf")
        for qi, (outcome, query, _) in enumerate(self.queries):
            if query is None or outcome is None:
                continue
            u = self.preferences.distributions[outcome]
            lo, width = _loc(u), _scale(u)
            if width < 1e-7:
                continue
            c = self._cutoff_of_query[qi]
            if c <= lo + 1e-9 or c >= lo + width - 1e-9:
                continue
            score = abs((lo + width - c) / width - 0.5)
            if score < best_score:
                best, best_score = qi, score
        return best

    def elicit_single(self, state: MechanismState):
        """Asks the maximum-entropy query, unless k queries have already been
        asked or no informative query is left."""
        if self.n_queries_asked >= self.n_queries:
            return False
        qi = self._best_entropy_query()
        if qi is None:
            return False
        outcome, query, _ = self.queries[qi]
        self.queries[qi] = (None, None, None)
        self.n_queries_asked += 1
        self._ask_threshold_query(outcome, query, state)
        return True


class RandomQueryElicitor(NoQuestionsElicitor):
    """
    The random elicitation baseline of Mohammad & Nakadai (AAMAS 2019,
    Sec. 7): "a random elicitation algorithm that selects an outcome
    :math:`\\omega` and cutoff utility value :math:`x_\\omega` randomly to
    construct questions for the user".

    In each round it asks up to `queries_per_round` questions of the form
    "is :math:`u(\\omega) > x`?". For each question, :math:`\\omega` is drawn
    uniformly from the outcomes whose belief is still wider than
    `resolution`, and :math:`x` is drawn uniformly from that outcome's
    current support, so every question can split the belief. It stops once
    every belief is narrower than `resolution`, or when the best attainable
    utility minus the cost paid so far falls to the reserved value (see
    `BaseElicitor.elicit`).

    The paper does not say how many random questions are asked, or when.
    One question per round matches the random baselines of Baarslag &
    Gerding (IJCAI 2015) and Mohammad & Nakadai (SMC 2018); see
    `RandomElicitor`, which instead picks a random *outcome* and elicits it
    deeply. Apart from how it chooses queries, this class is identical to
    `OptimalQueryElicitor`, like the AAMAS 2017 benchmarks.

    Args:
        strategy: Ignored. It is accepted so that every elicitor can be
                  created with the same arguments.
        user: The user to elicit.
        queries_per_round: The maximum number of random questions asked
                           per negotiation round.
        resolution: Beliefs narrower than this are not queried again.
        **kwargs: Passed to `OptimalQueryElicitor`.
    """

    def __init__(
        self,
        strategy: EStrategy | None = None,
        user: User = None,
        *,
        queries_per_round: int = 1,
        resolution: float = 0.025,
        **kwargs,
    ):
        """Creates a `RandomQueryElicitor`. See the class docstring."""
        super().__init__(strategy=strategy, user=user, **kwargs)
        self.queries_per_round = queries_per_round
        self.resolution = resolution
        self.n_queries_asked = 0
        self._round: int | None = None
        self._asked_this_round = 0

    def init_elicitation(self, preferences, queries=None, **kwargs) -> None:
        """Initializes elicitation and resets the query counters."""
        super().init_elicitation(preferences=preferences, queries=queries, **kwargs)
        self.n_queries_asked = 0
        self._round, self._asked_this_round = None, 0

    def elicit_single(self, state: MechanismState):
        """Asks one random question, unless this round's quota is used up or
        every belief is already narrower than `resolution`."""
        step = state.step if state is not None else None
        if step != self._round:
            self._round, self._asked_this_round = step, 0
        if self._asked_this_round >= self.queries_per_round:
            return False
        candidates = [
            o
            for o in self._nmi.outcomes
            if _scale(self.preferences.distributions[o]) >= self.resolution
        ]
        if not candidates:
            return False
        outcome = random.choice(candidates)
        u = self.preferences.distributions[outcome]
        lo, width = _loc(u), _scale(u)
        cutoff = random.uniform(lo, lo + width)
        self._asked_this_round += 1
        self.n_queries_asked += 1
        self._ask_threshold_query(outcome, _threshold_query(outcome, cutoff), state)
        return True


class FastVOIElicitor(BaseVOIElicitor):
    """
    FastVOI algorithm for efficient utility elicitation during negotiations.

    This algorithm improves upon the standard VOI approach by using incremental
    updates to the optimal policy, avoiding full recomputation when utility
    estimates change. This results in significantly faster elicitation while
    maintaining the same quality of decisions.

    The algorithm was introduced by Mohammad and Nakadai (2018).

    References
    ----------
    .. [MohammadNakadai2018] Mohammad, Y., & Nakadai, S. (2018).
       FastVOI: Efficient utility elicitation during negotiations.
       In International Conference on Principles and Practice of Multi-Agent
       Systems (PRIMA 2018), 560-567. Springer.
       https://link.springer.com/chapter/10.1007/978-3-030-03098-8_42

       BibTeX::

           @inproceedings{mohammad2018fastvoi,
               title={FastVOI: Efficient utility elicitation during negotiations},
               author={Mohammad, Yasser and Nakadai, Shinji},
               booktitle={International Conference on Principles and Practice of Multi-Agent Systems},
               pages={560--567},
               year={2018},
               organization={Springer}
           }
    """

    def init_optimal_policy(self) -> None:
        """Computes the optimal offering policy (order in which to offer
        outcomes) given the negotiator's current utility priors and the
        opponent model's acceptance probabilities."""
        nmi = self._nmi
        n_outcomes = nmi.n_outcomes
        eus = -self.eus
        eu_policy = SortedList(zip(eus, range(n_outcomes)))
        policy = np.array([_[1] for _ in eu_policy])
        eu = np.array([_[0] for _ in eu_policy])
        p = np.ones(len(policy) + 1)
        ac = self.opponent_model.acceptance_probabilities()[policy]
        eup = -eu * ac
        r = 1 - ac
        p[1:] = np.cumprod(r)
        try:
            s = np.cumsum(eup * p[:-1])
        except FloatingPointError:
            s = np.zeros(len(eup))
            try:
                s[0] = eup[0] * p[0]
            except FloatingPointError:
                s[0] = 0
            for i in range(1, len(eup)):
                try:
                    s[i] = s[i - 1] + eup[0] * p[i]
                except Exception:
                    s[i:] = s[i - 1]
                    break
        self.current_eeu = round(s[-1], 6)
        self.p, self.s = p, s
        self.eu_policy = SortedList(eu_policy)
        self.outcome_in_policy = {}
        for j, pp in enumerate(self.eu_policy):
            self.outcome_in_policy[pp[1]] = pp

    def _query_eeu(
        self, query, qindex, outcome, cost, outcome_index, eu_policy, eeu
    ) -> float:
        answers = query.answers
        answer_probabilities = query.probs
        answer_eeus = []
        current_util = self.preferences(outcome)
        old_util = self.outcome_in_policy[outcome_index]
        old_indx = eu_policy.index(old_util)
        eu_policy.remove(old_util)
        for answer in answers:
            reeu = self.current_eeu
            a = self.opponent_model.probability_of_acceptance(outcome)
            eu = float(answer.constraint.marginal(outcome) & current_util)
            if old_util[0] != -eu:
                new_util = (-eu, outcome_index)
                p, s = self.p, self.s
                eu_policy.add(new_util)
                new_indx = eu_policy.index(new_util)
                moved_back = new_indx > old_indx or new_indx == old_indx
                u_old, u_new = -old_util[0], eu
                try:
                    if new_indx == old_indx:
                        reeu = eeu - a * u_old * p[new_indx] + a * u_new * p[new_indx]
                    else:
                        s_before_src = s[old_indx - 1] if old_indx > 0 else 0.0
                        if moved_back:
                            p_after = p[new_indx + 1]
                            if a < 1.0 - 1e-6:
                                reeu = (
                                    s_before_src
                                    + (s[new_indx] - s[old_indx]) / (1 - a)
                                    + a * u_new * p_after / (1 - a)
                                    + eeu
                                    - s[new_indx]
                                )
                            else:
                                reeu = s_before_src + eeu - s[new_indx]
                        else:
                            s_before_dst = s[new_indx - 1] if new_indx > 0 else 0.0
                            if a < 1.0 - 1e-6:
                                reeu = (
                                    s_before_dst
                                    + a * u_new * p[new_indx]
                                    + (s_before_src - s_before_dst) * (1 - a)
                                    + eeu
                                    - s[old_indx]
                                )
                            else:
                                reeu = (
                                    s_before_dst
                                    + a * u_new * p[new_indx]
                                    + eeu
                                    - s[old_indx]
                                )
                except FloatingPointError:
                    pass

                self.eu_policy.remove(new_util)
            answer_eeus.append(reeu)
        self.eu_policy.add(old_util)
        qeeu = cost - sum(a * b for a, b in zip(answer_probabilities, answer_eeus))
        return qeeu


class VOINoUncertaintyElicitor(BaseVOIElicitor):
    """A dummy VOI Elicitation Agent. It simply assumes no uncertainty in
    own utility function"""

    def eeu(self, policy: np.ndarray, eup: np.ndarray) -> float:
        """Computes the Expected Expected Utility (EEU) of following `policy`
        (the negotiator's own offering order), i.e. the expected utility
        obtained from offering outcomes in `policy` order given the
        opponent's acceptance probabilities, discounted by the probability
        that earlier offers in the policy were rejected."""
        p = np.ones(len(policy) + 1)
        r = 1 - self.opponent_model.acceptance_probabilities()[policy]
        p[1:] = np.cumprod(r)
        try:
            result = np.sum(eup * p[:-1])
        except FloatingPointError:
            result = 0.0
            try:
                result = eup[0] * p[0]
                for i in range(1, len(eup)):
                    try:
                        result += eup[0] * p[i]
                    except Exception:
                        break
            except FloatingPointError:
                result[0] = 0.0
        return float(result)  # it was - for a reason I do not undestand (2018.11.16)

    def init_optimal_policy(self) -> None:
        """Computes the optimal offering policy (order in which to offer
        outcomes) given the negotiator's current utility priors and the
        opponent model's acceptance probabilities."""
        nmi = self._nmi
        n_outcomes = nmi.n_outcomes
        p = self.opponent_model.acceptance_probabilities()
        eus = -self.eus * p
        eu_policy = SortedList(zip(eus, range(n_outcomes)))
        self.current_eeu = self.eeu(
            policy=np.array([_[1] for _ in eu_policy]),
            eup=np.array([_[0] for _ in eu_policy]),
        )
        self.eu_policy = eu_policy
        self.outcome_in_policy = {}
        # for j, (_, indx) in enumerate(eu_policy):
        for _, indx in eu_policy:
            self.outcome_in_policy[indx] = (_, indx)

    def init_query_eeus(self) -> None:
        """Does nothing since this dummy elicitor never elicits and hence
        needs no query-EEU heap."""
        pass

    def add_query(self, qeeu: tuple[float, int]) -> None:
        """Does nothing since this dummy elicitor never queues queries.

        Args:
            qeeu: A `(-EEU, query_index)` tuple (unused).
        """
        pass

    def _query_eeu(
        self, query, qindex, outcome, cost, outcome_index, eu_policy, eeu
    ) -> float:
        return -1.0

    def elicit_single(self, state: MechanismState):
        """Does nothing since this dummy elicitor assumes no uncertainty and
        therefore never elicits.

        Args:
            state: The mechanism state (unused).

        Returns:
            `False`, indicating no elicitation act was performed.
        """
        return False


class OptimalVOIElicitor(BaseElicitor):
    """
    Optimal VOI elicitor with continuous query generation ("Optimal" in
    Mohammad & Nakadai, AAMAS 2019). It searches every candidate threshold
    (`prune=False`). See `ApproximateVOIElicitor` for the variant that prunes
    the search ("Approximate" in the paper).

    This algorithm extends the VOI approach by automatically generating optimal
    queries of the form "Is u(o) > x?" without requiring the user to specify
    a finite set of queries beforehand. It finds the optimal threshold x that
    maximizes the value of information for each outcome.

    The algorithm was introduced by Mohammad and Nakadai (2019).

    References
    ----------
    .. [MohammadNakadai2019] Mohammad, Y., & Nakadai, S. (2019).
       Optimal Value of Information Based Elicitation During Negotiation.
       In Proceedings of the 18th International Conference on Autonomous
       Agents and MultiAgent Systems (AAMAS '19), 242-250.
       International Foundation for Autonomous Agents and Multiagent Systems.
       https://dl.acm.org/doi/10.5555/3306127.3331699

       BibTeX::

           @inproceedings{mohammad2019optimal,
               title={Optimal value of information based elicitation during negotiation},
               author={Mohammad, Yasser and Nakadai, Shinji},
               booktitle={Proceedings of the 18th International Conference on Autonomous Agents and MultiAgent Systems},
               pages={242--250},
               year={2019},
               organization={IFAAMAS}
           }
    """

    def __init__(
        self,
        user: User,
        *,
        base_negotiator: SAONegotiator = AspirationNegotiator(),
        adaptive_answer_probabilities=True,
        expector_factory: Expector | Callable[..., Expector] = MeanExpector,
        single_elicitation_per_round=False,
        continue_eliciting_past_reserved_val=False,
        epsilon=0.001,
        resolution=0.025,
        true_utility_on_zero_cost=False,
        each_outcome_once=False,
        update_related_queries=True,
        prune=False,
        opponent_model_factory: None
        | (
            Callable[[NegotiatorMechanismInterface], DiscreteAcceptanceModel]
        ) = lambda x: AdaptiveDiscreteAcceptanceModel.from_negotiation(nmi=x),
    ) -> None:
        """Creates an `OptimalVOIElicitor`.

        Args:
            user: The user to elicit.
            base_negotiator: The base negotiator used for proposing/responding.
            adaptive_answer_probabilities: If `True`, answer probabilities are
                                           based on the current estimate of the
                                           utility distribution rather than
                                           assumed equal.
            expector_factory: A `Callable` used to reduce a probabilistic
                              utility to a real number.
            single_elicitation_per_round: If `True`, only a single elicitation
                                          act is allowed per negotiation round.
            continue_eliciting_past_reserved_val: If `True`, elicitation
                                                  continues even if the
                                                  estimated utility is below
                                                  the reserved value.
            epsilon: A small number used to stop elicitation when the
                     uncertainty in the utility value is under it.
            resolution: The smallest utility-range width considered when
                        searching for the optimal query threshold `x` in
                        "is u(o) > x?" queries.
            true_utility_on_zero_cost: If `True`, the true utility will be
                                       elicited for outcomes if the
                                       elicitation cost is zero.
            each_outcome_once: If `True`, each outcome is to be offered
                               exactly once.
            update_related_queries: If `True`, queries related to one that
                                    was asked/answered get updated based on
                                    the answer.
            prune: If `True`, stops searching for better queries for an
                   outcome as soon as a valid one is found (faster but may
                   miss a slightly better query).
            opponent_model_factory: A `Callable` used to construct the
                                    opponent model.
        """
        super().__init__(
            strategy=None,
            user=user,
            opponent_model_factory=opponent_model_factory,
            expector_factory=expector_factory,
            single_elicitation_per_round=single_elicitation_per_round,
            continue_eliciting_past_reserved_val=continue_eliciting_past_reserved_val,
            epsilon=epsilon,
            true_utility_on_zero_cost=true_utility_on_zero_cost,
            base_negotiator=base_negotiator,
        )
        # todo confirm that I need this. aspiration mixin. I think I do not.
        # self.aspiration_init(max_aspiration=1.0, aspiration_type="boulware")
        self.eu_policy = None
        self.eeu_query = None
        self.query_index_of_outcome = None
        self.adaptive_answer_probabilities = adaptive_answer_probabilities
        self.current_eeu = None
        self.eus = None
        self.outcome_in_policy = None
        self.each_outcome_once = each_outcome_once
        self.queries_of_outcome = None
        self.queries = None
        self.update_related_queries = update_related_queries
        self.total_voi = 0.0
        self.resolution = resolution
        self.prune = prune

    def _update_query_eeus(self, k: int, outcome: Outcome, s, p, n, eeu, eus):
        """Updates the best query for a single outcome"""
        this_outcome_solutions = []
        m = self.opponent_model.probability_of_acceptance(outcome)
        m1 = 1.0 - m
        m2 = m / m1 if m1 > 1e-6 else 0.0
        uk = self.preferences.distributions[outcome]
        beta, alpha = uk.scale + uk.loc, uk.loc
        delta = beta - alpha
        if abs(delta) < max(self.resolution, 1e-6):
            return
        sk1, sk, pk = s[k - 1] if k > 0 else 0.0, s[k], p[k]
        for jp in range(k + 1):
            sjp1, _sjp = s[jp - 1] if jp > 0 else 0.0, s[jp]
            if (
                beta < eus[jp]
            ):  # ignore cases where it is impossible to go to this low j
                continue
            for jm in range(k, n):
                if jp == k and jm == k:
                    continue
                if (
                    alpha > eus[jp]
                ):  # ignore cases where it is impossible to go to this large j
                    continue
                try:
                    _, sjm = s[jm - 1] if jm > 0 else 0.0, s[jm]
                    if m1 > 1e-6:
                        y = ((sk1 - sk) + m * (sjm - sk1)) / m1
                    else:
                        y = 0.0
                    z = sk1 - sk + m * (sjp1 - sk1)
                    pjm1, pjp, _pjm = p[jm + 1], p[jp], p[jm]
                    if jp < k < jm:  # Problem 1
                        a = (m2 * pjm1 - m * pjp) / (2 * delta)
                        b = (y - z) / delta
                        c = (
                            2 * z * beta
                            + m * pjp * beta * beta
                            - 2 * y * alpha
                            - m2 * pjm1 * alpha * alpha
                        ) / (2 * delta)
                    elif jp < k == jm:  # Problem 2
                        a = m * (pk - pjp) / (2 * delta)
                        b = -(2 * z + m * pk * (beta + alpha)) / (2 * delta)
                        c = (
                            beta
                            * (2 * z + m * pjp * beta + m * pk * alpha)
                            / (2 * delta)
                        )
                    else:  # Problem 3
                        a = (m2 * pjm1 - m * pk) / (2 * delta)
                        b = (2 * y + m * pk * (beta + alpha)) / (2 * delta)
                        c = (
                            -alpha
                            * (2 * y + m * pk * beta + m2 * pjm1 * alpha)
                            / (2 * delta)
                        )
                    if abs(a) < 1e-6:
                        continue
                    x = -b / (2 * a)
                    voi = c - a * x * x
                except FloatingPointError:
                    continue
                if x < alpha or x > beta or voi < self.user.cost_of_asking():
                    if self.prune:
                        break
                    continue  # ignore cases when the optimum is at the limit
                q = Query(
                    answers=[
                        Answer(
                            outcomes=[outcome],
                            constraint=RangeConstraint((x, beta)),
                            name="yes",
                        ),
                        Answer(
                            outcomes=[outcome],
                            constraint=RangeConstraint((alpha, x)),
                            name="no",
                        ),
                    ],
                    probs=[(beta - x) / delta, (x - alpha) / delta],
                    name=f"{outcome}>{x}",
                )
                this_outcome_solutions.append((voi, q))
            if self.prune and len(this_outcome_solutions) > 0:
                break
        if len(this_outcome_solutions) > 0:
            voi, q = max(this_outcome_solutions, key=lambda x: x[0])
            self.queries.append((outcome, q, self.user.cost_of_asking()))
            qindx = len(self.queries) - 1
            heappush(self.eeu_query, (-voi - eeu, qindx))
            self.queries_of_outcome[outcome] = [qindx]

    def init_query_eeus(self) -> None:
        """Updates the heap eeu_query which has records of (-EEU, quesion)"""
        # todo code for creating the optimal queries
        outcomes = self._nmi.outcomes
        policy = [_[1] for _ in self.eu_policy]
        eus = [-_[0] for _ in self.eu_policy]
        n = len(outcomes)
        p, s = self.p, self.s
        eeu = self.current_eeu
        self.queries_of_outcome = dict()
        self.queries = []
        self.eeu_query = []
        heapify(self.eeu_query)
        for k, outcome_indx in enumerate(policy):
            self._update_query_eeus(
                k=k, outcome=outcomes[outcome_indx], s=s, p=p, n=n, eeu=eeu, eus=eus
            )

    def init_optimal_policy(self) -> None:
        """Computes the optimal offering policy (order in which to offer
        outcomes) given the negotiator's current utility priors and the
        opponent model's acceptance probabilities."""
        nmi = self._nmi
        n_outcomes = nmi.n_outcomes
        eus = -self.eus
        eu_policy = SortedList(zip(eus, range(n_outcomes)))
        policy = np.array([_[1] for _ in eu_policy])
        eu = np.array([_[0] for _ in eu_policy])
        p = np.ones(len(policy) + 1)
        ac = self.opponent_model.acceptance_probabilities()[policy]
        eup = -eu * ac
        r = 1 - ac
        p[1:] = np.cumprod(r)
        try:
            s = np.cumsum(eup * p[:-1])
        except FloatingPointError:
            s = np.zeros(len(eup))
            try:
                s[0] = eup[0] * p[0]
            except FloatingPointError:
                s[0] = 0
            for i in range(1, len(eup)):
                try:
                    s[i] = s[i - 1] + eup[0] * p[i]
                except Exception:
                    s[i:] = s[i - 1]
                    break
        self.current_eeu = round(s[-1], 6)
        self.p, self.s = p, s
        self.eu_policy = SortedList(eu_policy)
        self.outcome_in_policy = {}
        for j, pp in enumerate(self.eu_policy):
            self.outcome_in_policy[pp[1]] = pp

    def init_elicitation(
        self,
        preferences: IPUtilityFunction | Distribution | None,
        queries: list[tuple[Outcome | None, Query | None, float | None]] | None = None,
    ) -> None:
        """Initializes elicitation: computes the initial optimal offering
        policy and the optimal continuous ("is u(o) > x?") queries and their
        EEU.

        Args:
            preferences: The (uncertain) prior utility function.
            queries: Must be `None`; this elicitor always generates its own
                     continuous queries and does not accept a user-supplied
                     query set.

        Raises:
            ValueError: If `queries` is not `None`.
        """
        super().init_elicitation(preferences=preferences)
        if queries is not None:
            raise ValueError(
                "self.__class__.__name__ does not allow the user to specify queries"
            )
        strt_time = time.perf_counter()
        nmi = self._nmi
        self.eus = np.array([_.mean() for _ in self.utility_distributions()])
        self.offerable_outcomes = nmi.outcomes
        self.init_optimal_policy()
        self.init_query_eeus()
        self._elicitation_time += time.perf_counter() - strt_time

    def best_offer(self, state: MechanismState) -> tuple[Outcome | None, float]:
        """Returns the outcome at the top of the optimal offering policy and
        its expected utility, or `(None, reserved_value)` if that outcome's
        expected utility is below the reserved value.

        Args:
            state: The mechanism state.

        Returns:
            A `(outcome, expected_utility)` tuple.
        """
        if self.each_outcome_once:
            # todo this needs correction. When I opp from the eu_policy, all eeu_query become wrong
            if len(self.eu_policy) < 1:
                self.init_optimal_policy()
            _, outcome_index = self.eu_policy.pop()
        else:
            outcome_index = self.eu_policy[0][1]
        if self.eus[outcome_index] < self.reserved_value:
            return None, self.reserved_value
        return (
            self._nmi.outcomes[outcome_index],
            self.expect(
                self.preferences(self._nmi.outcomes[outcome_index]), state=state
            ),
        )

    def can_elicit(self) -> bool:
        """Always can elicit"""
        return True

    def before_eliciting(self):
        """Called every round before trying to elicit. Does nothing"""
        pass

    def on_opponent_model_updated(
        self, outcomes: list[Outcome], old: list[float], new: list[float]
    ) -> None:
        """Recomputes the optimal policy and query EEUs whenever the
        opponent model's acceptance probabilities change.

        Args:
            outcomes: The updated outcomes.
            old: The old acceptance probabilities.
            new: The new acceptance probabilities.
        """
        if any(o != n for o, n in zip(old, new)):
            self.init_optimal_policy()
            self.init_query_eeus()

    def update_optimal_policy(
        self, index: int, outcome: Outcome, oldu: float, newu: float
    ):
        """Updates the optimal policy after a change happens to some utility"""
        if oldu != newu:
            self.init_optimal_policy()

    def elicit_single(self, state: MechanismState):
        """Conducts a single elicitation act: asks the top continuous query
        from the EEU heap (if worth it) and updates the utility estimate,
        optimal policy and query set accordingly.

        Args:
            state: The mechanism state.

        Returns:
            `True` if an elicitation act was performed, `False` otherwise
            (ending elicitation for this round).
        """
        if self.eeu_query is not None and len(self.eeu_query) < 1:
            return False
        if not self.can_elicit():
            return False
        eeu, q = heappop(self.eeu_query)
        if q is None or -eeu <= self.current_eeu:
            return False
        if (not self.continue_eliciting_past_reserved_val) and (
            -eeu - (self.user.cost_of_asking() + self.elicitation_cost)
            < self.reserved_value
        ):
            return False
        outcome, query, _ = self.queries[q]
        if query is None:
            return False
        self.queries[q] = (None, None, None)
        oldu = self.preferences.distributions[outcome]
        if _scale(oldu) < 1e-7:
            return False
        u = self.user.ask(query)
        newu = u.answer.constraint.marginal(outcome)
        newu = self._prune_related_queries(outcome, newu, oldu)
        self.total_voi += -eeu - self.current_eeu
        outcome_index = self.indices[outcome]
        if _scale(newu) < 1e-7:
            self.preferences.distributions[outcome] = newu
        else:
            self.preferences.distributions[outcome] = newu & oldu
        eu = float(newu)
        self.eus[outcome_index] = eu
        self.update_optimal_policy(
            index=outcome_index, outcome=outcome, oldu=float(oldu), newu=eu
        )
        self._update_query_eeus(
            k=outcome_index,
            outcome=outcome,
            s=self.s,
            p=self.p,
            n=self._nmi.n_outcomes,
            eeu=self.current_eeu,
            eus=[-_[0] for _ in self.eu_policy],
        )
        self.elicitation_history.append((query, newu, state.step, self.current_eeu))
        return True

    def utility_on_rejection(self, outcome: Outcome, state: MechanismState) -> Value:
        """Not applicable to VOI elicitors: they compute the optimal
        offering policy and its EEU directly rather than modeling a
        per-outcome utility of rejection.

        Args:
            outcome: Outcome to evaluate (unused).
            state: Current mechanism state (unused).

        Raises:
            ValueError: Always raised; this method should never be called
                        on a VOI elicitor.
        """
        raise ValueError("utility_on_rejection should never be called on VOI Elicitors")

    def add_query(self, qeeu: tuple[float, int]) -> None:
        """Adds a query to the heap of queries ordered by (negative) EEU.

        Args:
            qeeu: A `(-EEU, query_index)` tuple.
        """
        heappush(self.eeu_query, qeeu)


class ApproximateVOIElicitor(OptimalVOIElicitor):
    """
    The approximate variant of `OptimalVOIElicitor` ("Approximate" in
    Mohammad & Nakadai, AAMAS 2019). For each outcome it stops searching for
    a better query threshold as soon as it finds a valid one (`prune=True`).
    The paper reports that this gives the same utility as the exact variant
    and runs faster on large outcome spaces.
    """

    def __init__(self, user: User, **kwargs) -> None:
        """Creates an `ApproximateVOIElicitor` (`prune` defaults to `True`).

        Args:
            user: The user to elicit.
            **kwargs: Passed to `OptimalVOIElicitor`.
        """
        kwargs.setdefault("prune", True)
        super().__init__(user=user, **kwargs)


OQA = OptimalQueryElicitor
"""An alias for `OptimalQueryElicitor` (the paper's acronym)."""
