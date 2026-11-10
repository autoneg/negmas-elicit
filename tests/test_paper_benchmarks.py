"""Tests for the benchmark elicitors from Baarslag & Gerding (IJCAI 2015) and
Baarslag & Kaisers (AAMAS 2017)."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from negmas.sao import AspirationNegotiator, SAOMechanism

import negmas_elicit as ne
from negmas_elicit import SAOElicitingMechanism, weitzman_index_uniform


def _mechanism(elicitor_type, seed=0, n_outcomes=10, cost=0.02, **kw):
    random.seed(seed)
    np.random.seed(seed)
    cfg = SAOElicitingMechanism.generate_config(
        cost=cost,
        n_outcomes=n_outcomes,
        n_steps=kw.pop("n_steps", 100),
        conflict=kw.pop("conflict", 1.0),
        own_utility_uncertainty=kw.pop("uncertainty", 0.3),
        opponent_type=kw.pop("opponent_type", "limited_outcomes"),
        **kw,
    )
    m = SAOElicitingMechanism(**cfg, elicitor_type=elicitor_type)
    return m, cfg


def _elicitor(m):
    return next(n for n in m.negotiators if isinstance(n, ne.BaseElicitor))


@pytest.mark.parametrize(
    "elicitor_type,cls",
    [
        ("random", ne.RandomElicitor),
        ("random_index", ne.RandomIndexElicitor),
        ("expected_value", ne.ExpectedValueElicitor),
        ("expected_value_incoming", ne.ExpectedValueIncomingElicitor),
        ("perfect_foresight", ne.PerfectForesightElicitor),
        ("entropy", ne.EntropyQueryElicitor),
        ("no_questions", ne.NoQuestionsElicitor),
        ("perfect_model", ne.PerfectModelElicitor),
        ("voi", ne.OptimalQueryElicitor),
        ("voi_fast", ne.FastVOIElicitor),
        ("voi_optimal", ne.OptimalVOIElicitor),
        ("voi_approximate", ne.ApproximateVOIElicitor),
        ("random_query", ne.RandomQueryElicitor),
    ],
)
def test_type_strings_map_to_classes(elicitor_type, cls):
    m, _ = _mechanism(elicitor_type)
    el = _elicitor(m)
    assert type(el) is cls
    m.run()


def test_optimal_and_approximate_voi_prune_defaults():
    m, _ = _mechanism("voi_optimal")
    assert _elicitor(m).prune is False
    m, _ = _mechanism("voi_approximate")
    assert _elicitor(m).prune is True


# --------------------------------------------------------------------------- #
# Baarslag & Gerding (IJCAI 2015)                                             #
# --------------------------------------------------------------------------- #
def test_expected_value_index_matches_weitzman_for_high_cost():
    """The paper: Pandora's index reduces to E(x^v) - c for large cost."""
    m, _ = _mechanism("expected_value", cost=0.5)
    el = _elicitor(m)
    el.user_model_in_index = False
    for i, o in enumerate(m.outcomes):
        u = el.preferences.distributions[o]
        loc, scale = float(u.loc), float(u.scale)
        z = weitzman_index_uniform(loc, scale, cost=0.5)
        if z <= loc:  # the closed-form "expected value minus cost" branch
            assert el._ev_index(i, u) == pytest.approx(z)


@pytest.mark.parametrize("seed", range(5))
def test_random_elicits_at_most_one_outcome_per_round(seed):
    m, _ = _mechanism("random", seed=seed, cost=0.001)
    m.run()
    steps = [step for _, _, step in _elicitor(m).elicitation_history]
    assert len(steps) == len(set(steps))


@pytest.mark.parametrize(
    "elicitor_type", ["pandora", "expected_value", "expected_value_incoming", "random"]
)
@pytest.mark.parametrize("seed", range(5))
def test_no_outcome_is_deep_elicited_twice(elicitor_type, seed):
    # zero cost with few outcomes forces the elicitors to exhaust the
    # unknowns list, which used to trigger a full re-elicitation.
    m, _ = _mechanism(elicitor_type, seed=seed, n_outcomes=4, cost=0.0)
    m.run()
    counts = Counter(h[0] for h in _elicitor(m).elicitation_history)
    assert all(c == 1 for c in counts.values()), counts


@pytest.mark.parametrize("elicitor_type", ["pandora", "expected_value", "fast"])
def test_exhausted_unknowns_stay_empty_after_opponent_model_update(elicitor_type):
    """`z_index` used to return None for an empty unknown list. The next
    `can_elicit()` then rebuilt the heap with every outcome, so known outcomes
    were elicited again."""
    m, _ = _mechanism(elicitor_type)
    el = _elicitor(m)
    el.unknown = []
    o = m.outcomes[0]
    el.on_opponent_model_updated([o], old=[0.1], new=[0.9])
    assert el.unknown == []
    assert not el.can_elicit()


@pytest.mark.parametrize("seed", range(5))
def test_expected_value_incoming_makes_every_received_offer_offerable(seed):
    m, _ = _mechanism(
        "expected_value_incoming", seed=seed, cost=0.05, opponent_type="aspiration"
    )
    el = _elicitor(m)
    m.run()
    received = [offer for _, nid, offer in m.extended_trace if nid != el.id]
    assert received, "the opponent made no offers, so the test checks nothing"
    for offer in received:
        assert offer in el.offerable_outcomes


def test_perfect_foresight_uses_true_acceptance_probabilities():
    m, cfg = _mechanism("perfect_foresight")
    el = _elicitor(m)
    assert isinstance(el.opponent_model, ne.OracleAcceptanceModel)
    expected = [cfg["opp_utility"](o) for o in m.outcomes]
    assert np.allclose(el.opponent_model.acceptance_probabilities(), expected)


def test_oracle_probe_does_not_change_a_deterministic_opponent():
    """Probing `respond` on an aspiration opponent must not alter its trace."""

    def run(probe: bool):
        outcomes = [(i,) for i in range(10)]
        mech = SAOMechanism(outcomes=outcomes, n_steps=20)
        from negmas.preferences import MappingUtilityFunction

        u1 = MappingUtilityFunction(
            dict(zip(outcomes, np.linspace(0, 1, 10))),
            reserved_value=0.0,
            outcome_space=mech.outcome_space,
        )
        u2 = MappingUtilityFunction(
            dict(zip(outcomes, np.linspace(1, 0, 10))),
            reserved_value=0.0,
            outcome_space=mech.outcome_space,
        )
        a, b = AspirationNegotiator(name="a"), AspirationNegotiator(name="b")
        assert mech.add(a, preferences=u1) is not None
        assert mech.add(b, preferences=u2) is not None
        assert b.nmi is not None
        oracle = ne.OracleAcceptanceModel(outcomes=outcomes, opponent=b)
        probes = []
        while not mech.state.ended:
            if probe:
                probes.append(oracle.acceptance_probabilities().tolist())
            mech.step()
        # ids are random uuids; compare the (step, offer) sequence
        return [(t[0], t[2]) for t in mech.extended_trace], probes

    plain, _ = run(False)
    probed, probes = run(True)
    assert plain == probed
    assert any(any(p > 0 for p in row) for row in probes)


# --------------------------------------------------------------------------- #
# Baarslag & Kaisers (AAMAS 2017)                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [0, 1, 3, 7])
@pytest.mark.parametrize("seed", range(3))
def test_entropy_asks_at_most_k_queries_and_pays_exactly_for_them(k, seed):
    cost = 0.01
    m, _ = _mechanism(f"entropy{k}", seed=seed, cost=cost)
    el = _elicitor(m)
    assert el.n_queries == k
    m.run()
    assert el.n_queries_asked <= k
    assert el.elicitation_cost == pytest.approx(el.n_queries_asked * cost)


def test_entropy_query_selection_halves_the_posterior():
    m, _ = _mechanism("entropy", cost=0.0)
    el = _elicitor(m)
    qi = el._best_entropy_query()
    outcome = el.queries[qi][0]
    u = el.preferences.distributions[outcome]
    c = el._cutoff_of_query[qi]
    p_yes = (u.loc + u.scale - c) / u.scale
    # no informative query is closer to 1/2
    for j, (o, _q, _) in enumerate(el.queries):
        uj = el.preferences.distributions[o]
        cj = el._cutoff_of_query[j]
        if uj.loc < cj < uj.loc + uj.scale:
            assert abs(p_yes - 0.5) <= abs((uj.loc + uj.scale - cj) / uj.scale - 0.5)


def test_entropy_with_zero_queries_matches_no_questions():
    # build and run one at a time: both runs draw from the global RNG
    a, _ = _mechanism("entropy0", seed=4)
    a.run()
    b, _ = _mechanism("no_questions", seed=4)
    b.run()
    assert a.agreement == b.agreement
    assert _elicitor(a).elicitation_cost == _elicitor(b).elicitation_cost == 0.0


def test_perfect_model_knows_the_true_utilities_and_never_asks():
    m, cfg = _mechanism("perfect_model")
    el = _elicitor(m)
    assert np.allclose(el.eus, cfg["true_utilities"])
    m.run()
    assert el.elicitation_cost == 0.0


def test_perfect_foresight_finds_its_opponent_without_being_told():
    m, cfg = _mechanism("pandora")  # build a scenario, then swap the elicitor
    user, strategy = _elicitor(m).user, _elicitor(m).strategy
    neg = SAOMechanism(outcomes=m.outcomes, n_steps=20)
    cfg["opp_utility"].outcome_space = neg.outcome_space
    cfg["priors"].outcome_space = neg.outcome_space
    opponent = AspirationNegotiator(name="opp")
    neg.add(opponent, preferences=cfg["opp_utility"])
    el = ne.PerfectForesightElicitor(strategy=strategy, user=user)
    neg.add(el, preferences=cfg["priors"])
    assert el.opponent_model.opponent is opponent
    neg.run()


@pytest.mark.parametrize("seed", range(3))
def test_entropy_answers_narrow_beliefs_around_the_true_utility(seed):
    m, cfg = _mechanism("entropy5", seed=seed, cost=0.0)
    el = _elicitor(m)
    prior = {o: el.preferences.distributions[o] for o in m.outcomes}
    m.run()
    asked = {h[0].answers[0].outcomes[0] for h in el.elicitation_history}
    for o in asked:
        u = el.preferences.distributions[o]
        true_u = cfg["true_utilities"][m.outcomes.index(o)]
        lo, hi = float(u.loc), float(u.loc + u.scale)
        assert lo - 1e-9 <= true_u <= hi + 1e-9
        assert u.scale < prior[o].scale


def test_random_index_keeps_its_random_order_after_opponent_updates():
    """Opponent-model updates used to replace the random indices with Weitzman
    indices and drop the `None` (break-off) entry."""
    m, _ = _mechanism("random_index")
    el = _elicitor(m)
    before = sorted(el.unknown, key=lambda x: (x[1] is None, x[1] or 0))
    el.on_opponent_model_updated(list(m.outcomes[:3]), old=[0.1] * 3, new=[0.9] * 3)
    after = sorted(el.unknown, key=lambda x: (x[1] is None, x[1] or 0))
    assert after == before
    assert any(i is None for _, i in el.unknown)


# --------------------------------------------------------------------------- #
# Mohammad & Nakadai (AAMAS 2019)                                             #
# --------------------------------------------------------------------------- #
def test_random_query_asks_at_most_one_question_per_round():
    total = 0
    for seed in range(10):
        total += _check_random_query_session(seed)
    # sessions that end before the elicitor proposes ask nothing
    assert total > 0


def _check_random_query_session(seed) -> int:
    cost = 0.001
    m, cfg = _mechanism(
        "random_query", seed=seed, cost=cost, opponent_type="aspiration"
    )
    el = _elicitor(m)
    prior = {o: el.preferences.distributions[o] for o in m.outcomes}
    m.run()
    steps = [h[2] for h in el.elicitation_history]
    assert len(steps) == len(set(steps))
    assert el.elicitation_cost == pytest.approx(el.n_queries_asked * cost)
    for h in el.elicitation_history:
        o = h[0].answers[0].outcomes[0]
        u = el.preferences.distributions[o]
        true_u = cfg["true_utilities"][m.outcomes.index(o)]
        lo, hi = float(u.loc), float(u.loc + u.scale)
        assert lo - 1e-9 <= true_u <= hi + 1e-9
        assert u.scale <= prior[o].scale
    return el.n_queries_asked


def test_random_query_stops_when_every_belief_is_resolved():
    m, _ = _mechanism("random_query", cost=0.0)
    el = _elicitor(m)
    for o in m.outcomes:
        el.preferences.distributions[o] = float(el.user.ufun(o))
    assert el.elicit_single(m.state) is False
