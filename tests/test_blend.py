"""observatory.blend: lead-dependent weights, combination and (de)serialisation (offline)."""
import json

import numpy as np
import pandas as pd
import pytest

from observatory.blend import EDGES, Blend

NB = len(EDGES) - 1
LEADS = np.r_[0.0, 0.1, 0.25, 0.4, 0.5, 0.9, 1.0, 1.7, 2.0, 2.5, 3.5, 4.5, 5.0, 7.0]


def errors(variants, n_per_bin=40, seed=0):
    """Wide error table: SGP4 and each variant with independent errors that depend on lead."""
    rng = np.random.default_rng(seed)
    lead = np.concatenate([rng.uniform(a, b, n_per_bin) for a, b in zip(EDGES[:-1], EDGES[1:])])
    W = pd.DataFrame(dict(lead_days=lead))
    for k, v in enumerate(["sgp4", *variants]):
        for c in "RTN":
            W[f"d{c}_{v}"] = rng.normal(0, 1 + 0.3 * k, len(lead))
    return W


def check_weights(b):
    A = np.asarray(b.weights, float)
    assert A.shape == (NB, len(b.variants))
    assert (A >= 0).all() and (A <= 1).all()
    assert (A.sum(axis=1) <= 1 + 1e-9).all()          # so SGP4's weight 1 - sum is in [0, 1] too


# ------------------------------------------------------------------ weights

@pytest.mark.parametrize("variants", [("a",), ("a", "b"), ("a", "b", "c")])
def test_fitted_weights_are_valid(variants):
    check_weights(Blend.fit(errors(variants), variants, step=0.25))


@pytest.mark.parametrize("variants", [("a",), ("a", "b"), ("a", "b", "c")])
def test_fallback_weights_for_empty_bins_are_valid(variants):
    W = errors(variants)
    check_weights(Blend.fit(W[W.lead_days < 1], variants, step=0.25))


@pytest.mark.parametrize("variants", [("a",), ("a", "b"), ("a", "b", "c")])
def test_default_weights_are_valid(variants):
    check_weights(Blend(variants=variants))


def test_w_picks_the_bin_of_each_lead_and_clips_outside():
    b = Blend([[k / 10] for k in range(NB)])
    mid = [(x + y) / 2 for x, y in zip(EDGES[:-1], EDGES[1:])]
    assert np.allclose(b.w(mid)[:, 0], np.arange(NB) / 10)
    assert np.allclose(b.w(EDGES[:-1])[:, 0], np.arange(NB) / 10)              # left edge belongs to the bin
    assert np.allclose(b.w([-1.0, 30.0])[:, 0], [0.0, (NB - 1) / 10])
    assert b.w(0.1).shape == (1,) and b.w(mid).shape == (NB, 1)


def test_fit_finds_the_member_that_is_exact():
    W = errors(("a", "b"))
    early = W.lead_days < 2
    for c in "RTN":
        W.loc[early, f"d{c}_a"] = 0.0                                          # a perfect before day 2
        W.loc[~early, f"d{c}_sgp4"] = 0.0                                      # SGP4 perfect after
    b = Blend.fit(W, ("a", "b"))
    assert np.allclose(b.w([0.1, 1.7]), [[1, 0], [1, 0]])
    assert np.allclose(b.w([2.5, 6.0]), 0)


def test_fit_from_long_table_matches_wide():
    W = errors(("a",), n_per_bin=8)
    parts = []
    for v in ("sgp4", "a"):
        d = W[["lead_days"]].copy()
        for c in "RTN":
            d["d" + c] = W[f"d{c}_{v}"]
        parts.append(d.assign(variant=v, sat="s", epoch_jd=np.arange(len(W)), window="w", kind="quiet"))
    assert Blend.fit(pd.concat(parts), "a").weights == Blend.fit(W, "a").weights


# ------------------------------------------------------------------ combine

def test_combine_one_variant_single_position():
    b = Blend([0.25] * NB)
    got = b.combine(np.array([4.0, 8.0, 0.0]), np.array([0.0, 4.0, 4.0]), 1.2)
    assert np.allclose(got, [1.0, 5.0, 3.0])


def test_combine_array_and_one_element_list_agree():
    rng = np.random.default_rng(1)
    b, p, s = Blend([[k / 10] for k in range(NB)]), rng.normal(size=(len(LEADS), 3)), rng.normal(size=(len(LEADS), 3))
    assert np.allclose(b.combine(p, s, LEADS), b.combine([p], s, LEADS))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_combine_matches_explicit_formula(n):
    rng = np.random.default_rng(n)
    A = rng.dirichlet(np.ones(n + 1), NB)[:, :n]
    b = Blend(A.tolist(), [f"v{k}" for k in range(n)])
    P, s = rng.normal(size=(n, len(LEADS), 3)), rng.normal(size=(len(LEADS), 3))
    got = b.combine(list(P), s, LEADS)
    for q, lead in enumerate(LEADS):
        w = A[min(np.searchsorted(EDGES, lead, side="right") - 1, NB - 1)]
        assert np.allclose(got[q], sum(w[k] * P[k, q] for k in range(n)) + (1 - w.sum()) * s[q])
        assert np.allclose(b.combine(list(P[:, q]), s[q], lead), got[q])       # one time at once = batch


@pytest.mark.parametrize("n", [1, 2, 3])
def test_combine_of_identical_members_is_that_member(n):
    r = np.random.default_rng(0).normal(size=(len(LEADS), 3)) * 7000
    b = Blend([[0.9 / n] * n] * NB, [f"v{k}" for k in range(n)])
    assert np.allclose(b.combine([r] * n, r, LEADS), r)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_default_blend_stays_between_its_members(n):
    b = Blend(variants=[f"v{k}" for k in range(n)])
    got = b.combine([np.ones(3)] * n, np.zeros(3), 1.0)                       # members at 1, SGP4 at 0
    assert (got >= 0).all() and (got <= 1 + 1e-12).all()


# ------------------------------------------------------------------ JSON

@pytest.mark.parametrize("variants", [("a",), ("a", "b"), ("a", "b", "c")])
def test_json_round_trip(variants):
    b = Blend.fit(errors(variants), variants, step=0.25)
    c = Blend.from_json(b.to_json())
    assert c.variants == b.variants and c.weights == b.weights
    assert np.array_equal(c.w(LEADS), b.w(LEADS))
    assert json.loads(c.to_json()) == json.loads(b.to_json())


def test_old_single_variant_file():
    w = [k / 10 for k in range(NB)]
    b = Blend.from_json(json.dumps(dict(edges=EDGES, weights=w, variant="pred_fcst")))
    assert b.variants == ["pred_fcst"] and b.variant == "pred_fcst"
    assert b.weights == [[x] for x in w]
    assert np.allclose(b.combine(np.ones(3), np.zeros(3), 2.5), w[5])


def test_old_file_without_variant_defaults_to_pred_ml():
    assert Blend.from_json(json.dumps(dict(edges=EDGES, weights=[0.3] * NB))).variants == ["pred_ml"]


def test_file_with_other_edges_is_not_read_with_the_current_edges():
    s = json.dumps(dict(edges=[0, 1, 7.01], weights=[[0.9], [0.1]], variants=["a"]))
    try:
        b = Blend.from_json(s)
    except ValueError:
        return                                                                 # refusing the file is fine
    assert np.allclose(b.w([0.5, 3.0])[:, 0], [0.9, 0.1])
