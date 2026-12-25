from malleable.world import build_world


def test_splits_are_disjoint(cfg):
    w = build_world(cfg)
    names = [set(w.splits[s]) for s in ("pretrain", "meta", "eval")]
    assert not names[0] & names[1] and not names[0] & names[2] and not names[1] & names[2]


def test_world_is_deterministic(cfg):
    assert build_world(cfg).people == build_world(cfg).people


def test_every_city_has_a_country(cfg):
    w = build_world(cfg)
    assert all(p["lives_in"] in w.city_country for p in w.people.values())


def test_two_facts_per_person(cfg):
    w = build_world(cfg)
    assert len(w.facts("eval")) == 2 * cfg.n_eval_people
