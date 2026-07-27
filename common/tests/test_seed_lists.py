from atlas_commons import BASE_SEEDS, PHASE1_SEEDS, seed_list


def test_base_seeds_match_exp1_convention():
    assert BASE_SEEDS == [42, 123, 456, 789, 1337, 2026, 7, 99, 314, 1618]


def test_phase1_seeds_have_length_30_and_no_duplicates():
    assert len(PHASE1_SEEDS) == 30
    assert len(set(PHASE1_SEEDS)) == 30


def test_seed_list_is_prefix_deterministic():
    a = seed_list(10)
    b = seed_list(20)
    assert a == b[:10]


def test_seed_list_extends_beyond_30_deterministically():
    a = seed_list(35)
    b = seed_list(35)
    assert a == b
    assert a[:30] == PHASE1_SEEDS
    assert len(set(a)) == 35
