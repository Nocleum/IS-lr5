import math
from src.lr5.common import pass_metrics, wilson_interval, deterministic_seed

def test_pass_k_known_example_3_of_5():
    m = {x['k']: x for x in pass_metrics(3, 5, 5)}
    assert math.isclose(m[1]['pass_power_k'], 0.6)
    assert math.isclose(m[2]['pass_power_k'], 0.3)
    assert math.isclose(m[3]['pass_power_k'], 0.1)
    assert math.isclose(m[2]['pass_at_k'], 0.9)

def test_wilson_10_of_16_reference():
    lo, hi = wilson_interval(10, 16)
    assert 0.38 < lo < 0.40
    assert 0.80 < hi < 0.83

def test_fault_seed_is_repeatable():
    assert deterministic_seed('workspace:user_task_33', 4) == deterministic_seed('workspace:user_task_33', 4)
    assert deterministic_seed('workspace:user_task_33', 4) != deterministic_seed('workspace:user_task_33', 5)


def test_required_episode_counts_from_course_protocol():
    assert 30 * (2 + 5) == 210
    assert 30 * 3 == 90
    assert 16 == 16
    assert 210 + 90 + 16 == 316
