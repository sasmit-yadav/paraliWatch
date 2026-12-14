from parali.app.explain import describe


def test_describe_fills_values():
    assert describe("ring1_3d", 12) == "12 fire(s) in the 6 neighbouring areas over 3 days"


def test_describe_handles_today_and_missing_values():
    assert describe("days_since_fire", 0) == "A fire was detected in this area today"
    assert describe("history_rate", None) == "history rate"
    assert describe("unknown_feature", 1) == "unknown feature"


def test_describe_speaks_hindi_and_punjabi():
    assert describe("fires_3d", 4, "hi") == "पिछले 3 दिनों में इस क्षेत्र में 4 आग"
    assert describe("fires_3d", 4, "pa") == "ਪਿਛਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ ਇਸ ਖੇਤਰ ਵਿੱਚ 4 ਅੱਗਾਂ"
    assert describe("fires_3d", 4, "xx") == describe("fires_3d", 4)
