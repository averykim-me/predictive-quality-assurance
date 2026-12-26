def test_mapping_is_one_to_one(data):
    m = data["feature_map"]
    for c in m.columns:
        assert m[c].is_unique, c


def test_mapping_covers_qa_and_voc(data):
    m = data["feature_map"]
    assert set(data["tc"].feature) == set(m.qa_feature)
    assert set(data["issues"].true_feature) <= set(m.qa_feature)
    assert set(data["voc"].cs_category) <= set(m.cs_category)


def test_cs_category_maps_back_to_true_feature(data):
    v = data["voc"]
    back = v.cs_category.map(data["feature_map"].set_index("cs_category").qa_feature)
    assert (back == v.true_feature).all()
