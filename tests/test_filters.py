import pytest

from octanedb.filters import (
    FilterError,
    compile_document_filter,
    compile_filter,
    matches,
    parse_filter_string,
)

DOC = {
    "category": "tropical",
    "price": 5,
    "ratio": 0.5,
    "in_stock": True,
    "tags": ["sale", "new"],
    "details": {"origin": "IN", "size": {"cm": 12}},
    "dotted.name": "x",
}


@pytest.mark.parametrize(
    "spec,expected",
    [
        ({"category": "tropical"}, True),
        ({"category": "citrus"}, False),
        ({"price": {"$gte": 5, "$lt": 10}}, True),
        ({"price": {"$gt": 5}}, False),
        ({"price": {"$ne": 4}}, True),
        ({"category": {"$in": ["citrus", "tropical"]}}, True),
        ({"category": {"$nin": ["citrus", "tropical"]}}, False),
        ({"tags": "sale"}, True),  # list field matches contained value
        ({"tags": {"$contains": "new"}}, True),
        ({"tags": {"$not_contains": "old"}}, True),
        ({"tags": {"$size": 2}}, True),
        ({"details.origin": "IN"}, True),
        ({"details.size.cm": {"$gt": 10}}, True),
        ({"dotted.name": "x"}, True),
        ({"missing": {"$exists": False}}, True),
        ({"price": {"$exists": True}}, True),
        ({"category": {"$regex": "^TROP", "$options": "i"}}, True),
        ({"$or": [{"category": "citrus"}, {"price": 5}]}, True),
        ({"$and": [{"category": "tropical"}, {"price": 1}]}, False),
        ({"$nor": [{"category": "citrus"}]}, True),
        ({"$not": {"category": "citrus"}}, True),
        ({"price": {"$not": {"$gt": 10}}}, True),
        ({"category": "tropical", "price": 5}, True),  # implicit AND
        ({"in_stock": 1}, False),  # booleans are not numbers
        ({"in_stock": True}, True),
        ({"price": {"$gt": "a"}}, False),  # incomparable types never match
    ],
)
def test_dict_filters(spec, expected):
    assert matches(DOC, spec) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("category == 'tropical'", True),
        ("category = \"tropical\" and price >= 5", True),
        ("category == 'tropical' && price > 5", False),
        ("category == 'citrus' or (price < 10 and ratio == 0.5)", True),
        ("not category == 'citrus'", True),
        ("!(category == 'tropical')", False),
        ("category in ['citrus', 'tropical']", True),
        ("category not in ['citrus']", True),
        ("tags contains 'sale'", True),
        ("tags not contains 'sale'", False),
        ("details.origin == 'IN'", True),
        ("`dotted.name` == 'x'", True),
        ("missing exists", False),
        ("missing not exists", True),
        ("in_stock == true", True),
        ("category matches '^trop'", True),
        ("category == tropical", True),  # bare word values
        ("price != null", True),
    ],
)
def test_string_filters(text, expected):
    assert matches(DOC, text) is expected


def test_string_and_dict_forms_agree():
    assert parse_filter_string("a == 1 and (b > 2 or c in [1, 2])") == {
        "$and": [{"a": {"$eq": 1}}, {"$or": [{"b": {"$gt": 2}}, {"c": {"$in": [1, 2]}}]}]
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"price": {"$gtt": 5}},
        {"$xor": [{"a": 1}]},
        {"$or": []},
        {"price": {"$in": 5}},
        "price >",
        "price == 5 and",
        "(price == 5",
        "price ~ 5",
        {"category": {"$regex": "("}},
    ],
)
def test_invalid_filters_raise(bad):
    with pytest.raises(FilterError):
        compile_filter(bad)


def test_empty_filters_compile_to_none():
    assert compile_filter(None) is None
    assert compile_filter({}) is None
    assert compile_filter("  ") is None


def test_callable_filter():
    assert compile_filter(lambda md: md["price"] > 3)(DOC)


def test_document_filters():
    doc = "Mango is a sweet tropical fruit"
    assert compile_document_filter({"$contains": "sweet"})(doc)
    assert not compile_document_filter({"$not_contains": "sweet"})(doc)
    assert compile_document_filter({"$regex": r"\bfruit$"})(doc)
    assert compile_document_filter({"$or": [{"$contains": "x"}, {"$contains": "Mango"}]})(doc)
    assert compile_document_filter("tropical")(doc)
    assert not compile_document_filter({"$contains": "x"})(None)
    with pytest.raises(FilterError):
        compile_document_filter({"$bogus": "x"})


def test_query_engine_uses_new_filters():
    from octanedb.query import QueryEngine

    engine = QueryEngine()
    assert engine.evaluate_filter(DOC, {"$or": [{"category": "citrus"}, {"price": 5}]})
    assert engine.evaluate(DOC, "price == 5")
    pipeline = engine.create_aggregation_pipeline(
        [{"$match": {"price": {"$gt": 1}}}, {"$group": {"_id": {"c": "category"}, "avg": {"$avg": "price"}}}]
    )
    assert pipeline([DOC, {"category": "tropical", "price": 3}]) == [{"_id": {"c": "tropical"}, "avg": 4.0}]
