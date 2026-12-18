import pytest

from easyagent.answer import NOT_FOUND, extract_response, normalize_answer


def test_extract_simple():
    assert extract_response("reasoning... <response>4.46</response>") == "4.46"


def test_extract_takes_last():
    assert extract_response("<response>1</response> more text <response>2</response>") == "2"


def test_extract_strips_whitespace():
    assert extract_response("<response>  42  </response>") == "42"


def test_extract_multiline():
    assert extract_response("<response>SELECT\n1</response>") == "SELECT\n1"


def test_extract_missing():
    assert extract_response("no envelope at all") == NOT_FOUND
    assert extract_response(None) == NOT_FOUND
    assert extract_response("") == NOT_FOUND


def test_extract_empty_envelope_counts_as_missing():
    assert extract_response("<response></response>") == NOT_FOUND
    assert extract_response("<response>   </response>") == NOT_FOUND


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4.46", "4.46"),
        ("2.0", "2.0"),
        ("2", "2.0"),
        ("1,614.72", "1614.72"),
        ("  42 ", "42.0"),
        ("42%", "42.0"),
        ('"11614.72"', "11614.72"),
        ("Alice", "alice"),
        ("42.00", "42.0"),
    ],
)
def test_normalize_answer(raw, expected):
    assert normalize_answer(raw) == expected


def test_normalize_numeric_cross_match():
    assert normalize_answer("2") == normalize_answer("2.0")
    assert normalize_answer("1,614.72") == normalize_answer("1614.7200")
