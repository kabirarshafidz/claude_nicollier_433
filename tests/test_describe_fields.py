from nicollier.describe import compose_description, parse_fields, speech_fraction


def test_parse_fields_cleans_values():
    f = parse_fields('ok {"what_en": "Training", "what_fr": "Entraînement", "title": "\\"X\\"", '
                     '"producer": "none", "year": "circa 1992"}')
    assert f == {"what_en": "Training", "what_fr": "Entraînement", "title": "X", "producer": "", "year": "1992"}


def test_parse_fields_bad_json():
    assert parse_fields("no json")["title"] == ""


def test_compose_template():
    d = compose_description({"what_en": "Interview of A.", "what_fr": "Interview de A", "title": "T",
                             "producer": "P", "year": "1990"}, lang="de")
    assert d["en"] == 'Interview of A in German. "T", prod. P. 1990.'
    assert d["fr"] == 'Interview de A en allemand. "T", prod. P. 1990.'


def test_compose_without_title():
    d = compose_description({"what_en": "Countdown", "what_fr": "", "title": "", "producer": "P", "year": ""})
    assert d["en"] == "Countdown. Prod. P."
    assert d["fr"] == "Prod. P."


def test_speech_fraction():
    rows = [{"start": 0.0, "end": 5.0}, {"start": 8.0, "end": 20.0}]
    assert abs(speech_fraction(rows, 0.0, 10.0) - 0.7) < 1e-9


def test_fact_metrics():
    from nicollier.describe import title_correct, year_scores
    assert title_correct('A. "Mission X", prod. P. 1990.', "B.") is None
    assert title_correct('A. "Mission X", prod. P. 1990.', 'B. "mission x". 1990.') is True
    assert title_correct('A. "Mission X". 1990.', 'B. "Other". 1990.') is False
    assert year_scores("A. 1990.", "B. 1990.") == (True, True)
    assert year_scores("A. 1990.", "B. 1992.") == (False, False)
    assert year_scores("A.", "B.") == (None, None)


def test_producer_scores():
    from nicollier.describe import producer_scores
    assert producer_scores('A. "T", prod. TV One. 1990.', 'B. "T", prod. tv one. 1991.') == (True, True)
    assert producer_scores('A. "T", prod. TV One. 1990.', "B. 1990.") == (False, None)
    assert producer_scores("A. 1990.", 'B. "T", prod. X. 1990.') == (None, False)


def test_what_part():
    from nicollier.describe import what_part
    assert what_part('Interview of A in German. "T", prod. P. 1990.') == "Interview of A"
    assert what_part("Color bars. 1990.") == "Color bars"
    assert what_part('Générique de fin, 1991. « T », prod. P.') == "Générique de fin"
