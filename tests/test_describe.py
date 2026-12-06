from nicollier.describe import language_mentioned, parse_json_answer, quoted_titles, segment_transcript, title_found


def test_parse_json_answer():
    assert parse_json_answer('sure: {"en": "A b.", "fr": "C d."} done') == {"en": "A b.", "fr": "C d."}
    assert parse_json_answer("plain text") == {"en": "plain text", "fr": ""}


def test_titles_and_languages():
    ref = 'Interview with prof. X in German. "SOME TITLE / PART 2", prod. TV. 1992.'
    assert quoted_titles(ref) == ["SOME TITLE / PART 2"]
    assert title_found(ref, 'Interview. "Some title - part 2", prod. TV.')
    assert not title_found(ref, "Interview with someone.")
    assert title_found("No title here.", "x") is None
    assert language_mentioned(ref, "Someone speaks in german.")
    assert not language_mentioned(ref, "Someone speaks in French.")
    assert language_mentioned("Generic.", "anything") is None


def test_segment_transcript():
    rows = [
        {"start": 0, "end": 10, "text": "bonjour à tous", "lang": "fr"},
        {"start": 12, "end": 40, "text": "guten Tag", "lang": "de"},
        {"start": 50, "end": 60, "text": "outside", "lang": "en"},
    ]
    text, lang = segment_transcript(rows, 5, 45)
    assert text == "bonjour à tous guten Tag" and lang == "de"
