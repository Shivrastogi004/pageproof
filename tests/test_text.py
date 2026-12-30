from pageproof.text import numbers, sentences, tokens


def test_abbreviations_do_not_end_a_sentence():
    assert sentences("As shown (see Sec. 2.1), attacks work, e.g. Poisoning. They spread.") == ["As shown (see Sec. 2.1), attacks work, e.g. Poisoning.", "They spread."]


def test_bullets_split():
    assert sentences("Six functions. • PROTECT: safeguards • DETECT: find") == ["Six functions.", "PROTECT: safeguards", "DETECT: find"]


def test_number_words_equal_digits_and_references_are_ignored():
    assert numbers("There are six functions [12, 14].") == numbers("There are 6 functions.") == {"6"}
    assert numbers("No one knows.") == set()


def test_stemming_joins_word_forms():
    assert tokens("risks") == tokens("risk") and tokens("poisoning") == tokens("poison")
