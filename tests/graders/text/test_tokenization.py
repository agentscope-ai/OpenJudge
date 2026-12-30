# -*- coding: utf-8 -*-
"""Unit tests for word tokenization in scripts other than Chinese and ASCII."""

import jieba
import pytest

from openjudge.graders.text._utils.compute import (
    compute_f1_score,
    compute_jaccard_similarity,
)
from openjudge.graders.text._utils.string_match_compute import compute_word_overlap
from openjudge.graders.text._utils.tokenization import (
    get_word_count,
    ngram_tokenize,
    smart_tokenize,
    word_tokenize,
)


@pytest.mark.unit
class TestWordsInOtherScripts:
    """Words from scripts that use spaces must not be cut into letters."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Le café est très bon.", ["Le", "café", "est", "très", "bon"]),
            ("Москва - столица России!", ["Москва", "столица", "России"]),
            ("Η Αθήνα είναι πόλη;", ["Η", "Αθήνα", "είναι", "πόλη"]),
            ("ما هي عاصمة العراق؟", ["ما", "هي", "عاصمة", "العراق"]),
            ("ירושלים היא עיר", ["ירושלים", "היא", "עיר"]),
            ("서울은 한국의 수도입니다.", ["서울은", "한국의", "수도입니다"]),
        ],
        ids=["french", "russian", "greek", "arabic", "hebrew", "korean"],
    )
    def test_words_stay_whole(self, text, expected):
        assert word_tokenize(text) == expected
        assert get_word_count(text) == len(expected)

    @pytest.mark.parametrize("mode", ["accurate", "search", "all"])
    def test_every_mode_keeps_words_whole(self, mode):
        assert word_tokenize("Привет мир", mode=mode) == ["Привет", "мир"]

    def test_combining_marks_stay_in_the_word(self):
        # Hindi vowel signs, Arabic short vowels, a decomposed accent
        for word in ["हिन्दी", "مَدْرَسَة", "cafe\u0301"]:
            assert word_tokenize(f"{word} {word}") == [word, word]

    def test_zero_width_non_joiner_stays_inside_the_word(self):
        assert word_tokenize("می\u200cخواهم بروم\u200c") == ["می\u200cخواهم", "بروم"]

    def test_non_ascii_digits_stay_together(self):
        assert word_tokenize("عام ٢٠٢٤") == ["عام", "٢٠٢٤"]

    def test_punctuation_is_kept_unless_removed(self):
        assert smart_tokenize("أين، متى؟") == ["أين", "،", "متى", "؟"]
        assert word_tokenize("«أين»، متى؟") == ["أين", "متى"]

    def test_word_ngrams(self):
        assert ngram_tokenize("я люблю чай", n=2) == ["я люблю", "люблю чай"]


@pytest.mark.unit
class TestJiebaTextIsUnchanged:
    """Text that jieba segments must come out as jieba returns it."""

    @pytest.mark.parametrize(
        "text",
        [
            "机器学习是人工智能的重要分支。",
            "我用iPhone 15拍照，价格是5,999.00元！",
            "ＡＢＣ１２３公司",
            "It's 3.14, or 50% of well-known C++ & C#",
            "今日は東京へ行きます。",
            "สวัสดีครับ",
        ],
        ids=["chinese", "chinese_english", "fullwidth", "english", "japanese", "thai"],
    )
    def test_same_tokens_as_jieba(self, text):
        assert smart_tokenize(text) == [tok for tok in jieba.cut(text) if tok.strip()]

    def test_chinese_next_to_other_scripts(self):
        chinese = "机器学习很重要"
        expected = [*jieba.cut(chinese), "café", *jieba.cut(chinese), "Москва"]
        assert smart_tokenize(f"{chinese}café{chinese} Москва") == expected


@pytest.mark.unit
class TestScoresInOtherScripts:
    """Different words that share letters must not count as a match."""

    @pytest.mark.parametrize(
        ("reference", "response"),
        [("بغداد", "دمشق"), ("القاهرة", "الرباط"), ("Москва", "Самара"), ("서울", "울산")],
    )
    def test_different_words_score_zero(self, reference, response):
        assert compute_f1_score(reference, response)[0] == 0.0
        assert compute_jaccard_similarity(reference, response)[0] == 0.0
        assert compute_word_overlap(reference, response)[0] == 0.0

    def test_partial_match_counts_words(self):
        score, details = compute_f1_score("столица России Москва", "столица Франции Париж")
        assert details["common_tokens"] == 1
        assert score == pytest.approx(1 / 3)
