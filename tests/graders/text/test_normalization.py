# -*- coding: utf-8 -*-
"""Unit tests for text normalization utilities."""

import pytest

from openjudge.graders.text._utils.normalization import (
    normalize_emails,
    normalize_text,
    normalize_text_advanced,
    normalize_urls,
)


@pytest.mark.unit
class TestNormalizeText:
    """Tests for basic text normalization."""

    def test_case_sensitive_preserves_capitalized_articles(self) -> None:
        """case_sensitive=True must not strip capitalized articles such as 'The' or 'A'."""
        assert normalize_text("The Apple and A Cat", case_sensitive=True) == "The Apple and A Cat"
        assert normalize_text("An Example", case_sensitive=True) == "An Example"

    def test_lowercase_false_preserves_capitalized_articles(self) -> None:
        """lowercase=False without case folding must not strip capitalized articles."""
        assert normalize_text("The Apple", lowercase=False) == "The Apple"

    def test_default_removes_articles_case_insensitively(self) -> None:
        """Default behavior still lowercases and removes English articles."""
        assert normalize_text("The quick brown fox!") == "quick brown fox"
        assert normalize_text("A cat and an apple") == "cat and apple"


@pytest.mark.unit
class TestNormalizeTextAdvanced:
    """Tests for multilingual advanced text normalization."""

    def test_preserves_japanese_voiced_and_semi_voiced_kana(self) -> None:
        """remove_accents=True must preserve Japanese dakuten and handakuten marks."""
        assert normalize_text_advanced("がっこう ばか パンダ") == "がっこう ばか パンダ"
        assert normalize_text_advanced("がっこう", normalize_unicode=False) == "がっこう"
        # Decomposed kana + combining voiced/semi-voiced sound marks must also be preserved.
        assert normalize_text_advanced("か\u3099", normalize_unicode=False) == "が"
        assert normalize_text_advanced("は\u309a", normalize_unicode=False) == "ぱ"

    def test_preserves_korean_hangul_syllables(self) -> None:
        """remove_accents=True must keep precomposed Hangul syllables intact."""
        assert normalize_text_advanced("한글 테스트") == "한글 테스트"
        assert normalize_text_advanced("한글 테스트", normalize_unicode=False) == "한글 테스트"

    def test_remove_accents_without_unicode_normalization_keeps_compat_chars(self) -> None:
        """When normalize_unicode=False, remove_accents must not apply NFKD compatibility folding."""
        assert normalize_text_advanced("ﬁle ²", normalize_unicode=False, remove_accents=True) == "ﬁle ²"
        assert normalize_text_advanced("Café ﬁle ²", normalize_unicode=False, remove_accents=True) == "cafe ﬁle ²"

    def test_latin_accents_still_removed(self) -> None:
        """Latin diacritics are still stripped when remove_accents=True."""
        assert normalize_text_advanced("Café résumé naïve", remove_accents=True) == "cafe resume naive"
        assert normalize_text_advanced("Café résumé", normalize_unicode=False, remove_accents=True) == "cafe resume"


@pytest.mark.unit
class TestNormalizeUrlsAndEmails:
    """Tests for URL and email placeholder normalization."""

    def test_urls_do_not_swallow_angle_brackets_or_backslash(self) -> None:
        """URL matching must not consume delimiters like '>' or '\\' outside the URL."""
        assert normalize_urls("Visit <https://example.com> now") == "Visit < URL > now"
        assert normalize_urls("Check https://example.com\\path") == "Check  URL \\path"

    def test_urls_match_tilde_and_fragment(self) -> None:
        """URL matching must include RFC 3986 '~' and '#' characters."""
        assert normalize_urls("See https://example.com/~user/guide#intro for details") == "See  URL  for details"

    def test_emails_reject_pipe_character_in_tld(self) -> None:
        """TLD matching must not treat '|' inside [A-Z|a-z] as a valid letter."""
        assert normalize_emails("Pattern user@example.c|m should stay") == "Pattern user@example.c|m should stay"
        assert normalize_emails("Contact user@example.com today") == "Contact  EMAIL  today"
