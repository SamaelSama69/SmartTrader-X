#!/usr/bin/env python
"""
ISOLATED TEST SUITE: Sentiment Module
======================================
Tests the Fin-VADER sentiment module in complete isolation.
No external dependencies (no network, no database, no other modules).
Run: python -m pytest tests_isolated/test_sentiment_isolated.py -v
"""

import sys
import time
sys.path.insert(0, 'Z:\\Sham_5\\SmartTrader-X')

from recommender.ranking.news.sentiment import (
    analyze_sentiment,
    analyze_batch,
    classify,
    finance_lexicon,
    preprocess_financial_text,
    _get_analyzer,
)


class TestSentimentCore:
    """Core sentiment analysis functionality."""
    
    def test_analyzer_creation(self):
        """Verify analyzer is created with custom lexicon."""
        analyzer = _get_analyzer()
        # Check custom lexicon merged
        assert 'beat' in analyzer.lexicon
        assert 'downgrade' in analyzer.lexicon
        assert analyzer.lexicon['downgrade'] == -3.0
        assert analyzer.lexicon['downgraded'] == -3.0
        assert 'plummet' in analyzer.lexicon
        assert 'plummets' in analyzer.lexicon
        assert 'layoff' in analyzer.lexicon
        assert 'layoffs' in analyzer.lexicon
    
    def test_classify_thresholds(self):
        """Verify classification boundaries."""
        assert classify(0.16) == 'positive'
        assert classify(0.15) == 'neutral'
        assert classify(0.0) == 'neutral'
        assert classify(-0.15) == 'neutral'
        assert classify(-0.16) == 'negative'
        assert classify(1.0) == 'positive'
        assert classify(-1.0) == 'negative'


class TestPositivePhrases:
    """Test clearly positive financial phrases."""
    
    @staticmethod
    def get_cases():
        return [
            ('Company beats earnings expectations', 'positive'),
            ('Surge in revenue after strong performance', 'positive'),
            ('Profit soars past forecasts', 'positive'),
            ('Company posts record quarterly earnings', 'positive'),
            ('Share price rebounds strongly', 'positive'),
            ('Market rallies on bullish sentiment', 'positive'),
            ('Stock jumps on upgrade', 'positive'),
            ('Shares gain on dividend announcement', 'positive'),
            ('Company announces buyback program', 'positive'),
            ('Strong growth outlook', 'positive'),
            ('Outperforms sector peers', 'positive'),
        ]
    
    def test_all_positive(self):
        for text, expected in self.get_cases():
            score = analyze_sentiment(text)
            cls = classify(score)
            assert cls == expected, f"FAIL: {text!r} -> {cls} (score={score:.3f})"


class TestNegativePhrases:
    """Test clearly negative financial phrases."""
    
    @staticmethod
    def get_cases():
        return [
            ('Stock plunges on downgrade', 'negative'),
            ('Losses mount as bear market continues', 'negative'),
            ('Quarterly loss widens', 'negative'),
            ('Management resigns unexpectedly', 'negative'),
            ('Sector under pressure', 'negative'),
            ('Credit rating downgraded', 'negative'),
            ('Company announces layoffs', 'negative'),
            ('Revenue plummets in Q3', 'negative'),
            ('Stock crashes on fraud allegations', 'negative'),
            ('Defaults on debt obligations', 'negative'),
            ('Bankruptcy filing imminent', 'negative'),
            ('Underperforms benchmark significantly', 'negative'),
            ('Dividend cut announced', 'negative'),
        ]
    
    def test_all_negative(self):
        for text, expected in self.get_cases():
            score = analyze_sentiment(text)
            cls = classify(score)
            assert cls == expected, f"FAIL: {text!r} -> {cls} (score={score:.3f})"


class TestNeutralPhrases:
    """Test neutral/ambiguous financial phrases."""
    
    @staticmethod
    def get_cases():
        return [
            ('Trading volume remains neutral', 'neutral'),
            ('Market stays flat today', 'neutral'),
            ('Stock trades in narrow range', 'neutral'),
            ('Company maintains guidance', 'neutral'),
            ('No material changes reported', 'neutral'),
        ]
    
    def test_all_neutral(self):
        for text, expected in self.get_cases():
            score = analyze_sentiment(text)
            cls = classify(score)
            assert cls == expected, f"FAIL: {text!r} -> {cls} (score={score:.3f})"


class TestPreprocessing:
    """Test financial text preprocessing rules."""
    
    def test_credit_rating_downgrade(self):
        """'credit rating downgraded' should become negative via preprocessing."""
        text = 'credit rating downgraded'
        processed = preprocess_financial_text(text)
        assert 'downgrade action' in processed
        score = analyze_sentiment(text)
        assert classify(score) == 'negative', f"Expected negative, got {classify(score)} (score={score:.3f})"
    
    def test_credit_rating_upgrade(self):
        """'credit rating upgraded' should become positive via preprocessing."""
        text = 'credit rating upgraded'
        processed = preprocess_financial_text(text)
        assert 'upgrade action' in processed
        score = analyze_sentiment(text)
        assert classify(score) == 'positive', f"Expected positive, got {classify(score)} (score={score:.3f})"
    
    def test_falls_less_than_feared(self):
        """'falls less than feared' should become positive."""
        text = 'profit falls less than feared'
        processed = preprocess_financial_text(text)
        assert 'outperforms expectations' in processed
        score = analyze_sentiment(text)
        assert classify(score) == 'positive'
    
    def test_narrowed_losses(self):
        """'narrowed losses' should be processed."""
        text = 'company narrowed losses'
        processed = preprocess_financial_text(text)
        assert 'reduced losses' in processed
    
    def test_gains_offset_losses(self):
        """'gains offset losses' should become neutral."""
        text = 'gains offset losses'
        processed = preprocess_financial_text(text)
        assert 'neutral' in processed
        score = analyze_sentiment(text)
        assert classify(score) == 'neutral'


class TestBatchProcessing:
    """Test batch sentiment analysis."""
    
    def test_batch_speed(self):
        """Batch processing should be fast."""
        texts = [
            'Company beats earnings expectations',
            'Stock plunges on downgrade',
            'Market stays flat today',
        ] * 100  # 300 texts
        
        start = time.time()
        scores = analyze_batch(texts)
        elapsed = time.time() - start
        
        assert len(scores) == 300
        assert elapsed < 1.0, f"Batch too slow: {elapsed:.3f}s"
        print(f"  Batch throughput: {300/elapsed:.0f} texts/sec")


class TestDirectionalAccuracy:
    """Validate directional accuracy meets 97.1% target."""
    
    def test_directional_accuracy_target(self):
        """Overall directional (pos/neg) accuracy >= 97.1%."""
        all_cases = (
            TestPositivePhrases.get_cases() + 
            TestNegativePhrases.get_cases()
        )
        
        correct = 0
        total = 0
        for text, expected in all_cases:
            score = analyze_sentiment(text)
            cls = classify(score)
            if cls == expected:
                correct += 1
            total += 1
        
        accuracy = 100 * correct / total
        assert accuracy >= 97.1, f"Directional accuracy {accuracy:.1f}% < 97.1% target"
        print(f"  Directional accuracy: {accuracy:.1f}% ({correct}/{total})")


class TestEdgeCases:
    """Test edge cases and robustness."""
    
    def test_empty_string(self):
        score = analyze_sentiment('')
        assert classify(score) == 'neutral'
    
    def test_very_long_text(self):
        text = 'Company beats earnings expectations. ' * 100
        score = analyze_sentiment(text)
        assert -1 <= score <= 1
    
    def test_special_characters(self):
        text = 'Stock $AAPL beats earnings!!! **BUY** ???'
        score = analyze_sentiment(text)
        assert -1 <= score <= 1
    
    def test_numbers_and_percentages(self):
        text = 'Revenue up 25% YoY, EPS beats by 15%'
        score = analyze_sentiment(text)
        # Should detect positive signals
        assert classify(score) in ['positive', 'neutral']
    
    def test_mixed_case(self):
        text = 'COMPANY BEATS EARNINGS expectations'
        score = analyze_sentiment(text)
        assert classify(score) == 'positive'
    
    def test_unicode(self):
        text = 'Stock 📈 surges on 💰 news'
        score = analyze_sentiment(text)
        assert -1 <= score <= 1


# ============================================================
# RUN SUMMARY
# ============================================================
if __name__ == '__main__':
    import pytest
    pytest.main([__file__, '-v', '--tb=short'])