import unittest

import numpy as np

from rdr2_advisor.ml import calibration


class TestTemperature(unittest.TestCase):
    def test_recovers_a_known_temperature(self):
        rng = np.random.default_rng(0)
        true_logits = rng.normal(0, 2, (20_000, 5))
        labels = np.array([rng.choice(5, p=row) for row in calibration.softmax(true_logits)])

        # Overconfident by a factor of 3, so the fix is a temperature of 3.
        self.assertAlmostEqual(calibration.fit_temperature(true_logits * 3, labels), 3.0, delta=0.15)

    def test_lowers_calibration_error(self):
        rng = np.random.default_rng(1)
        true_logits = rng.normal(0, 2, (5_000, 4))
        labels = np.array([rng.choice(4, p=row) for row in calibration.softmax(true_logits)])
        errors = []

        for temperature in (1.0, calibration.fit_temperature(true_logits * 4, labels)):
            probabilities = calibration.softmax(true_logits * 4, temperature)
            correct = probabilities.argmax(1) == labels
            errors.append(calibration.expected_calibration_error(probabilities.max(1), correct))

        self.assertLess(errors[1], errors[0] / 3)


class TestThreshold(unittest.TestCase):
    def test_error_bound_matches_the_rule_of_three(self):
        self.assertAlmostEqual(calibration.error_upper_bound(0, 3000), 0.000998, places=5)
        self.assertEqual(calibration.error_upper_bound(0, 0), 1.0)
        self.assertEqual(calibration.error_upper_bound(4, 4), 1.0)

    def test_stops_where_the_errors_start(self):
        confidence = np.repeat([0.995, 0.7], 5_000)
        correct = np.concatenate([np.ones(5_000, bool), np.zeros(5_000, bool)])
        threshold = calibration.choose_threshold(confidence, correct, max_risk=0.002)
        self.assertGreater(threshold, 0.7)
        self.assertLess(threshold, 0.72)

    def test_refuses_when_no_threshold_is_safe(self):
        confidence, correct = np.full(1000, 0.999), np.arange(1000) % 10 > 0
        self.assertIsNone(calibration.choose_threshold(confidence, correct, max_risk=0.002))

    def test_risk_falls_when_only_sure_cards_are_answered(self):
        coverage, risk = calibration.risk_coverage([0.9, 0.2, 0.8, 0.4], [1, 0, 1, 1])
        np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(risk, [0, 0, 0, 0.25])


class TestShortlist(unittest.TestCase):
    def test_covers_the_true_card_as_often_as_promised(self):
        rng = np.random.default_rng(2)
        probabilities = calibration.softmax(rng.normal(0, 2, (20_000, 52)))
        labels = np.array([rng.choice(52, p=row) for row in probabilities])
        cutoff = calibration.conformal_cutoff(probabilities[:10_000], labels[:10_000], 0.1)
        held, _ = calibration.coverage_and_size(probabilities[10_000:], labels[10_000:], cutoff)
        self.assertAlmostEqual(held, 0.9, delta=0.015)

    def test_lists_likeliest_first_and_never_empty(self):
        row = np.zeros(52)
        row[calibration.CARD_CODES.index("7S")] = 0.6
        row[calibration.CARD_CODES.index("JS")] = 0.3
        self.assertEqual(calibration.shortlist(row, 0.2), ["7S", "JS"])
        self.assertEqual(calibration.shortlist(row, 0.9), ["7S"])
        self.assertEqual(calibration.shortlist(row, 0.0, limit=2), ["7S", "JS"])

    def test_card_codes_line_up_with_the_two_heads(self):
        rank_logits, suit_logits = np.zeros((1, 13)), np.zeros((1, 4))
        rank_logits[0, 8], suit_logits[0, 3] = 9, 9
        row = calibration.card_probabilities(rank_logits, suit_logits)[0]
        self.assertAlmostEqual(row.sum(), 1.0)
        self.assertEqual(calibration.CARD_CODES[row.argmax()], "10S")
        self.assertEqual(row.argmax(), calibration.card_indexes([8], [3])[0])


if __name__ == "__main__":
    unittest.main()
