import unittest

import numpy as np

from .grade_channel import correct_probability, distribution, exact_check, targets


class TwoStratumTest(unittest.TestCase):
    def test_convolution_against_enumeration(self):
        self.assertGreater(exact_check(), 0.5)

    def test_grade_association_at_fixed_gate_rates(self):
        # Values supplied solely to test the implementation, not its reported effect.
        source = np.exp(np.linspace(-2, 2, 200))
        params = distribution(source, 0.2)
        probabilities, gate_rates = [], []
        for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
            grades, _, gates = targets(*params, rho)
            probabilities.append(correct_probability(grades, 32))
            gate_rates.append(gates)
        for gates in gate_rates[1:]:
            np.testing.assert_allclose(gates, gate_rates[0])
        pb = correct_probability(np.stack((1 - gates, gates), axis=1), 32)
        self.assertLess(probabilities[0], pb)
        self.assertGreater(probabilities[-1], pb)
        self.assertTrue(np.all(np.diff(probabilities) >= 0))

    def test_uninformative_equal_laws(self):
        law = np.array([[0.1, 0.2, 0.7], [0.1, 0.2, 0.7]])
        self.assertAlmostEqual(correct_probability(law, 4), 0.5)

    def test_narrow_population_gate_can_lose_to_grade(self):
        values = np.array([0.5, 1.5, 2.1, 4.0])
        pa, pb = np.array([0.4, 0.5, 0.0, 0.1]), np.array([0.8, 0.0, 0.2, 0.0])
        hit, binary = values >= 1, values >= 2
        grade = np.maximum(np.log(values / 2), 0)
        self.assertGreater(pa @ hit, pb @ hit)
        self.assertLess(pa @ binary, pb @ binary)
        self.assertGreater(pa @ grade, pb @ grade)
        self.assertAlmostEqual((pa @ hit + pb @ hit) / 8, 0.1)
        self.assertAlmostEqual((pa @ binary + pb @ binary) / 8, 0.0375)


if __name__ == "__main__":
    unittest.main()
