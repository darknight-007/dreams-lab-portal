import unittest
from unittest.mock import patch

import a5_sampling as a5


class SamplingTests(unittest.TestCase):
    def test_equal_budgets_and_shared_measurements(self):
        for budget in (len(a5.PILOT), 9, a5.LAST + 1):
            with self.subTest(budget=budget), patch.object(a5, "rmse", wraps=a5.rmse) as score:
                a5.run(12, budget)
                fixed, adaptive = (call.args[0] for call in score.call_args_list)
                for trace in (fixed, adaptive):
                    self.assertEqual(len(trace), budget)
                    self.assertEqual(tuple(trace)[:len(a5.PILOT)], a5.PILOT)
                for x in fixed.keys() & adaptive.keys():
                    self.assertEqual(fixed[x], adaptive[x])
        for budget in (2, a5.LAST + 2):
            with self.assertRaises(ValueError):
                a5.run(12, budget)

    def test_policy_sees_only_previous_measurements(self):
        # A chooser accepting just one positional argument fails if given a
        # seed/metadata/oracle. The snapshot must match exactly the paid reads.
        reads = []

        def observe(x):
            reads.append((x, x / 7))
            return x / 7

        def choose(seen, /):
            self.assertEqual(seen, tuple(sorted(reads)))
            return a5.adaptive(seen)

        trace = a5.acquire(choose, observe, 11)
        self.assertEqual(list(trace.items()), reads)
        self.assertEqual(len(reads), 11)

    def test_both_policies_frozen_before_shared_off_grid_test(self):
        real_test = a5.held_out
        with patch.object(a5, "acquire", wraps=a5.acquire) as collect:
            def fresh_test(signal, seed):
                self.assertEqual(collect.call_count, 2)
                return real_test(signal, seed)

            with patch.object(a5, "held_out", side_effect=fresh_test) as holdout, \
                    patch.object(a5, "rmse", wraps=a5.rmse) as score:
                a5.run(27, 9)
                holdout.assert_called_once()
                left, right = (call.args[1] for call in score.call_args_list)
                self.assertIs(left, right)
                self.assertEqual(len(left), a5.LAST)
                for i, (x, _) in enumerate(left):
                    self.assertLess(i, x)
                    self.assertLess(x, i + 1)

    def test_only_adaptive_choice_depends_on_intensities(self):
        rising_left = ((0, 3.0), (16, 0.0), (32, 0.0))
        rising_right = ((0, 0.0), (16, 0.0), (32, 3.0))
        self.assertEqual(a5.fixed(rising_left), a5.fixed(rising_right))
        self.assertNotEqual(a5.adaptive(rising_left), a5.adaptive(rising_right))

    def test_score_is_prediction_error_and_seed_is_repeatable(self):
        samples = {0: 1.0, 8: 5.0}
        self.assertEqual(a5.rmse(samples, [(2.0, 2.0), (6.0, 4.0)]), 0.0)
        self.assertEqual(a5.rmse(samples, [(2.0, 5.0), (6.0, 1.0)]), 3.0)
        self.assertEqual(a5.run(27, 9), a5.run(27, 9))


if __name__ == "__main__":
    unittest.main()
