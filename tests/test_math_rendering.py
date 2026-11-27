"""Malformed symbolic diagnostics must not abort evaluation or alter grading."""
import unittest
from unittest.mock import patch

from noiseforgetting.tasks import Example, aggregate_metrics, score_generation


class MathRenderingTests(unittest.TestCase):
    def test_malformed_sympy_tree_retains_verifier_decision(self):
        class UnprintableExpression:
            def __str__(self):
                raise AttributeError("'Tuple' object has no attribute 'as_ordered_factors'")
        malformed = UnprintableExpression()
        example = Example(task='math500', example_id='test', source_row_index=0,
                          prompt='Compute.', reference='4', metadata={})
        for decision in [False, True]:
            with self.subTest(correct=decision), patch('noiseforgetting.tasks.verify_math_output',
                                                       return_value=(decision, [malformed])):
                row = score_generation(example, 'malformed response', 100, True)
            self.assertEqual(row['correct'], decision)
            self.assertIsNone(row['parsed_answer'])
            self.assertEqual(row['symbolic_render_error'], 'AttributeError')
            self.assertTrue(row['symbolic_parse_valid'])
            self.assertFalse(row['normalized_exact'])
            metrics = aggregate_metrics('math500', [row])
            self.assertEqual(metrics['accuracy'], float(decision))
            self.assertEqual(metrics['symbolic_render_error_count'], 1)

    def test_normal_symbolic_output_is_unchanged(self):
        example = Example(task='math500', example_id='test', source_row_index=0,
                          prompt='Compute.', reference='4', metadata={})
        row = score_generation(example, 'The result is $4$.', 8, False)
        self.assertTrue(row['correct'])
        self.assertEqual(row['parsed_answer'], '4')
        self.assertNotIn('symbolic_render_error', row)
        self.assertNotIn('symbolic_render_error_count', aggregate_metrics('math500', [row]))


if __name__ == '__main__':
    unittest.main()
