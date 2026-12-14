import unittest
import torch
from types import SimpleNamespace
from src.optimization import guard_gradients, coverage_row, coverage_summary


class OptimizationTests(unittest.TestCase):
    def test_huge_finite_gradient_is_bounded_before_adam(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.full_like(model.weight, 1e25)
        optimizer = torch.optim.Adam(model.parameters())
        record = guard_gradients(model, 10.)
        self.assertTrue(record['clipped'])
        self.assertAlmostEqual(model.weight.grad.double().norm().item(), 10., places=5)
        optimizer.step()
        self.assertLess(optimizer.state[model.weight]['exp_avg_sq'].max().item(), .101)

    def test_small_gradient_unchanged_and_nonfinite_rejected(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.tensor([[3.,4.]])
        before = model.weight.grad.clone()
        self.assertFalse(guard_gradients(model,10)['clipped'])
        torch.testing.assert_close(model.weight.grad,before)
        model.weight.grad.fill_(float('inf'))
        with self.assertRaises(FloatingPointError):
            guard_gradients(model,10)

    def test_failed_cases_are_included_in_coverage(self):
        scene = SimpleNamespace(target=torch.zeros(16000),sample_rate=16000)
        rows=[dict(failed=False),dict(failed=True,trigger_sample=8000),dict(failed=True)]
        for row in rows: coverage_row(row,scene,64)
        result=coverage_summary(rows)
        self.assertEqual(result['completion_rate'],1/3)
        self.assertEqual(result['mean_completed_target_fraction'],.75)
        self.assertEqual(result['coverage_unknown_sentences'],1)
        self.assertEqual(result['median_trigger_seconds'],.5)

    def test_resume_cannot_import_weights_or_accept_invalid_guard(self):
        from main import main
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            main(['--resume','--init-weights','unused.pt'])
        with self.assertRaisesRegex(ValueError, 'finite and positive'):
            main(['--max-grad-norm','0'])
