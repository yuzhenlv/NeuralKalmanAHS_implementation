import unittest
from src.selection import quality_summary,selection_key
from src.curriculum import update_stage_monitor


class SelectionTests(unittest.TestCase):
    @staticmethod
    def summary(rows):
        return dict(failure_rate=sum(r['failed'] for r in rows)/len(rows),**quality_summary(rows))

    def test_new_difficult_survivor_cannot_disqualify_existing_good_audio(self):
        good=dict(failed=False,normalized_audio_rmse=.5,output_level_db=0.)
        fail=dict(failed=True)
        poor=dict(failed=False,normalized_audio_rmse=3.,output_level_db=8.)
        before=self.summary([good,fail]);after=self.summary([good,poor])
        self.assertEqual(before['audio_qualified_rate'],after['audio_qualified_rate'])
        self.assertLess(selection_key(after),selection_key(before))
        self.assertEqual(before['bounded_audio_cost'],after['bounded_audio_cost'])

    def test_population_denominator_missing_and_muted_cases(self):
        rows=[dict(failed=True),dict(failed=False),
              dict(failed=False,normalized_audio_rmse=.99,output_level_db=-40),
              dict(failed=False,normalized_audio_rmse=float('nan'),output_level_db=0)]
        result=self.summary(rows)
        self.assertEqual(result['audio_total_sentences'],4)
        self.assertEqual(result['bounded_audio_cost'],1)
        self.assertIsNone(selection_key(result))

    def test_stage_plateau_budget_promotion_and_resume(self):
        metrics=dict(triggers=10,sentences=100,retained_sample_fraction=.95)
        p={}
        for _ in range(3):p=update_stage_monitor(p,1,1,metrics,patience=2)
        self.assertEqual(p['stage_stop_reason'],'stage_stalled')
        # JSON roundtrip reproduces the next decision.
        import json
        restored=json.loads(json.dumps(p))
        self.assertEqual(update_stage_monitor(p,1,1,metrics),update_stage_monitor(restored,1,1,metrics))
        advanced=update_stage_monitor(p,1,2,metrics)
        self.assertEqual(advanced['stage_epochs'],0)
        self.assertIsNone(advanced['stage_stop_reason'])
        budget=update_stage_monitor({},0,0,metrics,max_epochs=1)
        self.assertEqual(budget['stage_stop_reason'],'stage_budget_exhausted')

    def test_reassessment_requires_same_population_and_does_not_rewrite_logs(self):
        import json,tempfile
        from pathlib import Path
        from src.reassess_run import reassess
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for epoch in (0,1):
                d=root/f'epoch-{epoch:04}';d.mkdir()
                rows=[dict(id='a',failed=False,normalized_audio_rmse=.5,output_level_db=0.),
                      dict(id='b',failed=epoch==0,normalized_audio_rmse=3.,output_level_db=6.)]
                (d/'validation.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            original=(root/'epoch-0000/validation.jsonl').read_bytes()
            result=reassess(root)
            self.assertEqual(result['best_epoch'],1)
            self.assertEqual((root/'epoch-0000/validation.jsonl').read_bytes(),original)
            f=root/'epoch-0001/validation.jsonl'
            f.write_text(f.read_text().replace('"b"','"c"'))
            with self.assertRaisesRegex(ValueError,'population changed'):reassess(root)
