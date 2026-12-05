import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import main as entrypoint
from trainers import Trainer


class EntrypointTests(unittest.TestCase):
    def test_redaction_does_not_change_credentials(self):
        args = argparse.Namespace(llm_api_key='test-private-value', seed=2026)
        safe = entrypoint.redacted_args(args)
        self.assertEqual(args.llm_api_key, 'test-private-value')
        self.assertEqual(safe.llm_api_key, '[REDACTED]')
        self.assertEqual(safe.seed, 2026)

    def test_eval_requires_checkpoint_argument(self):
        with patch.object(sys, 'argv', ['main.py', '--do_eval']), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                entrypoint.main()
        self.assertEqual(error.exception.code, 2)

    def test_eval_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = str(Path(temp) / 'missing.pt')
            argv = ['main.py', '--do_eval', '--eval_checkpoint_path', missing]
            with patch.object(sys, 'argv', argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    entrypoint.main()
            self.assertEqual(error.exception.code, 2)

    def run_mocked_eval(self, random_search=False):
        # Exercise argument parsing and file handling without training or API calls.
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'chosen.pt'
            checkpoint.touch()
            output = Path(temp) / 'new-output'
            argv = ['main.py', '--do_eval', '--no_cuda', '--output_dir', str(output),
                    '--eval_checkpoint_path', str(checkpoint)]
            if random_search:
                argv.append('--random_search')
            trainer = Mock()
            trainer.args = argparse.Namespace()
            trainer.test.return_value = ([0.1] * 6, 'test-result', [], [])
            replacements = {
                'set_seed': Mock(),
                'get_user_seqs': Mock(return_value=([], 10, None, None)),
                'OfflineItemSimilarity': Mock(),
                'SASRecDataset': Mock(return_value=[]),
                'RandomSampler': Mock(),
                'SequentialSampler': Mock(),
                'DataLoader': Mock(),
                'SASRecModel': Mock(),
                'SASRecTrainer': Mock(return_value=trainer),
            }
            stdout = io.StringIO()
            env = {'CLOREC_LLM_API_KEY': 'test-private-value',
                   'CLOREC_LLM_BASE_URL': 'https://example.invalid/v1'}
            with patch.dict(os.environ, env), patch.object(sys, 'argv', argv), \
                    patch.multiple(entrypoint, **replacements), redirect_stdout(stdout):
                entrypoint.main()

            trainer.load.assert_called_once_with(str(checkpoint))
            trainer.test.assert_called_once_with(0, full_sort=True)
            trainer.train.assert_not_called()
            args = replacements['SASRecTrainer'].call_args.args[-1]
            self.assertEqual(args.llm_api_key, 'test-private-value')
            self.assertEqual(args.llm_base_url, env['CLOREC_LLM_BASE_URL'])
            self.assertEqual(args.llm_model, 'gpt-4.1')
            self.assertEqual(args.seed, 2026)
            log = Path(args.log_file).read_text()
            self.assertNotIn('test-private-value', log + stdout.getvalue())
            self.assertIn('[REDACTED]', log)
            self.assertIn('test-result', log)
            if random_search:
                self.assertIn('seed:', log)

    def test_eval_uses_selected_checkpoint_and_redacts_both_log_paths(self):
        self.run_mocked_eval()

    def test_random_search_creates_output_before_writing(self):
        self.run_mocked_eval(random_search=True)

    def test_checkpoint_load_uses_trainer_device(self):
        trainer = object.__new__(Trainer)
        trainer.device = 'cpu'
        trainer.model = Mock()
        state = {'example': 1}
        with patch('trainers.torch.load', return_value=state) as load:
            trainer.load('chosen.pt')
        load.assert_called_once_with('chosen.pt', map_location='cpu')
        trainer.model.load_state_dict.assert_called_once_with(state)


if __name__ == '__main__':
    unittest.main()
