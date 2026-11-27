"""Regression for literal Unicode separators inside saved model replies."""
import json
from pathlib import Path
import tempfile
import unittest

from noiseforgetting.judge import _read_jsonl, _write_jsonl_immutable


class JudgeJsonlTest(unittest.TestCase):
    def test_unicode_separators_preserve_records_and_immutable_resume(self):
        rows = [{'raw_output': 'a\u0085b\u2028c\u2029d'}, {'raw_output': 'next response'}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.jsonl'
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            original = path.read_bytes()
            self.assertEqual(_read_jsonl(path), rows)
            _write_jsonl_immutable(path, rows)
            self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
