"""Lightweight static checks; do not download models or allocate a GPU."""
import ast
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
class SourceContracts(unittest.TestCase):
    def test_python_syntax(self):
        for path in ROOT.rglob('*.py'):
            if '.git' not in path.parts:
                ast.parse(path.read_text(),filename=str(path))

    def test_package_imports(self):
        for name in ('inference.py','sd3_reward_model.py','qwen_reward_model.py'):
            tree=ast.parse((ROOT/'dit_reward'/name).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom) and node.module in ('component_loader','sd3_reward_model','qwen_reward_model'):
                    self.assertEqual(node.level,1)

    def test_no_model_weights(self):
        for path in ROOT.rglob('*'):
            if path.is_file() and '.git' not in path.parts:
                self.assertNotIn(path.suffix,('.safetensors','.pth','.pt','.bin'))

if __name__=='__main__': unittest.main()
