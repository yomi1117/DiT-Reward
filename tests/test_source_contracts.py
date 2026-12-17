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

    def test_training_package_layout(self):
        package=ROOT/'dit_reward'/'training'
        self.assertTrue((package/'__init__.py').is_file())
        for name in ('train.py','trainer.py','dataset.py','sd3.py','qwen.py'):
            self.assertTrue((package/name).is_file())
        tree=ast.parse((package/'train.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level:
                self.assertEqual(node.level,1)
                self.assertTrue((package/(node.module+'.py')).is_file())
        readme=(ROOT/'README.md').read_text()
        self.assertIn('-m dit_reward.training.train',readme)

    def test_model_config_names(self):
        for name,config,model in (
            ('sd3_reward_model.py','SD3RewardConfig','SD3RewardModel'),
            ('qwen_reward_model.py','QwenRewardConfig','QwenRewardModel'),
            ('training/sd3.py','SD3RewardConfig','SD3RewardModel'),
            ('training/qwen.py','QwenRewardConfig','QwenRewardModel'),
        ):
            tree=ast.parse((ROOT/'dit_reward'/name).read_text())
            classes={node.name for node in tree.body if isinstance(node,ast.ClassDef)}
            self.assertTrue({config,model}<=classes)

if __name__=='__main__': unittest.main()
