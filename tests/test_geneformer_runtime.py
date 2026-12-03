import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock


spec=importlib.util.spec_from_file_location('gf_runtime_fixture',Path(__file__).resolve().parents[1]/'scripts/install_geneformer_runtime.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class GeneformerRuntimeTests(unittest.TestCase):
    def test_only_dedicated_task_environment_and_matching_resume_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();base,target=module.target_paths(root)
            self.assertEqual(base,root/'.venv-fm');self.assertEqual(target,root/'.venv-gf')
            for path in (base,root.parent/'other-venv'):
                with self.assertRaises(ValueError):module.target_paths(root,path)
            good={'venv':str(target),'python':'Python 3.12.16'}
            module.validate_bootstrap(good,root,'Python 3.12.16')
            with self.assertRaises(ValueError):module.validate_bootstrap({**good,'venv':str(base)},root,'Python 3.12.16')
            with self.assertRaises(ValueError):module.validate_bootstrap(good,root,'Python 3.10.12')

    def test_all_install_commands_use_independent_python_and_immutable_hardlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();(root/'configs').mkdir()
            (root/'configs/torch-cu128-wheel.json').write_text(json.dumps({'filename':'fixed-torch.whl'}))
            commands=module.install_commands(root,'https://pypi.org/simple/')
            self.assertEqual(len(commands),2)
            for command in commands:
                self.assertEqual(command[command.index('--python')+1],str(root/'.venv-gf/bin/python'))
                self.assertEqual(command[command.index('--link-mode')+1],'hardlink')
                self.assertNotIn(str(root/'.venv-fm/bin/python'),command)
            runner=Mock(side_effect=subprocess.CalledProcessError(1,commands[0]))
            with self.assertRaises(subprocess.CalledProcessError):module.execute_installs(commands,{},runner)
            self.assertEqual(runner.call_count,1)
