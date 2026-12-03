import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock,patch


spec=importlib.util.spec_from_file_location('gf_runtime_fixture',Path(__file__).resolve().parents[1]/'scripts/install_geneformer_runtime.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class GeneformerRuntimeTests(unittest.TestCase):
    def test_direct_route_clears_inherited_proxy_and_probes_actual_package(self):
        with patch.dict(module.os.environ,{'ALL_PROXY':'bad','https_proxy':'bad','NO_PROXY':'old'}):
            environment=module.network_environment(Path('task'),'direct')
        self.assertEqual(environment['NO_PROXY'],'*')
        self.assertFalse(any(k in environment for k in ('ALL_PROXY','HTTP_PROXY','HTTPS_PROXY','https_proxy')))
        commands=module.health_commands('https://mirrors.ustc.edu.cn/pypi/simple/','direct')
        self.assertEqual(len(commands),1)
        self.assertEqual(commands[0][-1],'https://mirrors.ustc.edu.cn/pypi/simple/transformers/')
        self.assertNotIn('--head',commands[0]);self.assertNotIn('--proxy',commands[0])
        with self.assertRaises(ValueError):module.network_environment(Path('task'),'unknown')

    def test_default_proxy_route_retains_end_to_end_and_package_checks(self):
        with patch.dict(module.os.environ,{'no_proxy':'*'}):
            environment=module.network_environment(Path('task'),'loopback-socks')
        self.assertNotIn('no_proxy',environment)
        self.assertEqual(environment['HTTPS_PROXY'],'socks5h://127.0.0.1:1080')
        commands=module.health_commands('https://pypi.org/simple/','loopback-socks')
        self.assertEqual([c[-1] for c in commands],['https://github.com/','https://pypi.org/simple/transformers/'])
        self.assertTrue(all('--proxy' in c for c in commands))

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
