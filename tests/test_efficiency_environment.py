import unittest
from emfm.evaluation.efficiency.environment import worker_environment,method_subset,runtime_versions


class EnvironmentTests(unittest.TestCase):
    def test_original_per_family_and_per_method_paths_without_symlink_resolution(self):
        layout={'native_python':'/task/.venv-gf/bin/python','statistical_python':'/task/external/bin/python',
            'native_python_by_model':{'state100m':'/task/.venv-fm/bin/python','state600m':'/task/.venv-fm/bin/python'},
            'statistical_python_by_method':{'blade-source-panel-rna':'/task/.venv-gf/bin/python'}}
        self.assertEqual(worker_environment(layout,'state100m|lora'),'/task/.venv-fm/bin/python')
        self.assertEqual(worker_environment(layout,'state600m|frozen'),'/task/.venv-fm/bin/python')
        self.assertEqual(worker_environment(layout,'geneformer-v1|pseudo'),'/task/.venv-gf/bin/python')
        self.assertEqual(worker_environment(layout,'blade-source-panel-rna'),'/task/.venv-gf/bin/python')
        self.assertEqual(worker_environment(layout,'emixed-rna'),'/task/external/bin/python')

    def test_relative_traversal_or_newline_interpreters_rejected(self):
        for value in ['relative/python','/task/../other/python','/task/python\necho x']:
            with self.assertRaises(ValueError):worker_environment({'native_python':value},'state100m|lora')

    def test_optional_explicit_recovery_filter_not_score_selected_or_silent(self):
        methods=['ours','state600m|frozen','state600m|lora','gf|pseudo']
        self.assertEqual(method_subset(methods,None),methods)
        self.assertEqual(method_subset(methods,['state600m|lora','state600m|frozen']),methods[1:3])
        for bad in [[],['unknown'],['ours','ours']]:
            with self.assertRaises(ValueError):method_subset(methods,bad)

    def test_actual_version_record_has_literal_python_and_real_numeric_packages(self):
        r=runtime_versions();self.assertTrue(r['literal_executable']);self.assertTrue(r['python'])
        self.assertTrue(r['packages']['numpy']);self.assertTrue(r['packages']['scipy'])


if __name__=='__main__':unittest.main()
