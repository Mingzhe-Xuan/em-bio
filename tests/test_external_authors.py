import os,subprocess,sys,unittest
from emfm.infrastructure.external_baselines.authors import installation_plan


class ExternalAuthorInstallationTest(unittest.TestCase):
    def test_ordered_dependency_closure_and_unchanged_default(self):
        self.assertEqual(installation_plan('bayesprism'),('bayesprism',))
        plan=installation_plan('all')
        self.assertEqual(len(plan),len(set(plan)))
        dependencies={'ashr':['truncnorm','etrunct','squarem','invgamma','mixsqp'],
                      'vashr':['ashr','squarem','qvalue'],'blend':['ashr']}
        for package,parents in dependencies.items():
            for parent in parents:self.assertLess(plan.index(parent),plan.index(package))
        with self.assertRaises(ValueError):installation_plan('unverified')

    def test_compilation_guard_precedes_source_or_runtime_read(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        command=[sys.executable,'scripts/external_baselines/install_authors.py','--group','all']
        for key in ['rscript','source-cache','storage-root','run-id','expected-source']:command+=['--'+key,'missing']
        r=subprocess.run(command,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)
