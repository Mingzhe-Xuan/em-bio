import subprocess
import unittest
from unittest.mock import patch
from emfm.infrastructure.external_baselines.resources import network_health


def reply(code=0,status='200',error=''):
    return subprocess.CompletedProcess(['curl'],code,status,error)


class NetworkHealthBudgetTests(unittest.TestCase):
    def test_default_still_makes_one_exact_checked_request(self):
        with patch('emfm.infrastructure.external_baselines.resources.subprocess.run',return_value=reply()) as run:
            result=network_health()
        self.assertEqual(run.call_count,1)
        command=run.call_args.args[0]
        self.assertEqual(command[command.index('--connect-timeout')+1],'10')
        self.assertEqual(command[command.index('--max-time')+1],'25')
        self.assertEqual(command[command.index('--preproxy')+1],'socks5h://127.0.0.1:1080')
        self.assertEqual(command[-1],'https://github.com/')
        self.assertNotIn('--insecure',command)
        self.assertEqual(result['attempt_budget'],1)
        self.assertTrue(result['compute_node_path_verified'])

    def test_explicit_retry_records_failure_then_stops_on_success(self):
        with patch('emfm.infrastructure.external_baselines.resources.subprocess.run',side_effect=[reply(28,'000','Proxy timeout'),reply()]) as run:
            result=network_health(attempts=3)
        self.assertEqual(run.call_count,2)
        self.assertEqual(result['attempts'][0]['returncode'],28)
        self.assertEqual(result['attempts'][0]['stderr'],'Proxy timeout')
        self.assertEqual(result['attempts'][1]['http_status'],'200')

    def test_permanent_failure_exhausts_finite_budget(self):
        with patch('emfm.infrastructure.external_baselines.resources.subprocess.run',return_value=reply(28,'000','timeout')) as run:
            with self.assertRaisesRegex(RuntimeError,'bounded health attempts'):
                network_health(attempts=3)
        self.assertEqual(run.call_count,3)

    def test_non_200_and_nonzero_success_code_are_not_health(self):
        for outcome in [reply(0,'503'),reply(28,'200')]:
            with patch('emfm.infrastructure.external_baselines.resources.subprocess.run',return_value=outcome) as run:
                with self.assertRaises(RuntimeError):network_health(attempts=2)
            self.assertEqual(run.call_count,2)

    def test_invalid_budgets_never_make_requests(self):
        with patch('emfm.infrastructure.external_baselines.resources.subprocess.run') as run:
            for value in [0,4,-1,True,1.0,'3']:
                with self.assertRaises(ValueError):network_health(attempts=value)
        run.assert_not_called()

    def test_direct_socks_health_has_no_second_proxy_and_preserves_exact_deadlines(self):
        with patch('emfm.infrastructure.external_baselines.resources.subprocess.run',return_value=reply()) as run:
            result=network_health(direct_socks=True)
        command=run.call_args.args[0]
        self.assertEqual(command[:3],['curl','--proxy','socks5h://127.0.0.1:1080'])
        self.assertNotIn('--preproxy',command);self.assertNotIn('http://127.0.0.1:7897',command)
        self.assertEqual(command[command.index('--connect-timeout')+1],'10')
        self.assertEqual(command[command.index('--max-time')+1],'25')
        self.assertEqual(command[-1],'https://github.com/');self.assertTrue(result['direct_socks'])
        with self.assertRaises(ValueError):network_health(direct_socks='true')


if __name__=='__main__':unittest.main()
