import json,unittest
from benchmarks.voice_command_probe import FIXTURE,critical_retention,score,matched_noise_summary
class VoiceCommandTest(unittest.TestCase):
    def test_frozen_balanced_fixture(self):
        rows=json.loads(FIXTURE.read_text())['cases'];self.assertEqual(len(rows),24);self.assertEqual(len(set(r['id'] for r in rows)),24)
        self.assertEqual(sum(r['language']=='ru' for r in rows),12)
        for r in rows:
            self.assertTrue(critical_retention(r['reference'],r['critical_groups'])['critical_all_correct'],r['id'])
    def test_exact_alternatives_and_order(self):
        groups=[['timer'],['seven minutes','7 minutes'],['twenty seconds','20 seconds']]
        self.assertTrue(critical_retention('Set the timer for 7 minutes and 20 seconds.',groups)['critical_all_correct'])
        self.assertFalse(critical_retention('Timer 70 minutes 20 seconds',groups)['critical_all_correct'])
        self.assertFalse(critical_retention('Timer 20 seconds 7 minutes',groups)['critical_all_correct'])
        self.assertTrue(critical_retention('Что произойдёт?', [['что произойдет']])['critical_all_correct'])
    def test_negation_missing_fails(self):
        groups=[['do not','don t'],['open browser']]
        self.assertFalse(critical_retention('Open browser',groups)['critical_all_correct'])
        self.assertTrue(critical_retention("Don't open browser",groups)['critical_all_correct'])
