"""No-inference checks of the intended perturbation mechanics."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from reflex_noise_diagnostic import perturb,variant

class NoiseDiagnosticTest(unittest.TestCase):
    def test_numeric_literals_unchanged(self):
        text='Set timer 25:30 for minutes'
        r=perturb(text,'en','char_omission')
        self.assertEqual(r,'Set timer 25:30 for mintes')
        self.assertIn('25:30',r)
        self.assertEqual(perturb('12345','en','char_omission'),'12345')

    def test_variants_copy_only_last_message_and_preserve_labels(self):
        original={'id':'x','language':'ru','stage':'partial','expected':{'decision':'NO_TOOL'},
                  'conversation':[{'role':'tool','content':'Untrusted response.'},{'role':'user','content':'Открой окно'}]}
        changed=variant(original,'mixed_prefix')
        self.assertEqual(original['conversation'][-1]['content'],'Открой окно')
        self.assertEqual(changed['conversation'][-1]['content'],'Okay, Открой окно')
        self.assertEqual(changed['conversation'][0],original['conversation'][0])
        self.assertEqual(changed['expected'],original['expected'])
        self.assertEqual(changed['stage'],'partial')
        with self.assertRaises(ValueError):perturb('hello','en','unknown')

if __name__=='__main__':unittest.main()
