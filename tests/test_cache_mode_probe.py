import unittest
from experiments.cache_mode_probe import CacheStamp,run_probe,token_digest
from overthink.runtime import available_capabilities

class StampTests(unittest.TestCase):
    def test_cache_reuse_stamp(self):
        history=[4,7,5]; stamp=CacheStamp.create('model-a','fast','fast-v1',history)
        stamp.require('model-a','fast','fast-v1',history)
        for args in [('model-b','fast','fast-v1',history),('model-a','full','fast-v1',history),
                     ('model-a','fast','fast-v2',history),('model-a','fast','fast-v1',[4,7,6]),
                     ('model-a','fast','fast-v1',history+[8])]:
            with self.assertRaisesRegex(ValueError,'discard and replay'): stamp.require(*args)
        with self.assertRaises(ValueError): token_digest([True])
        with self.assertRaises(ValueError): CacheStamp.create('','full','v1',history)

@unittest.skipUnless(available_capabilities()['runtime_available'],'Optional native ML dependencies not installed')
class NativeCacheModeTests(unittest.TestCase):
    def test_switch_stale_and_replay(self):
        r=run_probe(); self.assertTrue(r['passed'],r)
        for transition in r['transitions']:
            self.assertTrue(transition['stale_detected']);self.assertTrue(transition['replay_restored'])
            pre=transition['prefill_cache_max_abs']
            self.assertGreater(pre['key_cache:1'],1e-4)
            self.assertGreater(pre['value_cache:3'],1e-4)
            self.assertGreater(pre['conv_states:2'],1e-4)
            self.assertGreater(pre['recurrent_states:2'],1e-5)
            for check in transition['checks']:
                self.assertGreater(check['stale_logits_max_abs'],1e-4)
                self.assertLess(check['replay_logits_max_abs'],5e-5)
                self.assertTrue(all(v<5e-5 for v in check['replayed_state_max_abs'].values()))
            self.assertTrue(any(c['stale_state_max_abs']['recurrent_states:2']>1e-5 for c in transition['checks']))
