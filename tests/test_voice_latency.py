import unittest
from benchmarks.voice_latency import Recorder, reduce_trace, aggregate, word_errors, quality_report, validate_trace

class VoiceTraceTests(unittest.TestCase):
    def trace(self,mode='simulated_replay',phase='warm',id='t1'):
        r=Recorder(id,'local-test',phase,mode,clock=lambda:1000)
        # explicitly simulated times, not real speech or latency measurements
        def m(name,ms,**kwargs):r.mark(name,ns=1000+ms*1_000_000,**kwargs)
        m('speech_start',0);m('asr_first_partial',100);m('tts_requested',150,role='backchannel')
        m('tts_first_pcm',160,role='backchannel');m('playback_first_pcm',190,role='backchannel')
        m('speech_end_truth',200);m('endpoint_detected',260);m('asr_final',280);m('intent_committed',300)
        m('lm_start',310);m('lm_first_token',340);m('lm_first_meaningful_text',420)
        m('tts_requested',430,role='answer');m('tts_first_pcm',475,role='answer');m('playback_first_pcm',490,role='answer')
        return r,m
    def test_first_meaningful_separate_from_backchannel(self):
        r,m=self.trace();m('turn_end',800)
        v=reduce_trace(r.snapshot())['metrics']
        self.assertEqual(v['endpoint_lag_ms'],60);self.assertEqual(v['lm_start_to_first_token_ms'],30)
        self.assertEqual(v['speech_end_to_backchannel_playback_ms'],-10)
        self.assertEqual(v['speech_end_to_first_meaningful_pcm_ready_ms'],275)
        self.assertEqual(v['speech_end_to_first_meaningful_playback_ms'],290)
        self.assertEqual(v['tts_request_to_first_meaningful_pcm_ms'],45)
        self.assertEqual(v['meaningful_pcm_ready_to_device_playback_ms'],15)
    def test_interruption_epoch_and_bad_stale_flag(self):
        r,m=self.trace();epoch=r.interrupt(ns=1000+500_000_000);self.assertEqual(epoch,1)
        m('cancel_dispatched',505,epoch=epoch);m('tts_first_pcm',510,epoch=0,role='answer')
        m('playback_stopped',520,epoch=epoch);m('playback_first_pcm',530,epoch=0,role='answer')
        t=r.snapshot();report=reduce_trace(t);self.assertEqual(report['stale_pcm_events'],2);self.assertEqual(report['stale_playback_events'],1)
        self.assertEqual(report['interruptions'][0]['detect_to_cancel_ms'],5)
        self.assertEqual(report['interruptions'][0]['detect_to_playback_stopped_ms'],20)
        t['events'][-1]['stale']=False
        with self.assertRaises(ValueError):validate_trace(t)
        with self.assertRaises(ValueError):m('turn_end',510)
        with self.assertRaises(ValueError):m('turn_end',600,epoch=2)
    def test_missing_provenance_and_groups(self):
        r,_=self.trace('observed_component','cold','a');r2,_=self.trace('simulated_replay','warm','b')
        expected=reduce_trace(r.snapshot())['metrics'];self.assertIsNone(expected['speech_end_to_first_meaningful_playback_ms'])
        self.assertEqual(expected['speech_end_to_first_meaningful_pcm_ready_ms'],275)
        report=aggregate([r.snapshot(),r2.snapshot()]);self.assertEqual(len(report['groups']),2)
        self.assertEqual(report['groups'][0]['metrics']['speech_end_to_first_meaningful_playback_ms']['missing'],1)
    def test_quality(self):
        self.assertEqual(word_errors('Открой папку, пожалуйста!','открой папку')['wer'],1/3)
        self.assertEqual(word_errors('Open the folder','Open the folder folder')['wer'],1/3)
        with self.assertRaises(ValueError):word_errors('','hello')
        r=quality_report([{'language':'ru','reference':'Открой папку','hypothesis':'открой папку','reference_slots':{'intent':'open','target':'folder'},'hypothesis_slots':{'intent':'open','target':'file','extra':'x'}}])
        self.assertEqual(r['ru']['wer'],0);self.assertEqual(r['ru']['slot_accuracy'],1/3);self.assertEqual(r['ru']['exact_slot_case_accuracy'],0)
