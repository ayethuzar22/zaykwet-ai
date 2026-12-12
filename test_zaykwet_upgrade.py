import unittest
import tempfile
import wave
from pathlib import Path
import numpy as np
from zaykwet_dsp import load_audio, DSPPipeline, ablation_presets
from zaykwet_asr import ASRConfig, TranscriptSegment, _annotate_and_filter
from zaykwet_pipeline import run_session_pipeline, demo_inputs

class UpgradeTests(unittest.TestCase):
    def test_dsp(self):
        y = np.sin(np.arange(16000)*2*np.pi*440/16000).astype('float32')*.1
        for cfg in ablation_presets().values():
            r = DSPPipeline(cfg).process(y,16000)
            self.assertEqual(len(r.audio),len(y))
            self.assertTrue(np.isfinite(r.audio).all())
    def test_decode(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'audio.wav'
            with wave.open(str(p),'wb') as w:
                w.setparams((1,2,8000,0,'NONE','not compressed'))
                w.writeframes(np.zeros(8000,dtype='<i2').tobytes())
            y,sr=load_audio(p)
            self.assertEqual((len(y),sr),(16000,16000))
    def test_review(self):
        s=TranscriptSegment(0,1,'ဈေးနှုန်း\ufffd')
        self.assertIn('invalid_unicode',_annotate_and_filter([s],ASRConfig())[0].flags)
        segs,raw=demo_inputs()
        segs.append(s)
        out=run_session_pipeline(segs,raw)
        self.assertTrue(out.orders)
        self.assertTrue(all(o.needs_review and 'asr_review' in o.flags for o in out.orders))
    def test_duplicate_review(self):
        out=run_session_pipeline(*demo_inputs())
        duplicates=[o for o in out.orders if 'possible_duplicate' in o.flags]
        self.assertTrue(duplicates)
        self.assertTrue(all(o.needs_review for o in duplicates))
