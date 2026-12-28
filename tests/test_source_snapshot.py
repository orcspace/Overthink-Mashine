import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from overthink import modelio,surgery

class ExportSnapshotTest(unittest.TestCase):
    def test_same_size_source_change_with_restored_mtime_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'source.safetensors'; out=Path(folder)/'edit.safetensors'
            modelio.write_safetensors(p,[('x','F32',[1],np.array([1.],dtype='<f4').tobytes())])
            writer=modelio.write_safetensors;st=p.stat();offset=modelio.inspect_model(p)['tensors'][0]['data_offset']
            def concurrent(*args,**kwargs):
                r=writer(*args,**kwargs)
                with p.open('r+b') as f:f.seek(offset);f.write(np.array([2.],dtype='<f4').tobytes())
                os.utime(p,ns=(st.st_atime_ns,st.st_mtime_ns));return r
            with patch.object(modelio,'write_safetensors',side_effect=concurrent):
                with self.assertRaisesRegex(ValueError,'changed during export'):surgery.apply_operations(p,[{'op':'zero','tensor':'x'}],out)
            self.assertFalse(out.exists());self.assertFalse(Path(str(out)+'.manifest.json').exists())
    def test_changed_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'source.safetensors';out=root/'edit.safetensors';cfg=root/'config.json'
            cfg.write_text(json.dumps({'hidden_size':1}));modelio.write_safetensors(p,[('x','F32',[1],np.array([1.],dtype='<f4').tobytes())])
            writer=modelio.write_safetensors
            def concurrent(*args,**kwargs):
                r=writer(*args,**kwargs);cfg.write_text(json.dumps({'hidden_size':2}));return r
            with patch.object(modelio,'write_safetensors',side_effect=concurrent):
                with self.assertRaisesRegex(ValueError,'changed during export'):surgery.apply_operations(p,[{'op':'zero','tensor':'x'}],out)
            self.assertFalse(out.exists())
