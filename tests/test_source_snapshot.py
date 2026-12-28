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

    def test_export_cleanup_does_not_remove_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source.safetensors';out=root/'out.safetensors';replacement=root/'other.safetensors'
            modelio.write_safetensors(source,[('x','F32',[1],np.array([1.],dtype='<f4').tobytes())])
            modelio.write_safetensors(replacement,[('x','F32',[1],np.array([99.],dtype='<f4').tobytes())]);expected=replacement.read_bytes()
            writer=modelio.write_safetensors
            def replace_after_write(*args,**kwargs):
                receipt=writer(*args,**kwargs);os.replace(replacement,out);return receipt
            with patch.object(modelio,'write_safetensors',side_effect=replace_after_write):
                with self.assertRaisesRegex(ValueError,'changed immediately after publication'):surgery.apply_operations(source,[{'op':'zero','tensor':'x'}],out)
            self.assertEqual(out.read_bytes(),expected)
            self.assertFalse(Path(str(out)+'.manifest.json').exists())

    def test_direct_writer_and_surgery_reject_windows_alias_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source.safetensors';payload=[('x','F32',[1],np.array([1.],dtype='<f4').tobytes())]
            modelio.write_safetensors(source,payload)
            for name in ('base:stream.safetensors','NUL.safetensors','file.safetensors.'):
                out=root/name
                with self.assertRaisesRegex(ValueError,'Unsafe portable'):modelio.write_safetensors(out,payload)
                with self.assertRaisesRegex(ValueError,'Unsafe portable'):surgery.apply_operations(source,[{'op':'zero','tensor':'x'}],out)
