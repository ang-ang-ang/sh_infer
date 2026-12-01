"""Tests for portable packaging and checksum verification; no real weights/GDK."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from .deploy.export_bundle import main as export, build_plan
from .deploy.check_deployment import verify_bundle


class DeploymentTests(unittest.TestCase):
    def fixture(self, base):
        root = Path(__file__).resolve().parent
        cfg = json.loads((root/'config.json').read_text(encoding='utf-8'))
        for key in ('project_root','norm_stats','prompt_embedding','data_path'):
            cfg['model'][key] = str((root/cfg['model'][key]).resolve())
        for key,name in (('checkpoint','transformer'),('base_model','base_model')):
            folder=base/'source'/name
            actual=folder/'vae' if key=='base_model' else folder
            actual.mkdir(parents=True)
            (actual/'config.json').write_text('{}')
            (actual/'test.safetensors').write_bytes(b'fixture-only-not-model-weights')
            cfg['model'][key]=str(folder)
        path=base/'fixture.json'
        path.write_text(json.dumps(cfg),encoding='utf-8')
        return path

    def test_plan_does_not_write_or_change_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);cfg=self.fixture(base);output=base/'bundle'
            with contextlib.redirect_stdout(io.StringIO()):export(['--config',str(cfg),'--output',str(output)])
            self.assertFalse(output.exists())
            portable,entries=build_plan(cfg)
            self.assertEqual(portable['robot']['emergency_stop']['status'],'pending')
            self.assertFalse(portable['robot']['emergency_stop']['verified'])
            self.assertEqual(portable['model']['data_path'],'assets/data_contract')
            self.assertTrue(all('/__pycache__/' not in p and '/runs/' not in p for p in entries))

    def test_copy_checksums_and_corruption_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);cfg=self.fixture(base);output=base/'bundle'
            with contextlib.redirect_stdout(io.StringIO()):
                export(['--config',str(cfg),'--output',str(output),'--copy','--sha256'])
                verify_bundle(output/'sh_infer')
            portable=json.loads((output/'sh_infer/config.json').read_text(encoding='utf-8'))
            self.assertEqual(portable['model']['checkpoint'],'model_weights/sh_step20000/transformer')
            self.assertTrue((output/'sh_infer/assets/data_contract/meta/info.json').is_file())
            weight=output/'sh_infer/model_weights/sh_step20000/transformer/test.safetensors'
            data=weight.read_bytes();weight.write_bytes(b'x'*len(data))
            with self.assertRaisesRegex(ValueError,'Checksum mismatch'):verify_bundle(output/'sh_infer')

    def test_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);cfg=self.fixture(base);output=base/'bundle';output.mkdir()
            marker=output/'keep.txt';marker.write_text('user data')
            with self.assertRaises(FileExistsError):export(['--config',str(cfg),'--output',str(output),'--copy'])
            self.assertEqual(marker.read_text(),'user data')

    def test_incomplete_marker_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'No successful'):verify_bundle(Path(tmp))


if __name__=='__main__':unittest.main()
