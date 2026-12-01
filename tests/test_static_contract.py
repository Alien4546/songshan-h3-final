"""Platform-independent checks; these do not stand in for the full DCU run."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run


class StaticContract(unittest.TestCase):
    def test_official_source_and_input_hashes(self):
        run.integrity(False)
        self.assertEqual(run.CONFIG['official_spec'],{'width':768,'height':928,'steps':50,'num_frames':124,'seed':42,'fps':24})

    def test_selected_numerical_kernels_match_successful_run(self):
        historical=json.loads((ROOT/'evidence/historical_integration_audit.json').read_text())
        manifest=json.loads((run.BUILD/'manifest.json').read_text())
        self.assertEqual(run.sha(ROOT/run.CONFIG['d128_target']),historical['candidate_target_sha256'])
        self.assertEqual(run.sha(run.BUILD/manifest['libraries']['d64']['path']),historical['vae_candidate_sha256'])
        for key,item in manifest['libraries'].items():
            path=(run.BUILD/item['path']).resolve()
            self.assertTrue(path.is_relative_to(run.BUILD.resolve()))
            self.assertEqual(run.sha(path),item['sha256'])

    def test_host_adapter_code_preserved_and_origin_path_used(self):
        proof=json.loads((ROOT/'evidence/adapter_relocation.json').read_text())
        path=run.BUILD/'aot/attention128/libh3_bm128_model_adapter.so'
        data=path.read_bytes();offset=struct.unpack_from('<Q',data,32)[0]
        size,count=struct.unpack_from('<HH',data,54)
        hashes=[]
        for i in range(count):
            values=struct.unpack_from('<IIQQQQQQ',data,offset+i*size)
            if values[0]==1 and values[1]&1:
                hashes.append(hashlib.sha256(data[values[2]:values[2]+values[5]]).hexdigest())
        self.assertEqual(hashes,proof['executable_segment_sha256'])
        self.assertEqual(run.sha(path),proof['after_sha256'])
        self.assertIn(b'$ORIGIN\0',data)
        self.assertTrue(all('h3-finals-recovery' not in name for name in proof['needed']))

    def test_runtime_helper_changed_only_selected_symbol_lookup(self):
        old=(ROOT/'sources/InfiniLM-run_fl2va.base.py').read_text(encoding='utf-8')
        current=(run.RUNTIME/'InfiniLM-offline/examples/songshan_h3/run_fl2va.py').read_text(encoding='utf-8')
        expected=old.replace('launch = library.launch_h3_nt_mha_bf16_d64_fp32math',
            'launch = getattr(library, "launch_" + Path(path).stem)',1)
        self.assertEqual(current,expected)

    def test_official_argument_guard_rejects_reduced_workload(self):
        helper=run.load_helper();entry=run.RUNTIME/'InfiniLM-offline/examples/minimax_h3.py'
        base=['--model-path','/official/model','--first-frame',str(run.RUNTIME/'Golde33443.jpg'),
            '--text','A dog falls asleep','--output','test.mp4']
        accepted,audit=helper.enforce_official_generation(entry,base)
        self.assertEqual(audit['official_generation_spec'],{k:v for k,v in run.SPEC.items() if k!='fps'})
        for flag,value in (('--steps','10'),('--width','576'),('--height','384'),('--num-frames','16'),('--seed','0')):
            with self.assertRaises(ValueError):helper.enforce_official_generation(entry,base+[flag,value])

    def test_static_validation_imports_no_native_or_torch(self):
        result=subprocess.run([sys.executable,str(ROOT/'run.py'),'--validate-only'],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('H3_PUBLIC_STATIC_VALIDATION_PASS',result.stdout)

    def test_personal_environment_paths_are_not_inherited(self):
        old='/public/home/someone/h3-finals-recovery/old-private-runtime'
        with patch.dict(os.environ,{'PYTHONPATH':old,'LD_LIBRARY_PATH':old}),patch.object(run.importlib.util,'find_spec',return_value=None):
            env=run.runtime_env()
        self.assertNotIn(old,env['PYTHONPATH'])
        self.assertNotIn(old,env['LD_LIBRARY_PATH'])
        self.assertIn(str(run.RUNTIME/'deps/support_v1'),env['PYTHONPATH'])
        self.assertNotIn('triton351',env['PYTHONPATH'])


if __name__=='__main__':unittest.main(verbosity=2)
