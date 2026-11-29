"""The optional serving plugin can be imported without the lab tools or GPU."""
from pathlib import Path
import subprocess
import sys
import unittest


ENTRY_DIR = Path(__file__).resolve().parents[1] / "experimental" / "vllm_metax_serving"


class TestServingRuntimeBoundary(unittest.TestCase):
    def test_runtime_does_not_import_offline_tools_or_gpu_before_registration(self):
        subprocess.run(
            [
                sys.executable, "-I", "-c",
                """import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])

class RuntimeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {
            'w8a8_checkpoint', 'w8a8_projection_overlay_build',
            'prefill_projection_probe', 'safetensors', 'torch', 'vllm',
        }
        if fullname.split('.')[0] in blocked:
            raise AssertionError(f'unexpected import during runtime bootstrap: {fullname}')

sys.meta_path.insert(0, RuntimeOnly())
from w8a8_projection_overlay import LOAD_FORMAT, register_vllm
assert LOAD_FORMAT == 'c500_projection_overlay' and callable(register_vllm)
""",
                str(ENTRY_DIR),
            ],
            check=True,
        )
