import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]

def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)

class ModelFolders(unittest.TestCase):
    def test_root_and_linked_subfolders(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "Upscaler"
            root.mkdir()
            seed = Path(temp) / "external_seed"
            ksr = Path(temp) / "external_ksr"
            seed.mkdir()
            ksr.mkdir()
            (root / "seedvr2").symlink_to(seed, target_is_directory=True)
            (root / "kandinskysr").symlink_to(ksr, target_is_directory=True)
            dit = "seedvr2_ema_7b-Q4_K_M.gguf"
            vae = "ema_vae_fp16.safetensors"
            kd = "kandinsky_image_sr_2.0_int8_convrot.safetensors"
            kv = "ae.safetensors"
            for directory, name in [(seed, dit), (seed, vae), (ksr, kd), (ksr, kv),
                                    (root, "seedvr2_ema_3b.safetensors")]:
                (directory / name).touch()
            ns = dict(os=os, MODEL_DIR=str(root), LEGACY_SEED_DIRS=())
            load_functions(ROOT / "scripts/seedvr2_script.py",
                {"_engine_dirs", "_model_files", "_seed_choices", "_kandinsky_choices"}, ns)
            d, v = ns["_seed_choices"]()
            self.assertEqual(set(d), {dit, "seedvr2_ema_3b.safetensors"})
            self.assertEqual(v, [vae])
            reg = SimpleNamespace(EXTENSIONS=(".safetensors",), scan_image_sr_models=lambda: {}, scan_image_vae_models=lambda: {})
            d, v = ns["_kandinsky_choices"](reg)
            self.assertEqual(set(d), {kd})
            self.assertEqual(set(v), {kv})
            self.assertTrue(os.path.samefile(d[kd], ksr / kd))
            ns = dict(os=os, Optional=__import__("typing").Optional, get_script_directory=lambda: temp,
                      get_all_model_files=lambda: {}, get_base_cache_dir=lambda: temp)
            load_functions(ROOT / "src/utils/constants.py", {"find_model_file"}, ns)
            self.assertTrue(os.path.samefile(ns["find_model_file"](dit, str(root)), seed / dit))
            self.assertTrue(os.path.samefile(ns["find_model_file"](vae, str(root)), seed / vae))

if __name__ == "__main__":
    unittest.main()
