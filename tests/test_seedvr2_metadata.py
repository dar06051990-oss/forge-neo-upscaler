import ast
import os
import unittest
from pathlib import Path
source = Path(__file__).resolve().parents[1] / "scripts/seedvr2_script.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_seedvr2_infotext")
ns = {"os": os}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
make = ns["_seedvr2_infotext"]

class SeedMetadataTests(unittest.TestCase):
    def info(self, src=""):
        return make(src,"prompt","negative",456,(1080,1920),(2160,3840),"seedvr2.gguf","ema_vae_fp16.safetensors",2160)
    def test_preserve_source(self):
        src="source prompt\nNegative prompt: source negative\nSteps: 8, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Seed: 123, Size: 1080x1920, Model: MOSS"
        result=self.info(src)
        self.assertTrue(result.startswith("source prompt\nNegative prompt: source negative\nSteps: 8"))
        for item in ("Seed: 123","SeedVR2 Seed: 456","Model: MOSS","Size: 2160x3840","SeedVR2 Input Size: 1080x1920","SeedVR2 VAE: ema_vae_fp16.safetensors","Sampler: Euler","CFG scale: 1"):
            self.assertIn(item,result.splitlines()[-1])
    def test_plain_input_no_fake_settings(self):
        result=self.info()
        self.assertTrue(result.startswith("prompt\nNegative prompt: negative\nSize: 2160x3840, Seed: 456"))
        self.assertNotIn("Steps:",result)
    def test_legacy_seed_first(self):
        result=self.info("old prompt\nNegative prompt: old negative\nSeed: 123, Size: 1080x1920, Model: old")
        self.assertTrue(result.splitlines()[-1].startswith("Size: 2160x3840, Seed: 123"))
        self.assertEqual(result.splitlines()[-1].count(", Size:"),0)
    def test_no_prompt(self):
        result=make("","", "",0,(64,64),(128,128),"dit","vae",128)
        self.assertTrue(result.startswith("Size: 128x128, Seed: 0"))
if __name__ == "__main__":
    unittest.main()
