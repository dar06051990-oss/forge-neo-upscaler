import ast
import os
import unittest
from pathlib import Path
source = Path(__file__).resolve().parents[1] / "scripts/seedvr2_script.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_kandinsky_infotext")
ns = {"os": os}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
make = ns["_kandinsky_infotext"]

class MetadataTests(unittest.TestCase):
    def info(self, source=""):
        return make(source,"prompt","negative",123,(1080,1920),(2160,3840),
                    "model.safetensors","ae.safetensors",4,"fast",1,.25)

    def test_preserve_generation_params(self):
        src="original prompt\nNegative prompt: original negative\nSteps: 8, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Seed: 123, Size: 1080x1920, Model: MOSS"
        result=self.info(src)
        self.assertTrue(result.startswith("original prompt\nNegative prompt: original negative\nSteps: 8"))
        for field in ("Sampler: Euler","Schedule type: Simple","CFG scale: 1","Seed: 123","Size: 2160x3840","Model: MOSS","Kandinsky SR Input Size: 1080x1920","Kandinsky SR VAE: ae.safetensors","Kandinsky SR Tile Overlap: 25%"):
            self.assertIn(field,result.splitlines()[-1])
    def test_no_original_generation(self):
        result=self.info()
        self.assertTrue(result.startswith("prompt\nNegative prompt: negative\nSize: 2160x3840, Seed: 123"))
        self.assertNotIn("Steps:",result)
    def test_old_seed_first_metadata(self):
        result=self.info("old prompt\nNegative prompt: old negative\nSeed: 123, Size: 1080x1920, Model: old")
        self.assertTrue(result.splitlines()[-1].startswith("Size: 2160x3840, Seed: 123"))
        self.assertEqual(result.splitlines()[-1].count(", Size:"),0)

if __name__ == "__main__":
    unittest.main()
