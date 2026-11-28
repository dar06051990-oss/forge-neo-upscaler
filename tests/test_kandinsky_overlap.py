import ast
import math
import unittest
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "forge_neo_kandinsky.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "normalize_overlap")
ns = {"math": math}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
normalize = ns["normalize_overlap"]

class OverlapTest(unittest.TestCase):
    def test_percent_and_fraction(self):
        for value, expected in [(10,.1),(25,.25),(50,.5),(.1,.1),(.25,.25),(.5,.5),("30",.3)]:
            self.assertAlmostEqual(normalize(value),expected)
    def test_invalid_and_old_seedvr2_values(self):
        for value in (None,128,64,1,-1,0,100,"bad",float("nan"),float("inf")):
            self.assertEqual(normalize(value),.25)
    def test_checkpoint_default(self):
        self.assertEqual(normalize(None,.3),.3)
        self.assertEqual(normalize(None,128),.25)

if __name__ == "__main__":
    unittest.main()
