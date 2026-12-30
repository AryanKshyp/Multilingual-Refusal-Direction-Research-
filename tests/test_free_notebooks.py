"""Exercise hardware guards and all notebook routing without network access."""
import ast
import json
import unittest
from pathlib import Path

from speech_refusal.workstream_b.model import MODELS


class FreeNotebookTest(unittest.TestCase):
    def test_routing(self):
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        for filename, backend in (("Colab_3B","omni3"),("Kaggle_7B","omni")):
            nb = json.loads((folder/(filename+".ipynb")).read_text(encoding="utf8"))
            code = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertEqual(len(code), 6)
            for cell in code:
                compile("".join(cell["source"]), cell["id"], "exec")
                self.assertFalse(cell["outputs"])
                self.assertIsNone(cell["execution_count"])
            config = ast.parse("".join(code[0]["source"]))
            constants = {n.targets[0].id: n.value.value for n in config.body
                         if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)}
            self.assertEqual(constants["STAGE"], "paired")
            self.assertEqual(constants["BACKEND"],backend)
            self.assertEqual((constants["MODEL_ID"],constants["MODEL_REVISION"]),MODELS[backend])
            self.assertRegex(constants["CODE_VERSION"], "^[a-f0-9]{40}$")
            layout = ast.parse("".join(code[1]["source"])).body[0]
            self.assertEqual(layout.name, "choose_layout")
            env = {}
            exec(compile(ast.Module(body=[layout],type_ignores=[]),"layout","exec"),env)
            choose = env["choose_layout"]
            self.assertFalse(choose([14500],True))
            self.assertTrue(choose([14500,14500],False))
            self.assertFalse(choose([38500],False))
            for memory, small in [([],True),([6000],True),([14500],False),([14500,7000],False)]:
                with self.assertRaises(RuntimeError):
                    choose(memory,small)
