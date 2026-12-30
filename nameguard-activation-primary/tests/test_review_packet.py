"""Only synthetic packets. Node, when present, runs the embedded validation logic."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_packet import build_html, write_form


def packet():
    return [{"case": f"H{i:02d}", "tool": "SQL", "excerpt": "I used\r\nMySQL to chart sales."}
            for i in range(1, 41)]


class FormTests(unittest.TestCase):
    def test_only_ordered_blind_inputs(self):
        rows = packet()
        for invalid in [rows[:-1], rows + rows[:1], rows[::-1], rows[:1] * 40,
                        dict(rows=rows), None]:
            with self.assertRaises(ValueError):
                build_html(invalid)
        for change in [dict(tool=None), dict(excerpt=" "), dict(prediction="hidden")]:
            with self.assertRaises(ValueError):
                build_html([{**rows[0], **change}, *rows[1:]])

    def test_escape_and_privacy(self):
        rows = packet()
        rows[0]["tool"] = "C# <b>&"
        rows[1]["excerpt"] = '</script><script>alert("bad")</script>\u2028🪴'
        form = build_html(rows)
        self.assertEqual(form.count("</script>"), 2)
        self.assertNotIn("<b>&", form)
        self.assertNotIn("<script>alert(", form)
        encoded = re.search(r'application/json">(.+?)</script>', form).group(1)
        self.assertEqual(json.loads(encoded), rows)
        self.assertIn("default-src 'none'", form)
        script = form.split("<script>")[1].split("</script>")[0]
        digest = b64encode(sha256(script.encode("utf-8")).digest()).decode("ascii")
        self.assertIn(f"script-src 'sha256-{digest}'", form)
        for bad in ["localStorage", "sessionStorage", "fetch(", "innerHTML", "XMLHttpRequest",
                    "indexedDB", "http://", "https://", " checked"]:
            self.assertNotIn(bad, form)

    def test_private_output_never_overwritten(self):
        with TemporaryDirectory() as directory:
            src = Path(directory, "packet.json")
            dst = Path(directory, "form.html")
            src.write_text(json.dumps(packet()), encoding="utf-8")
            write_form(src, dst)
            self.assertEqual(dst.stat().st_mode & 0o077, 0)
            self.assertEqual(dst.read_text(encoding="utf-8"), build_html(packet()))
            with self.assertRaises(FileExistsError):
                write_form(src, dst)

    @unittest.skipUnless(shutil.which("node"), "Requires Node for JavaScript checks")
    def test_export_and_draft(self):
        form = build_html(packet())
        script = form.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=script, text=True, check=True)
        setup = ("const assert = require('node:assert/strict');\n"
                 "const document = { getElementById: () => ({textContent:"
                 + json.dumps(json.dumps(packet())) + "}) };\n")
        tests = r"""
const states = rows.map(r => ({case:r.case, choice:"", quote:""}));
assert.equal(exactQuote({tool:"SQL", excerpt:"I used sql"}, "used sql"), "used sql");
assert.equal(finalAnswers(states), null);
const draft = {packet:packetId, states};
assert.deepEqual(readDraft(draft), states);
assert.throws(() => readDraft({...draft, packet:"wrong packet"}));
assert.throws(() => readDraft({...draft, states:states.slice(1)}));
assert.throws(() => readDraft({...draft, states:[...states].reverse()}));
states.forEach(s => s.choice = "review");
assert.deepEqual(Object.values(finalAnswers(states)), Array(40).fill(""));
states[0].choice = "support";
for (const bad of ["", "I used", "mysql", "I used MySQL", "I used SQL"]) {
  states[0].quote = bad;
  assert.equal(finalAnswers(states), null);
}
states[0].quote = "I used\nMySQL";
const answers = finalAnswers(states);
assert.deepEqual(Object.keys(answers), rows.map(r => r.case));
assert.equal(answers.H01, "I used\r\nMySQL");
assert.equal(answers.H40, "");
states[0].choice = "review";
assert.equal(finalAnswers(states).H01, "");
states[1].choice = "other";
assert.throws(() => readDraft(draft));
"""
        subprocess.run(["node"], input=setup + script.split("const byId")[0] + tests,
                       text=True, check=True)


if __name__ == "__main__":
    unittest.main()
