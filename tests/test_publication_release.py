import unittest
from tools.prepare_publication_release import safe_relative, forbidden, info, exact
from pathlib import Path
from tempfile import TemporaryDirectory

class PublicationReleaseTests(unittest.TestCase):
    def test_relative_path(self):
        self.assertEqual(safe_relative("src/outputs/result.csv"), "src/outputs/result.csv")
        for value in ("", "../outside", "/absolute", "C:/file", "a/../file", "a\\file"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                safe_relative(value)

    def test_no_raw_data_or_private_state(self):
        for value in ("AGENTS.md", "PLAN_STATUS.md", "plan-for-julio.md",
                      "src/datasets/example/data.csv",
                      "src/outputs/leakage/train_only_revision/tasks/fit/arrays.npz",
                      ".venv/Scripts/python.exe", ".git/config"):
            self.assertTrue(forbidden(value))
        self.assertFalse(forbidden("src/datasets/example/README.md"))
        self.assertFalse(forbidden("src/outputs/leakage/train_only_revision/results/metafeatures.csv"))

    def test_byte_preservation(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "data.csv"
            p.write_bytes(b"a,b\r\n1,2\r\n")
            expected = info(p)
            exact(p, expected)
            p.write_bytes(b"a,b\n1,2\n")
            with self.assertRaises(ValueError):
                exact(p, expected)

if __name__ == "__main__":
    unittest.main()
