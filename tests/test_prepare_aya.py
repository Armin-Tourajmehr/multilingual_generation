"""Offline checks for Aya Collection language supplements."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from datasets import Dataset

from scripts import prepare_aya
from src.config import load_config
from src.data import validate_aya_files


class PrepareAyaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "configs/config.yaml")
        self.cfg["languages"] = ["ar", "el", "et"]
        self.cfg["language_names"] = {"ar": "Arabic", "el": "Greek", "et": "Estonian"}
        self.cfg["data"]["root_dir"] = str(self.root)
        self.cfg["data"]["max_samples_per_language"] = 2
        self.primary = Dataset.from_list([
            {"inputs": "Arabic prompt", "targets": "A", "language": "Standard Arabic", "language_code": "arb"},
            {"inputs": "Dialect", "targets": "D", "language": "Moroccan Arabic", "language_code": "ary"},
            {"inputs": "Greek prompt", "targets": "G", "language": "Greek", "language_code": "ell"},
        ])

    @staticmethod
    def collection_rows():
        for index, text in enumerate(["", None, "   ", "Estonian A", "Estonian B", "Estonian C"]):
            yield {"id": index, "inputs": text, "targets": "Answer", "language": "est"}

    def load_dataset(self, name, *args, **kwargs):
        if name == prepare_aya.COLLECTION_DATASET:
            self.assertEqual(args, ("estonian",))
            self.assertEqual(kwargs, {"split": "train", "streaming": True})
            stream = mock.Mock()
            stream.shuffle.return_value = self.collection_rows()
            self.collection_stream = stream
            return stream
        self.assertEqual(name, "CohereLabs/aya_dataset")
        return self.primary

    def prepare(self):
        with mock.patch.object(prepare_aya, "load_config", return_value=self.cfg), \
             mock.patch.object(prepare_aya, "load_dataset", side_effect=self.load_dataset) as load, \
             mock.patch("sys.argv", ["prepare_aya.py"]):
            prepare_aya.main()
        return load

    def read_csv(self, name):
        with (self.root / name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_supplement_is_capped_reproducible_and_usable_by_pipeline(self):
        self.prepare()
        self.collection_stream.shuffle.assert_called_once_with(seed=42, buffer_size=10000)
        first = (self.root / "et.csv").read_bytes()
        rows = self.read_csv("et.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["sample_id"] for row in rows], ["1", "2"])
        self.assertEqual({row["final_language_code"] for row in rows}, {"et"})
        self.assertEqual({row["source_dataset"] for row in rows}, {prepare_aya.COLLECTION_DATASET})
        self.assertEqual({row["source_config"] for row in rows}, {"estonian"})
        self.assertEqual({row["source_split"] for row in rows}, {"train"})
        self.assertTrue({row["source_id"] for row in rows} <= {"3", "4", "5"})
        self.assertEqual(self.read_csv("ar.csv")[0]["inputs"], "Arabic prompt")
        self.assertNotIn("source_dataset", self.read_csv("ar.csv")[0])
        self.assertEqual(self.read_csv("el.csv")[0]["inputs"], "Greek prompt")
        summary = {row["language_code"]: row for row in self.read_csv("aya_language_dataset_summary.csv")}
        self.assertEqual(summary["et"]["num_samples"], "2")
        self.assertEqual(summary["el"]["source_dataset"], "CohereLabs/aya_dataset")
        self.assertEqual(validate_aya_files(self.cfg)["num_samples"].tolist(), [1, 1, 2])
        self.prepare()
        self.assertEqual((self.root / "et.csv").read_bytes(), first)

    def test_collection_is_loaded_only_when_estonian_is_missing_and_requested(self):
        self.cfg["languages"] = ["ar", "el"]
        self.cfg["language_names"].pop("et")
        self.assertEqual(self.prepare().call_count, 1)
        self.cfg["languages"].append("et")
        self.cfg["language_names"]["et"] = "Estonian"
        self.primary = Dataset.from_list(self.primary.to_list() + [
            {"inputs": "Existing Estonian", "targets": "E", "language": "Estonian", "language_code": "est"},
        ])
        self.assertEqual(self.prepare().call_count, 1)
        self.assertEqual(self.read_csv("et.csv")[0]["inputs"], "Existing Estonian")

    def test_empty_collection_fails_before_existing_outputs_are_rewritten(self):
        path = self.root / "ar.csv"
        path.write_text("Previous output")
        empty = mock.Mock()
        empty.shuffle.return_value = iter([])
        with mock.patch.object(prepare_aya, "load_config", return_value=self.cfg), \
             mock.patch.object(prepare_aya, "load_dataset", side_effect=[self.primary, empty]), \
             mock.patch("sys.argv", ["prepare_aya.py"]), \
             self.assertRaisesRegex(RuntimeError, "no usable Estonian"):
            prepare_aya.main()
        self.assertEqual(path.read_text(), "Previous output")

    def test_collection_rejects_wrong_language_and_missing_fields(self):
        for row, message in (
            ({"id": 1, "inputs": "Hello", "targets": "X", "language": "eng"}, "Unexpected language"),
            ({"inputs": "Hello", "language": "est"}, "missing required fields"),
        ):
            with self.subTest(row=row):
                stream = mock.Mock()
                stream.shuffle.return_value = iter([row])
                with mock.patch.object(prepare_aya, "load_dataset", return_value=stream), \
                     self.assertRaisesRegex(ValueError, message):
                    prepare_aya._load_collection_language("et", "Estonian", 2, 42)

    def test_greek_and_estonian_codes_work_without_optional_mapping_lookup(self):
        with mock.patch.dict("sys.modules", {"pycountry": None}):
            for code in ("ell", "gre", "el"):
                self.assertEqual(prepare_aya._map_aya_language_code(code), "el")
            for code in ("est", "et"):
                self.assertEqual(prepare_aya._map_aya_language_code(code), "et")
            for code in ("isl", "ice", "is"):
                self.assertEqual(prepare_aya._map_aya_language_code(code), "is")
            for code in ("nor", "no"):
                self.assertEqual(prepare_aya._map_aya_language_code(code), "no")
            self.assertEqual(prepare_aya._map_aya_language_code("swe"), "sv")
            self.assertEqual(prepare_aya._map_aya_language_code("dan"), "da")

    def test_nordic_config_exports_both_supplements_alongside_primary_languages(self):
        self.cfg["languages"] = ["sv", "no", "is", "da"]
        self.cfg["language_names"] = {"sv": "Swedish", "no": "Norwegian", "is": "Icelandic", "da": "Danish"}
        self.primary = Dataset.from_list([
            {"inputs": "Swedish prompt", "targets": "S", "language": "Swedish", "language_code": "swe"},
            {"inputs": "Danish prompt", "targets": "D", "language": "Danish", "language_code": "dan"},
        ])
        def load(name, *args, **kwargs):
            if name != prepare_aya.COLLECTION_DATASET:
                return self.primary
            subset = args[0]
            code = {"icelandic": "isl", "norwegian": "nor"}[subset]
            self.assertEqual(kwargs, {"split": "train", "streaming": True})
            stream = mock.Mock()
            stream.shuffle.return_value = iter([
                {"id": 1, "inputs": f"{subset} A", "targets": "A", "language": code},
                {"id": 2, "inputs": f"{subset} B", "targets": "B", "language": code},
            ])
            return stream
        with mock.patch.object(prepare_aya, "load_config", return_value=self.cfg), \
             mock.patch.object(prepare_aya, "load_dataset", side_effect=load) as fetch, \
             mock.patch("sys.argv", ["prepare_aya.py"]):
            prepare_aya.main()
        self.assertEqual([call.args[1] for call in fetch.call_args_list if len(call.args) > 1],
                         ["norwegian", "icelandic"])
        for language, subset in (("no", "norwegian"), ("is", "icelandic")):
            rows = self.read_csv(f"{language}.csv")
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["final_language_code"] for row in rows}, {language})
            self.assertEqual({row["source_config"] for row in rows}, {subset})
        self.assertEqual(self.read_csv("sv.csv")[0]["inputs"], "Swedish prompt")
        self.assertEqual(self.read_csv("da.csv")[0]["inputs"], "Danish prompt")
        self.assertEqual(validate_aya_files(self.cfg)["num_samples"].tolist(), [1, 2, 2, 1])


if __name__ == "__main__":
    unittest.main()
