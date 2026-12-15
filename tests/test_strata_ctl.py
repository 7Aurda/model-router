"""Окружение strata.cmd у любого пользователя Windows: общие — компоненты и образец пресета, личное STRATA — своё.

STRATA закрывает личные файлы (ключ, procs, runtime, пресет) на того, кто их записал, поэтому общая папка для них
не годится: под вторым пользователем STRATA не запускалась (15.12, вход Sedoy).
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import strata_ctl as C                                     # noqa: E402

SHARED = r"E:\AI_Engine\strata-shared"


class SharedEnv(unittest.TestCase):
    def test_only_components_are_shared(self):
        user = {"APPDATA": r"C:\Users\Sedoy\AppData\Roaming", "LOCALAPPDATA": r"C:\Users\Sedoy\AppData\Local"}
        with mock.patch.object(C, "STATE_ROOT", SHARED), mock.patch.dict(C.os.environ, user, clear=True):
            e = C.env()
        self.assertEqual(Path(e["STRATA_COMPONENTS_DIR"]), Path(SHARED) / "Strata" / "components")
        self.assertEqual(e["LOCALAPPDATA"], user["LOCALAPPDATA"])     # procs, runtime, ключ — у пользователя
        self.assertEqual(e["APPDATA"], user["APPDATA"])               # пресеты и профили — у пользователя
        self.assertNotIn("STRATA_PROFILE_DIR", e)

    def test_without_shared_root_env_is_untouched(self):
        user = {"APPDATA": r"C:\Users\User3\AppData\Roaming", "LOCALAPPDATA": r"C:\Users\User3\AppData\Local"}
        with mock.patch.object(C, "STATE_ROOT", ""), mock.patch.dict(C.os.environ, user, clear=True):
            e = C.env()
        self.assertEqual(e, user)


class SeedPreset(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shared = self.root / "shared"
        self.appdata = self.root / "Roaming"
        self.template = self.shared / "Strata" / "launch-presets" / "q4-iq4xs.json"
        self.own = self.appdata / "Strata" / "launch-presets" / "q4-iq4xs.json"

    def seed(self):
        with mock.patch.object(C, "STATE_ROOT", str(self.shared)), mock.patch.object(C, "PRESET", "q4-iq4xs"), \
                mock.patch.dict(C.os.environ, {"APPDATA": str(self.appdata)}, clear=True):
            return C.seed_preset()

    def test_new_user_gets_template(self):
        self.template.parent.mkdir(parents=True)
        self.template.write_text('{"name": "q4-iq4xs"}', encoding="utf-8")
        self.assertTrue(self.seed())
        self.assertEqual(self.own.read_text(encoding="utf-8"), '{"name": "q4-iq4xs"}')

    def test_own_preset_is_kept(self):
        self.template.parent.mkdir(parents=True)
        self.template.write_text('{"name": "q4-iq4xs", "v": "shared"}', encoding="utf-8")
        self.own.parent.mkdir(parents=True)
        self.own.write_text('{"name": "q4-iq4xs", "v": "own"}', encoding="utf-8")
        self.assertFalse(self.seed())
        self.assertIn('"own"', self.own.read_text(encoding="utf-8"))

    def test_no_template_no_copy(self):
        self.assertFalse(self.seed())
        self.assertFalse(self.own.exists())


if __name__ == "__main__":
    unittest.main()
