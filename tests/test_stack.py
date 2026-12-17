"""Автозапуск связки: одна копия start_stack на сеанс Windows (scripts/session_lock.py).

Случай 18.12: ручной запуск задачи Планировщика (группа «Пользователи», параллельные экземпляры) поднял копию
и в сеансе Sedoy, где уже работала своя, — две копии в одном сеансе и гонка за замок связки."""
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import session_lock as L                                   # noqa: E402

PROBE = """
import sys
sys.path.insert(0, r"{scripts}")
import session_lock as L
print("first" if L.one_per_session(r"{name}") else "busy")
"""


def probe(name):
    return subprocess.run([sys.executable, "-c", PROBE.format(scripts=ROOT / "scripts", name=name)],
                          capture_output=True, text=True, timeout=60)


class OnePerSession(unittest.TestCase):
    def test_second_copy_in_same_session_is_refused(self):
        name = "Local\\model-router-test-" + uuid.uuid4().hex
        held = L.one_per_session(name)
        self.assertTrue(held)
        try:
            other = probe(name)
            self.assertEqual(other.stdout.strip(), "busy", other.stderr[-500:])
        finally:
            L.release(held)
        again = probe(name)
        self.assertEqual(again.stdout.strip(), "first", again.stderr[-500:])

    def test_failure_is_not_busy(self):
        """Мьютекс не создан — это ошибка, а не «копия уже работает»: иначе связка молча не стартует."""
        fake = mock.Mock()
        fake.CreateMutexW.return_value = None
        with mock.patch("ctypes.WinDLL", return_value=fake), mock.patch("ctypes.get_last_error", return_value=5):
            with self.assertRaises(OSError):
                L.one_per_session("Local\\model-router-test-fail")


if __name__ == "__main__":
    unittest.main()
