"""Сторож игр: что считается игрой, когда переключать режим, одна блокировка на машину."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "scripts"))
import game_guard as G                                     # noqa: E402

DIRS = [r"E:\Steam\steamapps\common", r"E:\Games"]
EXES = ["ManorLords.exe"]


class IsGame(unittest.TestCase):
    def test_exe_in_game_library_is_game(self):
        self.assertTrue(G.is_game(r"E:\Steam\steamapps\common\Manor Lords\ManorLords\Binaries\Win64\x.exe", DIRS, EXES))
        self.assertTrue(G.is_game(r"e:\games\Epic Games\Some\game.exe", DIRS, EXES))

    def test_named_game_anywhere_is_game(self):
        self.assertTrue(G.is_game(r"D:\Other\ManorLords.exe", DIRS, EXES))

    def test_desktop_apps_and_engines_are_not_games(self):
        for path in [r"C:\Windows\explorer.exe", r"E:\AI_Engine\strata\x86_64-cuda-cuda13\strata.exe",
                     r"C:\Users\User3\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe",
                     r"E:\Steam\steam.exe", r"E:\GamesBackup\x.exe"]:
            self.assertFalse(G.is_game(path, DIRS, EXES), path)


class Games(unittest.TestCase):
    """Случай 16.12: Sedoy играл в No Man's Sky, сторож User3 без прав администратора игры не видел —
    nvidia-smi показывает только процессы своего сеанса."""

    def proc(self, exe):
        p = mock.Mock()
        p.info = {"exe": exe}
        return p

    def test_game_in_other_session_is_seen(self):
        nms = r"E:\Steam\steamapps\common\No Man's Sky\Binaries\NMS.exe"
        own_session = [r"C:\Windows\explorer.exe"]                    # nvidia-smi: чужого сеанса нет
        all_sessions = [self.proc(r"C:\Windows\explorer.exe"), self.proc(nms), self.proc(None)]
        with mock.patch.object(G, "gpu_paths", lambda: own_session), \
                mock.patch.object(G, "GAME_DIRS", DIRS), mock.patch.object(G, "GAME_EXES", EXES), \
                mock.patch("psutil.process_iter", lambda attrs=None: iter(all_sessions)):
            self.assertEqual(G.games(), ["NMS.exe"])

    def test_no_game_anywhere(self):
        with mock.patch.object(G, "gpu_paths", lambda: [r"C:\Windows\explorer.exe"]), \
                mock.patch.object(G, "GAME_DIRS", DIRS), mock.patch.object(G, "GAME_EXES", EXES), \
                mock.patch("psutil.process_iter", lambda attrs=None: iter([self.proc(r"E:\Steam\steam.exe")])):
            self.assertEqual(G.games(), [])


class Target(unittest.TestCase):
    def test_game_switches_at_once(self):
        self.assertEqual(G.target("normal", ["x.exe"], 100, 100, calm_s=120), "game")

    def test_game_mode_holds_while_calm_period_runs(self):
        self.assertEqual(G.target("game", [], 100, 219, calm_s=120), "game")

    def test_normal_after_calm_period(self):
        self.assertEqual(G.target("game", [], 100, 220, calm_s=120), "normal")

    def test_no_game_ever_is_normal(self):
        self.assertEqual(G.target("normal", [], None, 5, calm_s=120), "normal")


class Lock(unittest.TestCase):
    def test_second_owner_waits(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(G, "LOCK", Path(d) / "guard.lock"):
            self.assertFalse(G.lock_busy())
            held = G.take_lock()
            try:
                self.assertTrue(G.lock_busy())
            finally:
                held.close()
            self.assertFalse(G.lock_busy())


class Launch(unittest.TestCase):
    def test_normal_launch_resets_game_cache(self):
        """Любой --set переписывает пресет: после игры кэш экспертов должен вернуться к «авто» явно."""
        calls = []
        with mock.patch.object(G.strata, "run", lambda args, **kw: calls.append(args) or mock.Mock(returncode=0)), \
                mock.patch.object(G.strata, "up", lambda: True):
            G.strata_launch("game")
            G.strata_launch("normal")
        self.assertIn(f"expert-cache={G.GAME_CACHE}", calls[0])
        self.assertIn("expert-cache=0", calls[1])


if __name__ == "__main__":
    unittest.main()
