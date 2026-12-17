"""Одна копия start_stack на сеанс Windows: именованный мьютекс сеанса (без побочных эффектов при импорте).

Задача Планировщика «model-router stack» стоит на группу «Пользователи» и разрешает параллельные экземпляры: ручной
запуск поднимает копию в каждом открытом сеансе (случай 18.12). Мьютекс держится до конца процесса; Windows снимает
его и при падении процесса.
"""
import ctypes

SESSION_MUTEX = "Local\\model-router-stack"                # Local\ — своё имя в каждом сеансе Windows
ERROR_ALREADY_EXISTS = 183


def one_per_session(name=SESSION_MUTEX):
    """Хэндл мьютекса — эта копия в сеансе первая; None — копия уже работает. OSError — мьютекс создать не удалось
    (это не значит, что копия работает: вызывающий пишет причину и продолжает)."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, False, name)
    error = ctypes.get_last_error()
    if not handle:
        raise OSError(f"CreateMutexW не удался, код {error}")
    if error == ERROR_ALREADY_EXISTS:
        release(handle)
        return None
    return handle


def release(handle):
    ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(handle))
