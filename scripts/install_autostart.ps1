# Автозапуск связки (сторож игр + маршрутизатор) при входе в Windows (задача Планировщика).
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1              вход ЛЮБОГО пользователя
#                                                                                       (нужен PowerShell от администратора)
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1 -CurrentUser  только вход текущего пользователя
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1 -OllamaEnv    ещё и переменные Ollama
#                                                                                       текущему пользователю (модели на E:)
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1 -Remove       убрать задачу
#
# Задача запускает scripts\start_stack.py через pythonw.exe (без окна) в сессии вошедшего через 30 с после входа;
# журнал — logs\stack.txt. Сторож внутри один на машину (блокировка в общей папке STRATA), маршрутизатор —
# у того, кто первым занял порт 4000. Без ограничения по времени: это долгоживущие процессы.
# Перезапуск — scripts\restart_stack.ps1, не ручной запуск задачи: задача на группу поднимает копию в каждом сеансе.
param([switch]$Remove, [switch]$CurrentUser, [switch]$OllamaEnv)

$Name = "model-router stack"
$Root = Split-Path -Parent $PSScriptRoot

if ($Remove) {
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    "Задача '$Name' удалена"
    return
}

if ($OllamaEnv) {
    # Ollama ищет модели в профиле пользователя; у всех — одна папка на E:, в памяти — одна модель за раз
    [Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "E:\AI_Engine\ollama\models", "User")
    [Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
    "Переменные Ollama заданы пользователю $env:USERNAME: перезапустите Ollama (или войдите заново)"
}

$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$Script = Join-Path $Root "scripts\start_stack.py"
foreach ($p in $Pythonw, $Script) { if (-not (Test-Path $p)) { throw "нет файла: $p" } }

$Action = New-ScheduledTaskAction -Execute $Pythonw -Argument "`"$Script`"" -WorkingDirectory $Root
$Settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances Parallel -StartWhenAvailable
if ($CurrentUser) {
    $Who = "$env:USERDOMAIN\$env:USERNAME"
    $Trigger = New-ScheduledTaskTrigger -AtLogOn -User $Who
    $Principal = New-ScheduledTaskPrincipal -UserId $Who -LogonType Interactive -RunLevel Limited
} else {
    $Who = "любого пользователя"
    $Trigger = New-ScheduledTaskTrigger -AtLogOn
    $Principal = New-ScheduledTaskPrincipal -GroupId "S-1-5-32-545" -RunLevel Limited     # BUILTIN\Users
}
$Trigger.Delay = "PT30S"

Register-ScheduledTask -TaskName $Name -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal `
    -Description "model-router: сторож игр (судья clef, STRATA, игровой режим) и маршрутизатор на 127.0.0.1:4000" -Force | Out-Null
"Задача '$Name' поставлена: вход $Who, через 30 с, $Pythonw $Script"
