# Автозапуск связки «судья → STRATA → маршрутизатор» при входе в Windows (задача Планировщика).
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1            поставить или обновить
#   powershell -ExecutionPolicy Bypass -File scripts\install_autostart.ps1 -Remove    убрать
#
# Задача запускает scripts\start_stack.py через pythonw.exe (без окна) от имени текущего пользователя через
# 30 с после входа; журнал — logs\stack.txt. Без ограничения по времени: маршрутизатор — долгоживущий сервер.
param([switch]$Remove)

$Name = "model-router stack"
$Root = Split-Path -Parent $PSScriptRoot

if ($Remove) {
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false -ErrorAction SilentlyContinue
    "Задача '$Name' удалена"
    return
}

$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$Script = Join-Path $Root "scripts\start_stack.py"
foreach ($p in $Pythonw, $Script) { if (-not (Test-Path $p)) { throw "нет файла: $p" } }

$User = "$env:USERDOMAIN\$env:USERNAME"
$Action = New-ScheduledTaskAction -Execute $Pythonw -Argument "`"$Script`"" -WorkingDirectory $Root
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $User
$Trigger.Delay = "PT30S"
$Settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -StartWhenAvailable
$Principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $Name -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal `
    -Description "model-router: судья clef в Ollama, затем STRATA, затем маршрутизатор на 127.0.0.1:4000" -Force | Out-Null
"Задача '$Name' поставлена: вход $User, через 30 с, $Pythonw $Script"
