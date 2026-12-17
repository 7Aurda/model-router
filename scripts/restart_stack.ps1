# Перезапуск связки (сторож игр + маршрутизатор) в СВОЁМ сеансе Windows — например, чтобы маршрутизатор взял новый код.
#
#   powershell -ExecutionPolicy Bypass -File scripts\restart_stack.ps1
#
# Не запускайте для этого задачу Планировщика «model-router stack»: она стоит на группу «Пользователи» и поднимает
# копию в КАЖДОМ открытом сеансе (случай 18.12: вторая копия у Sedoy и гонка за замок связки).
#
# Порядок:
#   1. Если STRATA запущена из своего сеанса — останавливает её и выгружает судью (start_stack.py stop). Иначе
#      STRATA пережила бы своего сторожа, и сторож другого сеанса, взяв замок, не смог бы поднять свою: порт 8090
#      занят (случай 18.12). Связкой другого сеанса скрипт не управляет.
#   2. Останавливает копии scripts\start_stack.py только своего сеанса (чужие сеансы не трогает).
#   3. Запускает новую копию без окна (журнал — logs\stack.txt) и ждёт, пока маршрутизатор ответит.
param([int]$WaitS = 600)

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Pythonw = Join-Path $Root ".venv\Scripts\pythonw.exe"
$Script = Join-Path $Root "scripts\start_stack.py"
$Session = (Get-Process -Id $PID).SessionId

function Get-RouterSession {
    $c = Get-NetTCPConnection -LocalPort 4000 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { (Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue).SessionId }
}

$copies = @(Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' OR Name='python.exe'" |
    Where-Object { $_.SessionId -eq $Session -and $_.CommandLine -like "*start_stack.py*" -and $_.CommandLine -notlike "* stop*" })
$strataHere = @(Get-Process -Name strata -ErrorAction SilentlyContinue | Where-Object { $_.SessionId -eq $Session })
$routerBefore = Get-RouterSession
if ($null -ne $routerBefore -and $routerBefore -ne $Session) {
    "Маршрутизатор работает в другом сеансе ($routerBefore): перезапуск здесь его не обновит — нужен этот скрипт там."
}

"Сеанс $Session`: копий start_stack — $($copies.Count), STRATA своего сеанса — $(if ($strataHere) { 'да' } else { 'нет' })"
# STRATA гасится ДО остановки копий: пока жив свой сторож, замок у него, и сторож другого сеанса не возьмёт связку
# при занятом порте 8090. Свой сторож поднимет STRATA заново лишь после 3 пустых проверок (~30 с), а копии
# останавливаются через секунды.
if ($strataHere) {
    & $Python $Script stop
}
foreach ($p in $copies) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
if ($copies) { "Остановлены копии: $(($copies | ForEach-Object ProcessId) -join ', ')" }

Start-Process -FilePath $Pythonw -ArgumentList "`"$Script`"" -WorkingDirectory $Root
"Новая копия запущена; жду маршрутизатор до $WaitS с"

$deadline = (Get-Date).AddSeconds($WaitS)
$started = Get-Date
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 5
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:4000/v1/models" -TimeoutSec 5 | Out-Null
        $where = Get-RouterSession
        "Маршрутизатор отвечает через $([int]((Get-Date) - $started).TotalSeconds) с (сеанс $where)"
        return
    } catch { }
}
"Маршрутизатор не ответил за $WaitS с — смотрите logs\stack.txt"
exit 1
