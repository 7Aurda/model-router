# Ждёт, пока gemma4:26b пройдёт все 8 наборов, останавливает прогон (до qwen3.8) и запускает QAT.
$root = "D:\Work\Projects\model-router"; $dir = "$root\logs\inspect\stage1"
while ($true) {
  $done = @(Get-Content "$dir\progress.txt" -ErrorAction SilentlyContinue | Where-Object { $_ -match '\| gemma4:26b \|' }).Count
  if ($done -ge 8) { break }
  Start-Sleep 20
}
$old = Get-Content "$dir\pid.txt"
taskkill /T /F /PID $old | Out-Null
Get-Process inspect, python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$root\.venv\*" } | Stop-Process -Force
Add-Content "$dir\progress.txt" "$(Get-Date -Format HH:mm) | queue swap: qwen3.8 removed, starting gemma4:26b-a4b-it-qat"
$bash = "D:\WorkProg\Git\bin\bash.exe"
$p = Start-Process -FilePath $bash -ArgumentList '-lc','"cd /d/Work/Projects/model-router && bash bench/contest.sh 50 logs/inspect/stage1 gemma4:26b-a4b-it-qat >> logs/inspect/stage1/progress.txt 2>&1"' -WindowStyle Hidden -PassThru
$p.Id | Set-Content "$dir\pid.txt"
