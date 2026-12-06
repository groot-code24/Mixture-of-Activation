# Lightweight resource monitor for a training queue (one sample / interval; negligible CPU).
#   powershell -File scripts\monitor_training.ps1 -QueuePid 1234 -Out results\main_qa_monitor.csv
param([int]$QueuePid, [string]$Out, [int]$Seconds = 300)
"time,run_id,pid,rss_mb,peak_rss_mb,cpu_s,last_step,free_disk_gb" | Out-File -Encoding utf8 $Out
while (Get-Process -Id $QueuePid -ErrorAction SilentlyContinue) {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'train\.py' -and $_.CommandLine -match 'resolved\\(\w+)\.yaml' }
    foreach ($p in $procs) {
        $null = $p.CommandLine -match 'resolved\\(\w+)\.yaml'; $run = $Matches[1]
        $gp = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
        if (-not $gp -or $gp.WorkingSet64 -lt 50MB) { continue }   # skip the venv launcher stub
        $log = "results\runs\$run\train_log.jsonl"; $step = ""
        if (Test-Path $log) { $last = Get-Content $log -Tail 1; if ($last -match '"step": (\d+)') { $step = $Matches[1] } }
        $free = [math]::Round((Get-PSDrive D).Free / 1GB, 1)
        "{0},{1},{2},{3},{4},{5},{6},{7}" -f (Get-Date -Format s), $run, $p.ProcessId,
            [math]::Round($gp.WorkingSet64 / 1MB), [math]::Round($gp.PeakWorkingSet64 / 1MB),
            [math]::Round($gp.CPU), $step, $free | Out-File -Append -Encoding utf8 $Out
    }
    Start-Sleep -Seconds $Seconds
}
