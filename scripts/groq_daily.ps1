# Daily run of the gpt-oss-120b API baseline (Phase 3), started by Windows Task Scheduler
# (task "Toolsmith Groq baseline"). Resumes where the last run stopped and quits when Groq's daily
# token quota is used up. The API key is read from .env by the runner; nothing secret is here.
# When every stage is done, the task disables itself.

$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Repo "results\baselines\gpt-oss-120b\daily_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))

Set-Location $Repo
$env:PYTHONIOENCODING = "utf-8"
"started $(Get-Date -Format o)" | Out-File -FilePath $Log -Encoding utf8
# Through cmd so the log stays UTF-8 (Windows PowerShell 5.1 redirection writes UTF-16).
$py = "$Repo\.venv\Scripts\python.exe"
cmd /c "`"$py`" -u -m toolsmith.eval.api_baseline --alias gpt-oss-120b --model openai/gpt-oss-120b >> `"$Log`" 2>&1"
$code = $LASTEXITCODE
"finished $(Get-Date -Format o) exit $code" | Out-File -FilePath $Log -Append -Encoding utf8

if ($code -eq 0) {
    # 0 = every stage done (2 = stopped at the daily quota; resume tomorrow).
    Disable-ScheduledTask -TaskName "Toolsmith Groq baseline" | Out-Null
    "all stages done; scheduled task disabled" | Out-File -FilePath $Log -Append -Encoding utf8
}
