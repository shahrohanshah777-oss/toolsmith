# Daily run of the Groq API baselines (Phase 3) and the SFT-data teacher (Phase 4), started by Windows Task Scheduler
# (task "Toolsmith Groq baseline"). Each model resumes where its last run stopped and quits when
# its daily token quota is used up (Groq's quotas are per model, so the models do not compete).
# The models run one after another because they share the CPU simulated user on port 8081.
# The API key is read from .env by the runner; nothing secret is here.
# When every stage of every model is done, the task disables itself.

$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$env:PYTHONIOENCODING = "utf-8"
$py = "$Repo\.venv\Scripts\python.exe"

# alias, Groq model ID, extra request body (JSON; quotes escaped for cmd).
# gpt-oss-120b cannot turn reasoning off on Groq; Qwen3.8-27B runs with thinking off, like the
# Qwen3.5-2B base model (docs/decisions.md, 2026-12-10).
$Models = @(
    @("gpt-oss-120b", "openai/gpt-oss-120b", "{}"),
    @("qwen3.8-27b", "qwen/qwen3.8-27b", '{\"reasoning_effort\": \"none\"}')
)

$allDone = $true
foreach ($m in $Models) {
    $alias, $model, $extra = $m
    $LogDir = Join-Path $Repo "results\baselines\$alias\daily_logs"
    New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
    $Log = Join-Path $LogDir ("{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))
    "started $(Get-Date -Format o)" | Out-File -FilePath $Log -Encoding utf8
    # Through cmd so the log stays UTF-8 (Windows PowerShell 5.1 redirection writes UTF-16).
    cmd /c "`"$py`" -u -m toolsmith.eval.api_baseline --alias $alias --model $model --extra-body `"$extra`" >> `"$Log`" 2>&1"
    $code = $LASTEXITCODE
    "finished $(Get-Date -Format o) exit $code" | Out-File -FilePath $Log -Append -Encoding utf8
    # 0 = every stage done; 2 = stopped at the daily quota (resume tomorrow).
    if ($code -ne 0) { $allDone = $false }
}

# Phase 4 SFT data: teacher rewording with the judge gate (toolsmith/data/daily.py). The teacher
# (gpt-oss-20b) has its own Groq quota. Exit 0 = all examples done, 2 = quota (resume tomorrow),
# 3 = the judge gate failed (needs a human look; the log says why).
$LogDir = Join-Path $Repo "results\phase4\daily_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))
"started $(Get-Date -Format o)" | Out-File -FilePath $Log -Encoding utf8
cmd /c "`"$py`" -u -m toolsmith.data.daily >> `"$Log`" 2>&1"
$code = $LASTEXITCODE
"finished $(Get-Date -Format o) exit $code" | Out-File -FilePath $Log -Append -Encoding utf8
if ($code -ne 0) { $allDone = $false }

if ($allDone) {
    Disable-ScheduledTask -TaskName "Toolsmith Groq baseline" | Out-Null
    "all stages of all models done; scheduled task disabled" | Out-File -FilePath $Log -Append -Encoding utf8
}
