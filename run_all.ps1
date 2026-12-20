# Windows version of run_all.sh. Everything is also written to experiments/live.log.
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stage tune    # lr search, seed 0, validation only
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stage main    # final runs + ONE test pass + reports
# Watch it from another terminal:  Get-Content experiments/live.log -Wait -Tail 20
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stage aug2    # second experiment, exploratory second test pass
param([ValidateSet("tune", "main", "aug2")][string]$Stage, [string[]]$Lrs = @("1e-4", "3e-4", "1e-3"), [string]$Notes = "")
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:Path = "C:\Program Files\Git\cmd;$env:Path"   # so that run logs contain the commit
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$log = Join-Path $PSScriptRoot "experiments/live.log"

# keep the laptop awake while this script runs (no system setting is changed)
Add-Type -Namespace Win -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win.Power]::SetThreadExecutionState([uint32]2147483649)

function Say($text) { $text; Add-Content -Path $log -Value $text -Encoding UTF8 }
function Step([string[]]$PyArgs) {
    Say "### $(Get-Date -Format 'HH:mm:ss') py $($PyArgs -join ' ')"
    & py -u @PyArgs | ForEach-Object { Say $_ }
    if ($LASTEXITCODE) { Say "### FAILED (exit $LASTEXITCODE)"; exit 1 }
}

if ($Stage -eq "tune") {
    foreach ($lr in $Lrs) { foreach ($m in "finetune", "scratch") {
        $a = @("-m", "src.train", "--model", $m, "--seed", "0", "--tag", "lr$lr", "--set", "models.$m.lr=$lr")
        if ($Notes) { $a += @("--notes", $Notes) }
        Step $a
    } }
} else {
    $passes = 0
    if (Test-Path "experiments/test_access.csv") { $passes = @(Import-Csv "experiments/test_access.csv").Count }
    $allowed = if ($Stage -eq "aug2") { 1 } else { 0 }
    if ($passes -gt $allowed) { Say "The test set was already used $passes time(s). Stopping."; exit 1 }
    $config = if ($Stage -eq "aug2") { "configs/aug2.yaml" } else { "configs/default.yaml" }
    $c = @("--config", $config)
    foreach ($s in 0, 1, 2) { foreach ($m in "scratch", "finetune") { Step (@("-m", "src.train", "--model", $m, "--seed", "$s", "--notes", $Stage) + $c) } }
    $runs = foreach ($s in 0, 1, 2) { "scratch_resnet18_s$s"; "finetune_resnet18_s$s" }
    Step (@("-m", "src.calibrate", "--runs") + $runs + $c)              # T, fitted on val
    Step (@("-m", "src.selective", "--runs") + $runs + $c)              # tau, chosen on val
    Step (@("-m", "src.predict_test", "--runs") + $runs + "--final" + $c)  # the single test pass
    Step (@("-m", "src.calibrate", "--runs") + $runs + $c)              # same T, now also reported on phone
    Step (@("-m", "src.selective", "--runs") + $runs + $c)
    Step (@("-m", "src.analyze") + $c)
    foreach ($r in $runs) { Step (@("-m", "src.failures", "export", "--run", $r) + $c) }
}
Say "### $(Get-Date -Format 'HH:mm:ss') DONE $Stage"