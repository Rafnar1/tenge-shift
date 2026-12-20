# Windows version of run_all.sh. Everything is also written to experiments/live.log.
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stage tune    # lr search, seed 0, validation only
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stage main    # final runs + ONE test pass + reports
# Watch it from another terminal:  Get-Content experiments/live.log -Wait -Tail 20
param([ValidateSet("tune", "main")][string]$Stage, [string[]]$Lrs = @("1e-4", "3e-4", "1e-3"), [string]$Notes = "")
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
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
    if (Test-Path "experiments/test_access.csv") { Say "The test set was already used. Run the remaining steps by hand."; exit 1 }
    foreach ($s in 0, 1, 2) { foreach ($m in "scratch", "finetune") { Step @("-m", "src.train", "--model", $m, "--seed", "$s") } }
    $runs = foreach ($s in 0, 1, 2) { "scratch_resnet18_s$s"; "finetune_resnet18_s$s" }
    Step (@("-m", "src.calibrate", "--runs") + $runs)              # T, fitted on val
    Step (@("-m", "src.selective", "--runs") + $runs)              # tau, chosen on val
    Step (@("-m", "src.predict_test", "--runs") + $runs + "--final")  # the single test pass
    Step (@("-m", "src.calibrate", "--runs") + $runs)              # same T, now also reported on phone
    Step (@("-m", "src.selective", "--runs") + $runs)
    Step @("-m", "src.analyze")
    foreach ($r in $runs) { Step @("-m", "src.failures", "export", "--run", $r) }
}
Say "### $(Get-Date -Format 'HH:mm:ss') DONE $Stage"