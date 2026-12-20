# docs/report.html -> docs/report.pdf (uses Microsoft Edge)
$root = Split-Path $PSScriptRoot -Parent
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$src = ([Uri]"$root\docs\report.html").AbsoluteUri
Start-Process $edge -Wait -ArgumentList "--headless", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=`"$env:TEMP\edge-report`"", "`"--print-to-pdf=$root\docs\report.pdf`"", $src
