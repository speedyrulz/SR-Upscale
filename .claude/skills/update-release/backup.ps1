# Backs up the program files of RELEASE (all but models) and notes what an update must leave alone.
# Run in the root of the checkout. The last line printed is the backup's folder, which check.ps1 takes.
$ErrorActionPreference = 'Stop'
$rel = (Resolve-Path RELEASE).Path
$running = Get-Process SRUpscale, SRUpscale.App, srupscale-cli -ErrorAction SilentlyContinue | Where-Object { -not $_.Path -or $_.Path.StartsWith("$rel\", 'OrdinalIgnoreCase') }
if ($running) { throw "running from RELEASE: $($running.Name -join ', '). Ask the user to close it." }
$bak = Join-Path (Get-Location).Path ('work\release-backups\' + (Get-Date -Format 'yyyy-MM-dd-HHmmss'))
robocopy $rel $bak /E /XD "$rel\models" /NFL /NDL /NJH /NP | Out-Host
if ($LASTEXITCODE -ge 8) { throw "robocopy failed: $LASTEXITCODE" }
. "$PSScriptRoot\kept.ps1"
Get-Kept $rel | Set-Content -Encoding UTF8 "$bak.kept.txt"
$bak
exit 0
