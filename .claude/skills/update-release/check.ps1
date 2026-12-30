# After an update: whether the user's files are as backup.ps1 noted them, and what the program files are now.
# Usage: check.ps1 <the folder backup.ps1 printed>. Exit code 1 when a file of the user's is missing or changed.
param([Parameter(Mandatory)][string]$Backup)
$ErrorActionPreference = 'Stop'
$rel = (Resolve-Path RELEASE).Path
. "$PSScriptRoot\kept.ps1"
$shipped = @(foreach ($d in 'signals', 'color', 'skin', 'faces', 'selection') { Get-ChildItem "assets\$d" -File | ForEach-Object { "res\$d\$($_.Name)" } }) + 'res\selection\selection-1.safetensors'
$build = Get-Content -Raw src\app\build-app.cmd  # deletes retired signals by their names
$now = @{}; foreach ($l in Get-Kept $rel) { $p, $v = $l -split '\|', 2; $now[$p] = $v }
$bad = 0
foreach ($l in Get-Content -Encoding UTF8 "$Backup.kept.txt") {
    $p, $v = $l -split '\|', 2
    if (-not $now.ContainsKey($p)) {
        if ($p -like 'res\signals\*' -and $build -match ('\b' + [regex]::Escape([IO.Path]::GetFileNameWithoutExtension($p)) + '\b')) { "retired  $p (removed by the build)" }
        else { "MISSING  $p"; $bad++ }
    }
    elseif ($now[$p] -ne $v) { if ($shipped -contains $p) { "updated  $p (ships with the program)" } else { "CHANGED  $p"; $bad++ } }
}
"$bad of the user's files missing or changed"
foreach ($f in 'SRUpscale.exe', 'srupscale-cli.exe', 'res\srupengine.dll', 'res\SRUpscale.App.exe') {
    $i = Get-Item "$rel\$f"; '{0}  {1:yyyy-MM-dd HH:mm}  {2}' -f $f, $i.LastWriteTime, $i.VersionInfo.ProductVersion
}
exit [int]($bad -gt 0)
