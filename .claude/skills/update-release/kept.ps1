# The user's own files in a RELEASE folder: settings and downloads by hash, models by size and time (they are large).
function Get-Kept([string]$rel) {
    $files = @(Get-ChildItem "$rel\*.ini" -File)
    foreach ($d in 'signals', 'styles', 'color', 'skin', 'faces', 'selection', 'adapters', 'colorize') {
        if (Test-Path "$rel\res\$d") { $files += @(Get-ChildItem "$rel\res\$d" -Recurse -File) }
    }
    foreach ($f in $files) { $f.FullName.Substring($rel.Length + 1) + '|' + (Get-FileHash $f.FullName).Hash }
    if (Test-Path "$rel\models") {
        foreach ($f in Get-ChildItem "$rel\models" -Recurse -File) { $f.FullName.Substring($rel.Length + 1) + "|$($f.Length)|$($f.LastWriteTimeUtc.Ticks)" }
    }
}
