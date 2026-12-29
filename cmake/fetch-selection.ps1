# Puts the selection model (the network that finds the object under a click of Fill or a stroke; SAM 2.1, see
# THIRD_PARTY_NOTICES.md) where the release archive takes it from. At 62 MB it is too large for the repository, so it comes from
# the project's page, pinned to one commit there and checked by its size and its SHA-256. Only build.cmd package runs this; every
# other build works without the file and says so.
#
# Usage: fetch-selection.ps1 [-Destination <folder>]   (default: build\selection beside this script's parent folder)
# A valid copy that is there already is kept, and then nothing is fetched: a local build works offline, also with a copy put
# there by hand. A file that is not the right one is never left there.
param(
    [string] $Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build\selection'),
    [string] $Url = 'https://huggingface.co/aoleg/colorize/resolve/14b2739ee7949ccbaa9ef92e42762cb39c2d781d/selection/selection-1.safetensors',
    [string] $Sha256 = 'b9e57336520c8b8a1a9e5e134d673ecddfe780ba7673a2ff5065a6e5af53565a',
    [long] $Size = 62366684,
    [int] $Tries = 3
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is many times slower with the progress bar

function Stop-Fetch([string] $why) {
    [Console]::Error.WriteLine("The selection model for the release: $why")
    exit 1
}
# What is wrong with a file; nothing when it is the right one
function Get-Fault([string] $path) {
    $n = (Get-Item -LiteralPath $path).Length
    if ($n -ne $Size) { return "it has $n bytes, expected $Size" }
    # (Get-FileHash is not there when PowerShell 7 started the cmd.exe that started this Windows PowerShell)
    $stream = [IO.File]::OpenRead($path)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $got = -join ($sha.ComputeHash($stream) | ForEach-Object { $_.ToString('x2') }) } finally { $stream.Dispose(); $sha.Dispose() }
    if ($got -ne $Sha256) { return "it has the SHA-256 $got, expected $Sha256" }
}

$file = Join-Path $Destination 'selection-1.safetensors'
if (Test-Path -LiteralPath $file) {
    $fault = Get-Fault $file
    if (-not $fault) {
        Write-Host "The selection model is already in $Destination"
        exit 0
    }
    Write-Host "$file is not the right file ($fault); fetching it again"
    Remove-Item -Force -LiteralPath $file
}
New-Item -ItemType Directory -Force -Path $Destination | Out-Null
$part = "$file.part"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
for ($i = 1; ; ++$i) {
    Write-Host "Downloading $Url"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $part -TimeoutSec 300
        break
    } catch {
        if (Test-Path -LiteralPath $part) { Remove-Item -Force -LiteralPath $part }
        if ($i -ge $Tries) { Stop-Fetch "$Url could not be fetched ($($_.Exception.Message)). Without a connection, put a copy of the file into $Destination." }
        Start-Sleep -Seconds (5 * $i)
    }
}
$fault = Get-Fault $part
if ($fault) {
    Remove-Item -Force -LiteralPath $part
    Stop-Fetch "what came from $Url is not the right file: $fault."
}
Move-Item -Force -LiteralPath $part -Destination $file
Write-Host "The selection model is in $Destination ($Size bytes, SHA-256 as expected)"
