<#
.SYNOPSIS
    Download every training output from the server, as a record of the work:
    checkpoints, logs, training curves, validation predictions and tuning results.

.DESCRIPTION
    1. On the server: shows what will be packed and its size, then packs it into one
       tar in submission/ (no compression: checkpoints do not compress). The probability
       caches of the tuning step (folders named "cache") are left out; they are large and
       can be recomputed.
    2. Copies the tar with scp into a new local folder, checks its SHA-256 against the
       server's, unpacks it and writes MANIFEST.csv (path, size, SHA-256 of every file).
    It never overwrites: if the destination exists, it stops. The tar stays on the
    server; the script prints the command that removes it.
    The password is asked twice (ssh, then scp) unless an SSH key is installed.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File local\download_all_results.ps1 -RemoteUser jdoe -RemoteHost login.cluster.example.org -RemoteDir /home/jdoe/atlas_project
    Add -NoCheckpoints to leave out the .pt files.
#>
param(
    [Parameter(Mandatory = $true)][string]$RemoteUser,  # login name on the server
    [Parameter(Mandatory = $true)][string]$RemoteHost,  # SSH host name of the server
    [Parameter(Mandatory = $true)][string]$RemoteDir,   # absolute path of the project folder on the server
    [string]$Dest = "",
    [switch]$NoCheckpoints
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
if (-not $Dest) { $Dest = Join-Path $ProjectDir "server_results_full_$Stamp" }
if (Test-Path -LiteralPath $Dest) { throw "$Dest already exists - choose another -Dest" }
$Archive = "results_full_$Stamp.tar"
$Exclude = "--exclude=cache"
if ($NoCheckpoints) { $Exclude += " --exclude='*.pt'" }

# One line, without double quotes (Windows PowerShell 5.1 drops them when calling ssh).
$Remote = 'cd __DIR__ && I=$(ls -d experiments logs data/preprocessed/*.json 2>/dev/null; true) && ' +
          'echo == packing: $I && du -shc __EXCL__ $I && echo == checkpoints: && ' +
          'find experiments -name ''*.pt'' -exec ls -lh {} + ; mkdir -p submission && ' +
          'tar -cf submission/__ARCH__ __EXCL__ $I && ls -lh submission/__ARCH__ && sha256sum submission/__ARCH__'
$Remote = $Remote.Replace("__DIR__", $RemoteDir).Replace("__EXCL__", $Exclude).Replace("__ARCH__", $Archive)

Write-Host "[1/4] Packing on the server (a few minutes for about 1 GB)..."
ssh "$RemoteUser@$RemoteHost" $Remote | Tee-Object -Variable Lines
if ($LASTEXITCODE -ne 0) { throw "packing on the server failed" }
$HashLine = $Lines | Where-Object { $_ -match "^([0-9a-f]{64})\s+\*?submission/" } | Select-Object -First 1
if (-not $HashLine) { throw "no SHA-256 from the server" }
$RemoteHash = ($HashLine -split "\s+")[0]

Write-Host "[2/4] Downloading $Archive ..."
New-Item -ItemType Directory -Path $Dest | Out-Null
$LocalTar = Join-Path $Dest $Archive
scp "$RemoteUser@${RemoteHost}:$RemoteDir/submission/$Archive" "$LocalTar"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
$LocalHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $LocalTar).Hash.ToLower()
if ($LocalHash -ne $RemoteHash) { throw "SHA-256 differs: server $RemoteHash, laptop $LocalHash - download again" }
Write-Host "      SHA-256 matches the server: $LocalHash"

Write-Host "[3/4] Unpacking..."
tar.exe -xf "$LocalTar" -C "$Dest"
if ($LASTEXITCODE -ne 0) { throw "unpacking failed; the tar is kept in $Dest" }

Write-Host "[4/4] Writing MANIFEST.csv (SHA-256 of every file)..."
$Root = (Resolve-Path -LiteralPath $Dest).Path
$Files = Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object { $_.Name -ne $Archive }
$Files | ForEach-Object {
    [pscustomobject]@{
        path   = $_.FullName.Substring($Root.Length + 1).Replace("\", "/")
        bytes  = $_.Length
        sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower()
    }
} | Export-Csv -NoTypeInformation -Encoding UTF8 -Path (Join-Path $Root "MANIFEST.csv")
@(
    "Downloaded: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "Source: ${RemoteDir} (server), archive $Archive",
    "Archive SHA-256 (identical on server and laptop): $LocalHash",
    "Files: $($Files.Count), total $([math]::Round(($Files | Measure-Object Length -Sum).Sum / 1MB, 1)) MB"
) | Set-Content -Encoding UTF8 -Path (Join-Path $Root "DOWNLOAD_INFO.txt")
Remove-Item -LiteralPath $LocalTar

Write-Host ""
Write-Host "Done: $Dest"
Write-Host "Files: $($Files.Count)   (list with SHA-256 in MANIFEST.csv)"
Write-Host "The tar is still on the server. Remove it when you no longer need it:"
Write-Host "  ssh $RemoteUser@$RemoteHost rm $RemoteDir/submission/$Archive"
