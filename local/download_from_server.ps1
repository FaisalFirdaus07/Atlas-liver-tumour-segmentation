<#
.SYNOPSIS
    Download the Docker submission folder and the results summary made by server/export.sh.

.DESCRIPTION
    Copies submission/*.tar.gz from the server into a new local folder and unpacks
    them there. It never overwrites: if the destination already exists, pick
    another one with -Dest.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File local\download_from_server.ps1 -RemoteUser jdoe -RemoteHost login.cluster.example.org -RemoteDir /home/jdoe/atlas_project
#>
param(
    [Parameter(Mandatory = $true)][string]$RemoteUser,  # login name on the server
    [Parameter(Mandatory = $true)][string]$RemoteHost,  # SSH host name of the server
    [Parameter(Mandatory = $true)][string]$RemoteDir,   # absolute path of the project folder on the server
    [string]$Dest = ""
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
if (-not $Dest) {
    $Dest = Join-Path $ProjectDir ("submission_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
}
if (Test-Path -LiteralPath $Dest) { throw "$Dest already exists - choose another -Dest" }
New-Item -ItemType Directory -Path $Dest | Out-Null

scp "$RemoteUser@${RemoteHost}:$RemoteDir/submission/*.tar.gz" "$Dest"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }
foreach ($archive in Get-ChildItem -LiteralPath $Dest -Filter "*.tar.gz") {
    $target = Join-Path $Dest ($archive.Name -replace "\.tar\.gz$", "")
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    tar.exe -xzf $archive.FullName -C $target
}
Write-Host "Downloaded to $Dest"
Write-Host "Docker folder: $(Join-Path $Dest 'atlas-docker\atlas-docker')"
Write-Host "Test it with:  powershell -ExecutionPolicy Bypass -File local\build_and_test_docker.ps1 -DockerDir `"$(Join-Path $Dest 'atlas-docker\atlas-docker')`""
