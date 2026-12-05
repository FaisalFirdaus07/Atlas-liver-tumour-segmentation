<#
.SYNOPSIS
    Build the submission image and run it once on a sample image, offline, like the organisers.

.DESCRIPTION
    Only inference (CPU) runs here, no training. The prediction is written next
    to the sample image under a new, time-stamped name.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File local\build_and_test_docker.ps1 -DockerDir "C:\...\atlas-docker"
#>
param(
    [Parameter(Mandatory = $true)][string]$DockerDir,
    [string]$Image = "atlas_seg",
    [string]$TestImage = "im0.nii.gz"
)
$ErrorActionPreference = "Stop"
$DockerDir = (Resolve-Path -LiteralPath $DockerDir).Path
$Mri = Join-Path $DockerDir "MRIImages"
if (-not (Test-Path -LiteralPath (Join-Path $Mri $TestImage))) { throw "$TestImage not found in $Mri" }

docker build -t $Image $DockerDir
if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
docker run --rm $Image python3 check_pytorch.py

$Out = "test_output_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".nii.gz"
$sw = [Diagnostics.Stopwatch]::StartNew()
docker run --rm --network none --memory 32g -v "${Mri}:/app/MRIImages" $Image `
    python3 my_network_infer.py -i "MRIImages/$TestImage" -o "MRIImages/$Out" -s my_network.pt -v
if ($LASTEXITCODE -ne 0) { throw "inference failed" }
Write-Host ("Inference OK in {0:N0} s -> {1}" -f $sw.Elapsed.TotalSeconds, (Join-Path $Mri $Out))
