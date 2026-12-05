<#
.SYNOPSIS
    Send the project code (and the dataset zip) to the GPU server with scp.

.DESCRIPTION
    Packs the code into one archive, uploads it together with the dataset zip to
    the parent of -RemoteDir, then unpacks everything into -RemoteDir on the server.
    Without an SSH key you are asked for your password twice (scp, then ssh).
    Use -SetupSshKey once to install an SSH key and stop typing passwords.
    Files already in -RemoteDir with the same name are replaced by the new code.
    The dataset zip is looked for next to the project folder
    (atlas-train-dataset-1.0.1.zip); pass -DatasetZip if it is somewhere else.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File local\upload_to_server.ps1 -RemoteUser jdoe -RemoteHost login.cluster.example.org -RemoteDir /home/jdoe/atlas_project
    Add -CodeOnly to send code changes only, or -SetupSshKey (once) to install an SSH key.
#>
param(
    [Parameter(Mandatory = $true)][string]$RemoteUser,  # login name on the server
    [Parameter(Mandatory = $true)][string]$RemoteHost,  # SSH host name of the server
    [Parameter(Mandatory = $true)][string]$RemoteDir,   # absolute path of the project folder on the server
    [string]$DatasetZip = "",
    [switch]$CodeOnly,
    [switch]$SetupSshKey
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
$Remote = "$RemoteUser@$RemoteHost"
if (-not $RemoteDir.StartsWith("/")) { throw "-RemoteDir must be an absolute path on the server, e.g. /home/$RemoteUser/atlas_project" }
$RemoteParent = $RemoteDir.Substring(0, $RemoteDir.TrimEnd('/').LastIndexOf('/'))
if (-not $DatasetZip) {
    $DatasetZip = Join-Path (Split-Path -Parent $ProjectDir) "atlas-train-dataset-1.0.1.zip"
}

if ($SetupSshKey) {
    $Key = Join-Path $HOME ".ssh\id_ed25519"
    if (-not (Test-Path "$Key.pub")) {
        New-Item -ItemType Directory -Force (Split-Path $Key) | Out-Null
        Write-Host "Creating SSH key $Key (press Enter twice for no passphrase)"
        ssh-keygen -t ed25519 -f $Key
    }
    Write-Host "Installing the public key on $RemoteHost (password prompt)"
    Get-Content "$Key.pub" | ssh $Remote "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
    if ($LASTEXITCODE -ne 0) { throw "could not install the SSH key" }
    Write-Host "SSH key installed. Run the script again without -SetupSshKey to upload."
    return
}

$Stage = Join-Path $env:TEMP ("atlas_upload_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $Stage | Out-Null
try {
    $Archive = Join-Path $Stage "atlas_code_upload.tar.gz"
    $Items = @("atlas_seg", "docker", "server", "local", "preprocess.py", "train.py", "predict.py", "evaluate.py",
               "export_model.py", "benchmark_gpu.py", "check_env.py", "requirements-train.txt", "README.md")
    tar.exe -czf $Archive --exclude "__pycache__" --exclude "*.pyc" -C $ProjectDir @Items
    if ($LASTEXITCODE -ne 0) { throw "tar failed" }

    $Files = @($Archive)
    if (-not $CodeOnly) {
        if (-not (Test-Path -LiteralPath $DatasetZip)) { throw "Dataset zip not found: $DatasetZip" }
        $Files += (Resolve-Path -LiteralPath $DatasetZip).Path
    }

    Write-Host "[1/2] scp $($Files.Count) file(s) to ${Remote}:$RemoteParent/  (dataset: ~600 MB)"
    scp @Files "${Remote}:$RemoteParent/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed" }

    # Only single quotes inside the remote command: Windows PowerShell 5.1 mangles
    # embedded double quotes when it passes arguments to ssh.exe.
    $ZipName = Split-Path -Leaf $DatasetZip
    $Cmd = "set -e; mkdir -p '$RemoteDir/data'; " +
           "tar -xzf '$RemoteParent/atlas_code_upload.tar.gz' -C '$RemoteDir'; rm -f '$RemoteParent/atlas_code_upload.tar.gz'; " +
           "sed -i 's/\r$//' '$RemoteDir'/server/*.sh; chmod +x '$RemoteDir'/server/*.sh; "
    if (-not $CodeOnly) {
        $Cmd += "mv -f '$RemoteParent/$ZipName' '$RemoteDir/data/atlas-train-dataset-1.0.1.zip'; "
    }
    $Cmd += "echo; echo 'Uploaded to ${RemoteDir}:'; ls -la '$RemoteDir' '$RemoteDir/data'"
    Write-Host "[2/2] unpacking on the server"
    ssh $Remote $Cmd
    if ($LASTEXITCODE -ne 0) { throw "remote unpacking failed" }
    Write-Host "`nDone. Next, on the server:  cd $RemoteDir && bash server/setup_env.sh"
}
finally {
    Remove-Item -LiteralPath $Stage -Recurse -Force -ErrorAction SilentlyContinue
}
