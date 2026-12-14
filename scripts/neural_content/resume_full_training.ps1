param([string]$Session = 'ncb-t4', [switch]$NewRuntime)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
$colabPython = '.\artifacts\neural_content\tools\colab-cli\Scripts\python.exe'
if ($NewRuntime) {
    & $colabPython -X utf8 -m colab_cli.cli new -s $Session --gpu T4
    if ($LASTEXITCODE -ne 0) { throw 'Colab runtime creation failed' }
    & $colabPython -X utf8 -m colab_cli.cli drivemount -s $Session
    if ($LASTEXITCODE -ne 0) { throw 'Drive authentication must finish before training can resume' }
}
& $colabPython -X utf8 -c "from colab_cli.common import state; from colab_cli.contents import ContentsClient; import sys; c=ContentsClient(state.get_session(sys.argv[1])); c.upload('artifacts/neural_content/full_training/full_source_v1.zip','/content/ncb_v2_full_source_v1.zip')" $Session
if ($LASTEXITCODE -ne 0) { throw 'Source upload failed' }
& $colabPython -X utf8 .\scripts\neural_content\full_training\deploy.py --session $Session --upload
if ($LASTEXITCODE -ne 0) { throw 'Guarded source upload failed' }
& .\artifacts\neural_content\full_training\start_foreground_cli.ps1 -Session $Session
if ($LASTEXITCODE -ne 0) { throw 'Could not launch; inspect the foreground CLI logs before retrying' }
& $colabPython -X utf8 .\scripts\neural_content\watch_full_training.py --session $Session --interval 15
