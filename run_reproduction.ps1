$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PYTHON) { $env:PYTHON } else { 'python' }

Push-Location $Root
try {
    & $Python scripts/verify_package.py
    & $Python scripts/train_integrated_model.py --train-variant baseline --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
    & $Python scripts/train_integrated_model.py --train-variant coupled --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
    & $Python scripts/evaluate_integrated_model.py --make-figures
}
finally {
    Pop-Location
}

