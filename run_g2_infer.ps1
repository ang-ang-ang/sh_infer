param(
    [string]$Python = "python",
    [string]$Config = "$PSScriptRoot\config.json",
    [int]$Cycles = 0,
    [int]$ReplanSteps = 8,
    [switch]$DryRun,
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    $args = @("-m", "sh_infer.run_g2_infer", "--config", $Config, "--cycles", "$Cycles", "--replan-steps", "$ReplanSteps")
    if ($DryRun) { $args += "--dry-run" }
    if ($CheckOnly) { $args += "--check-only" }
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "sh_infer exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
