<#
.SYNOPSIS
  Local Windows GPU runner for Phase 5: Exact Preflop Library + Final Table ICM (10-300bb).
.DESCRIPTION
  Runs GTOpen GPU solves on your local RTX GPU (free, resumable — skips already-exported .npz files).
  Covers:
    - Cash 6-max (10,20,35,50,100,150,200,300bb x r5c3 + r0, standard & --limp)
    - Cash 8-max (10,20,35,50,100,200,300bb x r5c3, standard & --limp)
    - MTT Chip-EV deep (n=8 at 150,200,300bb; tops off existing n=2..8 10-100bb charts)
    - MTT Final Table ICM (n=8,7,6,5,4,3 at 10,20,35,50bb + bubble & 2-table stages)

.EXAMPLE
  .\scripts\run_preflop_gpu_local.ps1 -Stage all
  .\scripts\run_preflop_gpu_local.ps1 -Stage mtt_icm
#>
param(
    [ValidateSet("all", "cash6", "cash6_limp", "cash8", "cash8_limp", "mtt_deep", "mtt_icm")]
    [string]$Stage = "all",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir

function Run-Step([string]$Label, [string[]]$ArgsList) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host "[preflop_gpu] $Label" -ForegroundColor Cyan
    Write-Host "  $Python $($ArgsList -join ' ')" -ForegroundColor DarkGray
    Write-Host "========================================================================" -ForegroundColor Cyan
    & $Python @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed ($Label) with exit code $LASTEXITCODE"
    }
}

try {
    if ($Stage -eq "all" -or $Stage -eq "cash6") {
        Run-Step "Cash 6-Max Standard (10-300bb, r5c3 + r0)" @(
            "-m", "preflop_hud.preflop_library", "solve-6max",
            "--stacks", "10,20,35,50,100,150,200,300",
            "--rakes", "5:3,0:0",
            "--skip-existing"
        )
    }

    if ($Stage -eq "all" -or $Stage -eq "cash6_limp") {
        Run-Step "Cash 6-Max Limp-Enabled (20-200bb, r5c3 + r0)" @(
            "-m", "preflop_hud.preflop_library", "solve-6max",
            "--stacks", "20,35,50,100,200",
            "--rakes", "5:3,0:0",
            "--limp",
            "--skip-existing"
        )
    }

    if ($Stage -eq "all" -or $Stage -eq "cash8") {
        Run-Step "Cash 8-Max Standard (10-300bb, r5c3)" @(
            "-m", "preflop_hud.preflop_library", "solve-8max",
            "--stacks", "10,20,35,50,100,200,300",
            "--rakes", "5:3",
            "--skip-existing"
        )
    }

    if ($Stage -eq "all" -or $Stage -eq "cash8_limp") {
        Run-Step "Cash 8-Max Limp-Enabled (35-200bb, r5c3)" @(
            "-m", "preflop_hud.preflop_library", "solve-8max",
            "--stacks", "35,50,100,200",
            "--rakes", "5:3",
            "--limp",
            "--skip-existing"
        )
    }

    if ($Stage -eq "all" -or $Stage -eq "mtt_deep") {
        Run-Step "MTT Chip-EV Deep 8-Max (150, 200, 300bb, 0.125bb ante)" @(
            "-m", "preflop_hud.gtopen", "batch",
            "--players", "8",
            "--stack", "150", "200", "300",
            "--mode", "tournament",
            "--limp"
        )
    }

    if ($Stage -eq "all" -or $Stage -eq "mtt_icm") {
        foreach ($n in 8, 7, 6, 5, 4, 3) {
            Run-Step "MTT Final Table ICM (${n}-handed, 10/20/35/50bb)" @(
                "-m", "preflop_hud.gtopen", "batch",
                "--players", "$n",
                "--stack", "10", "20", "35", "50",
                "--mode", "tournament",
                "--icm-stage", "ft",
                "--limp"
            )
        }
        foreach ($st in "bubble", "t2") {
            Run-Step "MTT 8-Max ICM Stage '${st}' (10/20/35/50bb)" @(
                "-m", "preflop_hud.gtopen", "batch",
                "--players", "8",
                "--stack", "10", "20", "35", "50",
                "--mode", "tournament",
                "--icm-stage", "$st",
                "--limp"
            )
        }
    }

    Write-Host ""
    Write-Host "[preflop_gpu] ALL REQUESTED STAGES COMPLETE!" -ForegroundColor Green
}
finally {
    Pop-Location
}
