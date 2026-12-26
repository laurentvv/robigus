# Local quality gate for Robigus (no GitHub Actions).
# Runs rustfmt check, clippy with -D warnings, and offline/CPU tests by default.
# Pass -Gpu to run the full workspace suite including Vulkan/HIP GPU tests.
# With -Gpu, the suite only starts when the GPU is free (Windows): no robigus / llama process, less than
# ROBIGUS_CHECK_MAX_VRAM_MB (3000) of VRAM in use and at most ROBIGUS_CHECK_MAX_BUSY (10) percent busy, the
# guards ci/nightly_gpu_check.sh reads from sysfs. -Force skips that check.
param(
    [switch]$Gpu,
    [switch]$Release,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

function Get-GpuLoad {
    # VRAM in use (MiB) and the load of the busiest engine class (percent), as Task Manager shows them.
    # $null where the counters are missing (older Windows, other systems).
    try {
        $samples = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Engine(*)\Utilization Percentage' -ErrorAction Stop).CounterSamples
    } catch {
        return $null
    }
    $used = ($samples | Where-Object { $_.Path -like '*\gpu adapter memory(*\dedicated usage' } | Measure-Object CookedValue -Sum).Sum
    # One utilization number per process and engine: the GPU is as busy as its busiest engine class (3D, video, ...).
    $perEngine = $samples | Where-Object { $_.Path -like '*\gpu engine(*\utilization percentage' } |
        Group-Object { ($_.Path -split '_engtype_')[-1] } |
        ForEach-Object { ($_.Group | Measure-Object CookedValue -Sum).Sum }
    $busy = ($perEngine | Measure-Object -Maximum).Maximum
    [pscustomobject]@{ UsedMiB = [int]($used / 1MB); BusyPct = [math]::Round($busy, 1) }
}

function Assert-GpuIdle {
    if ($Force) { return }
    if ([System.Environment]::OSVersion.Platform -ne 'Win32NT') {
        Write-Host 'GPU preflight: Windows counters only here (on Linux, ci/nightly_gpu_check.sh has the sysfs guards)'
        return
    }
    $maxVram = if ($env:ROBIGUS_CHECK_MAX_VRAM_MB) { [int]$env:ROBIGUS_CHECK_MAX_VRAM_MB } else { 3000 }
    $maxBusy = if ($env:ROBIGUS_CHECK_MAX_BUSY) { [int]$env:ROBIGUS_CHECK_MAX_BUSY } else { 10 }
    $why = @()
    $rivals = @(Get-Process -Name llama-server, llama-bench, llama-cli, llama-completion, robigusd, robigus -ErrorAction SilentlyContinue)
    if ($rivals.Count -gt 0) {
        $why += 'another GPU program is running: ' + (($rivals | ForEach-Object { $_.ProcessName } | Sort-Object -Unique) -join ', ')
    }
    $load = Get-GpuLoad
    if ($null -eq $load) {
        Write-Host 'GPU preflight: GPU performance counters unavailable, not checked'
    } else {
        if ($load.UsedMiB -gt $maxVram) { $why += "$($load.UsedMiB) MiB of VRAM in use (limit $maxVram)" }
        if ($load.BusyPct -gt $maxBusy) { $why += "GPU is $($load.BusyPct)% busy (limit $maxBusy)" }
        if ($why.Count -eq 0) {
            Write-Host "GPU preflight: $($load.UsedMiB) MiB of VRAM in use, GPU $($load.BusyPct)% busy, no robigus / llama process"
        }
    }
    if ($why.Count -gt 0) {
        Write-Host 'GPU in use, GPU tests not started:'
        $why | ForEach-Object { Write-Host "  - $_" }
        Write-Host 'Stop it and run again, raise the limits (ROBIGUS_CHECK_MAX_VRAM_MB, ROBIGUS_CHECK_MAX_BUSY), or pass -Force.'
        exit 2
    }
}

$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if ($Gpu) { Assert-GpuIdle }

    Write-Host '==> cargo fmt --all -- --check'
    cargo fmt --all -- --check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host '==> cargo clippy --workspace --all-targets (-D warnings)'
    cargo clippy --workspace --all-targets -- `
        -A clippy::too_many_arguments `
        -A clippy::needless_range_loop `
        -A clippy::type_complexity `
        -A clippy::chunks_exact_to_as_chunks `
        -A clippy::large_enum_variant `
        -A clippy::option_as_ref_deref `
        -A clippy::unnecessary_lazy_evaluations `
        -D warnings
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $profile = @()
    if ($Release) { $profile += '--release' }

    if ($Gpu) {
        Write-Host "==> cargo test --workspace $($profile -join ' ')"
        cargo test --workspace @profile
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        $suites = @(
            @('-p', 'robigus-gguf'),
            @('-p', 'robigus-tok'),
            @('-p', 'robigus-kv'),
            @('-p', 'robigus-sysfs'),
            @('-p', 'robigus-vk', '--lib', 'vram_usage'),
            @('-p', 'robigus-engine', '--lib', 'decision'),
            @('-p', 'robigus-engine', '--lib', 'exec::tests'),
            @(
                '-p', 'robigus-server', '--lib', '--',
                '--skip', 'end_to_end_',
                '--skip', 'slow_sse_',
                '--skip', 'openai_seed_',
                '--skip', 'openai_json_schema_',
                '--skip', 'openai_logprobs',
                '--skip', 'chat_with_images_'
            )
        )
        foreach ($s in $suites) {
            Write-Host "==> cargo test $($profile -join ' ') $($s -join ' ')"
            cargo test @profile @s
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }

    Write-Host '==> scripts/check.ps1: GREEN'
} finally {
    Pop-Location
}
