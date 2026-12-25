# Local quality gate for Robigus (no GitHub Actions).
# Runs rustfmt check, clippy with -D warnings, and offline/CPU tests by default.
# Pass -Gpu to run the full workspace suite including Vulkan/HIP GPU tests.
param(
    [switch]$Gpu,
    [switch]$Release
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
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
