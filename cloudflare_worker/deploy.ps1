# One-shot Cloudflare Worker deploy script (zero secrets printed or committed)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "1/4 Checking Cloudflare login (browser tab will open once)..." -ForegroundColor Cyan
npx --yes wrangler whoami 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    npx --yes wrangler login
    if ($LASTEXITCODE -ne 0) { throw "Wrangler login failed." }
}

Write-Host "2/4 Ensuring STATE_KV namespace exists..." -ForegroundColor Cyan
$toml = Get-Content "wrangler.toml" -Raw
if ($toml -match "REPLACE_WITH_KV_NAMESPACE_ID") {
    $kvOut = npx --yes wrangler kv namespace create STATE_KV 2>&1 | Out-String
    Write-Host $kvOut
    if ($kvOut -match '"?id"?\s*[:=]\s*"([a-f0-9]{32})"') {
        $kvId = $Matches[1]
        $toml = $toml -replace "REPLACE_WITH_KV_NAMESPACE_ID", $kvId
        Set-Content -Path "wrangler.toml" -Value $toml -Encoding utf8 -NoNewline
        Write-Host "Updated wrangler.toml with STATE_KV id: $kvId" -ForegroundColor Green
    } else {
        throw "Could not parse STATE_KV namespace id from wrangler output."
    }
}

Write-Host "3/4 Deploying Worker xauusd-ema-adx-alerts + Cron Trigger (*/5 * * * 1-5)..." -ForegroundColor Cyan
npx --yes wrangler deploy
if ($LASTEXITCODE -ne 0) { throw "Wrangler deploy failed." }

Write-Host "4/4 Uploading encrypted secrets from ..\.env via stdin..." -ForegroundColor Cyan
$envPath = Resolve-Path "..\.env"
$envMap = @{}
foreach ($line in Get-Content $envPath) {
    $t = $line.Trim()
    if (-not $t -or $t.StartsWith("#") -or -not $t.Contains("=")) { continue }
    $parts = $t -split "=", 2
    $envMap[$parts[0].Trim()] = $parts[1].Trim()
}

foreach ($k in @("TWELVEDATA_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")) {
    if (-not $envMap.ContainsKey($k) -or -not $envMap[$k]) {
        throw "Missing $k in ..\.env"
    }
    $envMap[$k] | npx --yes wrangler secret put $k | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Failed to upload secret $k" }
    Write-Host "  SET secret $k" -ForegroundColor Green
}

Write-Host "`nDONE! Worker deployed with encrypted secrets and 24/5 Cron Trigger." -ForegroundColor Green
Write-Host "Open your workers.dev URL + /test to receive a Telegram confirmation, and /check to run a live scan." -ForegroundColor Yellow
