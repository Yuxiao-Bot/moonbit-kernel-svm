$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$productionFiles = Get-ChildItem -LiteralPath $root -File -Filter "*.mbt" |
  Where-Object { $_.Name -notmatch "(_test|_wbtest)\.mbt$" }
$testFiles = Get-ChildItem -LiteralPath $root -File -Filter "*.mbt" |
  Where-Object { $_.Name -match "(_test|_wbtest)\.mbt$" }

$substantiveLines = 0
foreach ($file in $productionFiles) {
  foreach ($line in Get-Content -LiteralPath $file.FullName) {
    $trimmed = $line.Trim()
    if ($trimmed -and -not $trimmed.StartsWith("///")) {
      $substantiveLines++
    }
  }
}

$testCount = 0
foreach ($file in $testFiles) {
  $testCount += (Select-String -LiteralPath $file.FullName -Pattern '^\s*test\s+"').Count
}

$exampleRoot = Join-Path $root "examples"
$examplePackages = @(
  Get-ChildItem -LiteralPath $exampleRoot -Directory |
    Where-Object {
      (Test-Path -LiteralPath (Join-Path $_.FullName "moon.pkg")) -and
      (Test-Path -LiteralPath (Join-Path $_.FullName "main.mbt"))
    }
)

$forbiddenPattern = 'TODO|MVP|\bstub\b|\bfake\b|placeholder'
$forbiddenHits = @(
  $productionFiles |
    Select-String -Pattern $forbiddenPattern -CaseSensitive:$false
)

$requiredFiles = @(
  "README.md",
  "LICENSE",
  "NOTICE",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "docs/references.md",
  "docs/development-report.md",
  ".github/workflows/ci.yml"
)
$missingFiles = @(
  $requiredFiles |
    Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_)) }
)

Write-Host "Production files: $($productionFiles.Count)"
Write-Host "Substantive production lines: $substantiveLines"
Write-Host "Automated tests: $testCount"
Write-Host "Executable examples: $($examplePackages.Count)"

$failures = @()
if ($substantiveLines -lt 4000) {
  $failures += "Substantive production lines must be at least 4000."
}
if ($testCount -lt 90) {
  $failures += "Automated tests must be at least 90."
}
if ($examplePackages.Count -ne 5) {
  $failures += "Exactly five executable examples are required."
}
if ($forbiddenHits.Count -gt 0) {
  $locations = $forbiddenHits | ForEach-Object {
    "$($_.Path):$($_.LineNumber)"
  }
  $failures += "Placeholder markers found: $($locations -join ', ')"
}
if ($missingFiles.Count -gt 0) {
  $failures += "Required files missing: $($missingFiles -join ', ')"
}

if ($failures.Count -gt 0) {
  foreach ($failure in $failures) {
    Write-Error $failure
  }
  exit 1
}

Write-Host "Source audit passed."
