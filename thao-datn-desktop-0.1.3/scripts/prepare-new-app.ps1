param(
  [Parameter(Mandatory = $true)]
  [string]$ProductName,

  [Parameter(Mandatory = $true)]
  [string]$PackageName,

  [Parameter(Mandatory = $true)]
  [string]$Identifier
)

$ErrorActionPreference = "Stop"

function Convert-ToRustName([string]$Value) {
  return ($Value.ToLowerInvariant() -replace '[^a-z0-9]+', '_').Trim('_')
}

function Convert-ToStorageKey([string]$Value) {
  $normalized = ($Value.ToLowerInvariant() -replace '[^a-z0-9]+', '.').Trim('.')
  return "$normalized.v1"
}

function Read-TextFile([string]$Path) {
  return [System.IO.File]::ReadAllText($Path)
}

function Write-TextFile([string]$Path, [string]$Content) {
  $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
}

function Replace-InFile([string]$RelativePath, [hashtable]$Replacements) {
  $path = Join-Path $root $RelativePath
  if (-not (Test-Path $path)) {
    return
  }

  $content = Read-TextFile $path
  foreach ($key in $Replacements.Keys) {
    $content = $content.Replace($key, $Replacements[$key])
  }
  Write-TextFile $path $content
}

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$rustName = Convert-ToRustName $PackageName
$libName = "${rustName}_lib"
$storageKey = Convert-ToStorageKey $PackageName
$artifactName = "${PackageName}-windows"

$packageJsonPath = Join-Path $root "package.json"
$packageJson = Get-Content -Raw $packageJsonPath | ConvertFrom-Json
$packageJson.name = $PackageName
Write-TextFile $packageJsonPath (($packageJson | ConvertTo-Json -Depth 100) + "`n")

$tauriConfigPath = Join-Path $root "src-tauri/tauri.conf.json"
$tauriConfig = Get-Content -Raw $tauriConfigPath | ConvertFrom-Json
$tauriConfig.productName = $ProductName
$tauriConfig.identifier = $Identifier
if ($tauriConfig.app -and $tauriConfig.app.windows -and $tauriConfig.app.windows.Count -gt 0) {
  $tauriConfig.app.windows[0].title = $ProductName
}
$tauriConfigJson = $tauriConfig | ConvertTo-Json -Depth 100
Write-TextFile $tauriConfigPath ($tauriConfigJson + "`n")

$cargoPath = Join-Path $root "src-tauri/Cargo.toml"
$cargo = Read-TextFile $cargoPath
$cargo = $cargo.Replace('name = "template-desktop-app"', "name = `"$PackageName`"")
$cargo = $cargo.Replace('description = "Template Desktop App"', "description = `"$ProductName`"")
$cargo = $cargo.Replace('authors = ["Template Desktop App"]', "authors = [`"$ProductName`"]")
$cargo = $cargo.Replace('name = "template_desktop_app_lib"', "name = `"$libName`"")
Write-TextFile $cargoPath $cargo

$commonReplacements = @{
  "tauri-react-app-template" = $PackageName
  "Template Desktop App" = $ProductName
  "com.example.template-desktop-app" = $Identifier
  "template_desktop_app_lib" = $libName
  "template-desktop-app-windows" = $artifactName
  "template.desktop.v1" = $storageKey
  "# template-agent" = "# $ProductName"
  "# Tauri React App Template" = "# $ProductName"
  'VITE_APP_NAME="Template Desktop App"' = "VITE_APP_NAME=`"$ProductName`""
}

$exampleReplacements = @{
  '"My Desktop App"' = "`"$ProductName`""
  '"my-desktop-app"' = "`"$PackageName`""
  '"com.yourcompany.my-desktop-app"' = "`"$Identifier`""
  "cd template_app" = "cd $PackageName"
}

$textFiles = @(
  "package-lock.json",
  ".env.example",
  "README.md",
  "src/App.tsx",
  "src-tauri/Cargo.lock",
  "src-tauri/src/main.rs",
  "src-tauri/src/lib.rs",
  "index.html",
  "docs/architecture.md",
  "docs/customization.md",
  "docs/packaging.md",
  ".github/workflows/package-windows.yml"
)

foreach ($file in $textFiles) {
  Replace-InFile $file $commonReplacements
}

$exampleFiles = @(
  "README.md",
  "docs/customization.md"
)

foreach ($file in $exampleFiles) {
  Replace-InFile $file $exampleReplacements
}

Write-Host "Prepared $ProductName"
Write-Host "Package: $PackageName"
Write-Host "Identifier: $Identifier"
Write-Host "Rust lib: $libName"
Write-Host "Storage key: $storageKey"
Write-Host "Artifact: $artifactName"
