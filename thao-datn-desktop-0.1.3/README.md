# Tauri React App Template

Reusable desktop app template based on React, Vite, TypeScript, Tauri 2, and a Rust native bridge.

## Quick Start

Create a new app from this template and run:

```powershell
.\scripts\prepare-new-app.ps1 `
  -ProductName "My Desktop App" `
  -PackageName "my-desktop-app" `
  -Identifier "com.yourcompany.my-desktop-app"
```

That script updates the common app identity fields, lockfile package names, example env name, README heading, workflow artifact name, and sample local storage key.

Then install dependencies:

```powershell
npm install
```

## Development

Frontend only:

```powershell
npm run dev
```

Desktop shell:

```powershell
npm run tauri:dev
```

## Build

```powershell
npm run typecheck
npm run build
```

## Windows Packaging

```powershell
npm run package:windows
```

The template includes a fallback `src-tauri/icons/icon.ico`, so Windows packaging does not fail before branding assets exist.

Manual GitHub Actions packaging is available in:

```text
.github/workflows/package-windows.yml
```

## Release

This template supports automatic GitHub releases from tags that match `v*`.

Workflow:

```text
.github/workflows/release-windows.yml
```

Release flow:

1. Commit and push your release-ready changes.
2. Update the app version in `package.json` and `src-tauri/tauri.conf.json` when needed.
3. Create and push a tag such as `v0.1.0`.

Example:

```powershell
git tag v0.1.0
git push origin v0.1.0
```

What the release workflow does:

- builds the frontend
- builds the Windows NSIS installer
- uploads the installer as a workflow artifact
- creates or updates the GitHub release for that tag
- attaches the generated `.exe` installer to the release

If you rerun the workflow for the same tag, the installer asset is replaced in place.

## Notes

- The sample UI and DeepSeek bridge remain in place after `prepare-new-app.ps1`.
- Replace `src/App.tsx`, `src/styles.css`, and optional DeepSeek bridge pieces when building the real app.
- Keep `package-lock.json` committed so GitHub Actions can use `npm ci`.

## Docs

- [docs/architecture.md](docs/architecture.md)
- [docs/customization.md](docs/customization.md)
- [docs/packaging.md](docs/packaging.md)
