# Agent Instructions For This Template

This directory is a reusable standalone template for building desktop apps with the same technology base as FlowState Manager.

## Purpose

Use this template when creating many similar apps. The agent should focus on app-specific product code and documentation, not rediscovering or retesting the packaging foundation every time.

## Stack

- React 18
- Vite 5
- TypeScript 5
- Tauri 2
- Rust 2021
- DeepSeek-ready native command bridge
- Windows NSIS packaging target
- GitHub Actions workflow for Windows installer artifacts

## Default Workflow For New Apps

1. Copy this template directory to the new app/repo.
2. Run `scripts/prepare-new-app.ps1` with the app name, package name, and Tauri identifier.
3. Run `npm install` and commit `package-lock.json` if it does not exist yet.
4. Replace the sample UI in `src/App.tsx` and `src/styles.css` with the target app.
5. Keep the Tauri/Rust bridge pattern when calling external APIs, handling secrets, filesystem operations, or OS integrations.
6. Update `README.md` and files under `docs/` for the new app.
7. Do not rerun packaging unless the user explicitly asks for packaging validation.

## Commands

Development:

```powershell
npm install
npm run dev
npm run tauri:dev
```

Frontend verification only:

```powershell
npm run typecheck
npm run build
```

Windows packaging, only when explicitly requested:

```powershell
npm run package:windows
```

Expected Windows installer output:

```text
src-tauri/target/release/bundle/nsis/*.exe
```

## Packaging Policy

The template already includes the packaging structure. Do not spend time retesting packaging for every derived app unless the user asks for it or changes one of these files:

- `src-tauri/Cargo.toml`
- `src-tauri/tauri.conf.json`
- `src-tauri/src/main.rs`
- `src-tauri/src/lib.rs`
- `.github/workflows/package-windows.yml`
- `package.json`

If packaging is requested, the environment must have:

- Node.js 20+
- npm 10+
- Rust/Cargo
- Visual Studio Build Tools with C++ workload
- Windows SDK

If Vite fails with `crypto.getRandomValues is not a function`, the Node version is too old. Upgrade to Node 20+.

If Rust/Tauri fails with `link.exe not found`, Visual Studio Build Tools C++ workload or Windows SDK is missing.

For Linux local checks of the Tauri shell, missing `glib-2.0` or related GTK/WebKit dev packages is an environment issue, not a template bug. Use the Windows GitHub Actions workflow for installer validation if the local machine is not provisioned for Linux Tauri builds.

## App Identity Rules

Every new app must have a unique identity:

- Change `package.json` `name`.
- Change `src-tauri/Cargo.toml` package `name`.
- Change `src-tauri/Cargo.toml` lib `name`.
- Change `src-tauri/tauri.conf.json` `productName`.
- Change `src-tauri/tauri.conf.json` `identifier`.
- Change the window title in `src-tauri/tauri.conf.json`.
- Change `index.html` `<title>`.

Never ship an app with `com.example.template-desktop-app`.

## Icon Rules

The template ships with a committed fallback Windows icon at:

```text
src-tauri/icons/icon.ico
```

`src-tauri/tauri.conf.json` points to that file by default so Windows packaging works out of the box.

When branding is ready, replace the fallback icon by generating a real icon set:

```powershell
npx tauri icon path\to\source-icon.png
```

After generating new icons:

- Keep `src-tauri/icons/icon.ico` present for Windows packaging.
- Update `bundle.icon` only to files that actually exist in `src-tauri/icons/`.
- Do not remove the last valid `.ico` file from the template or derived app before running packaging.

## AI Bridge Rules

The sample DeepSeek bridge is intentionally minimal and reusable.

Frontend entrypoint:

```text
src/App.tsx
```

Rust command:

```text
src-tauri/src/lib.rs
```

When adding a new native command:

- Define a `#[tauri::command]` function in `src-tauri/src/lib.rs`.
- Register it in `tauri::generate_handler![...]`.
- Call it from frontend with `invoke(...)`.
- Return `Result<T, String>` for clean frontend error handling.

Do not commit API keys. Do not hard-code production secrets in `.env`.

## Dependency Rules

Keep this template standalone. Do not depend on the original FlowState monorepo packages such as `@flowstate/core` or `@flowstate/energy-map`.

If a derived app needs shared logic, create local modules under `src/` first. Add packages only when there is a clear reason.

## Documentation Rules

Keep these docs current in derived apps:

- `README.md`: quick start and user-facing development flow.
- `docs/architecture.md`: app architecture and native bridge decisions.
- `docs/customization.md`: app-specific customization notes.
- `docs/packaging.md`: packaging assumptions and release checklist.

If a derived app changes packaging, update `docs/packaging.md` in the same change.

## Git Hygiene

Do not commit generated outputs:

- `node_modules/`
- `dist/`
- `src-tauri/target/`
- `*.tsbuildinfo`
- installer `.exe` files

Commit lockfiles when they are created intentionally:

- `package-lock.json`
- `src-tauri/Cargo.lock`

## Gitflow Rules For This Repo

This template repository already has persistent environment branches:

- `dev`
- `staging`
- `release`
- `main`

When changing the template itself:

1. Start from `dev`.
2. Create a `feature/*` branch from `dev`.
3. Merge the feature branch back into `dev`.
4. Promote the same template change from `dev` to `staging`, then `release`, then `main`.

Do not push sample apps, test releases, or app-specific identity changes directly to `main` in this repository.

If the user wants a throwaway sample built from the template, do that work on a dedicated branch such as `sample/*` and keep the template branches unchanged unless the user explicitly asks to improve the template itself.

## What Not To Do By Default

- Do not retest NSIS packaging for every app.
- Do not remove Tauri unless the user explicitly asks for a web-only app.
- Do not replace the Rust bridge with direct browser API calls when the request needs secrets or CORS-free behavior.
- Do not reuse FlowState-specific product logic.
- Do not change the template into a monorepo unless the user asks.
