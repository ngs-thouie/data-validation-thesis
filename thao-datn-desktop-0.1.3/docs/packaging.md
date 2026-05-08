# Packaging Guide

## Mục Tiêu

Tạo Windows installer dạng NSIS:

```text
src-tauri/target/release/bundle/nsis/*.exe
```

Template này đã đặt sẵn:

```json
{
  "bundle": {
    "active": true,
    "targets": ["nsis"],
    "icon": ["icons/icon.ico"]
  }
}
```

Template commit sẵn `src-tauri/icons/icon.ico` để Windows packaging chạy được ngay. Khi có icon thật, thay file này hoặc generate lại bộ icon theo `docs/customization.md`.

## Yêu Cầu Windows

Cài trên máy build:

- Node.js 20 hoặc mới hơn.
- npm 10 hoặc mới hơn.
- Rust stable và Cargo.
- Visual Studio Build Tools.
- Workload: Desktop development with C++.
- Windows SDK.

Kiểm tra:

```powershell
node --version
npm --version
rustc --version
cargo --version
```

Nếu Tauri báo thiếu `link.exe`, `kernel32.lib` hoặc Windows SDK, mở Visual Studio Installer và cài C++ workload + Windows SDK, sau đó restart terminal.

Nếu Vite báo `crypto.getRandomValues is not a function`, máy đang chạy Node quá cũ. Nâng lên Node 20+ rồi chạy lại.

## Build Local

```powershell
npm install
npm run build
npm run package:windows
```

Output:

```text
src-tauri/target/release/bundle/nsis/
```

## GitHub Actions

Workflow có sẵn:

```text
.github/workflows/package-windows.yml
```

Chạy thủ công trong GitHub:

```text
Actions -> Package Windows Desktop -> Run workflow
```

Workflow sẽ:

- Checkout code.
- Cài Node 20.
- Cài Rust stable.
- Chạy `npm ci` nếu có `package-lock.json`, nếu chưa có thì `npm install`.
- Chạy `npm run build`.
- Chạy `npm run package:windows`.
- Upload artifact `template-desktop-app-windows`.

Sau khi đổi tên app, đổi luôn artifact name trong workflow nếu muốn.

## Không Commit Build Output

Không commit:

```text
node_modules/
dist/
src-tauri/target/
```

Các file installer nên upload vào GitHub Release hoặc lưu ở artifact storage.

## Lỗi Thường Gặp

### Không có installer, chỉ có file exe

Nguyên nhân thường gặp là build có `--no-bundle`.

Cách đúng:

```powershell
npm run package:windows
```

Script này chạy:

```powershell
tauri build --bundles nsis
```

### Build fail vì icon

Tauri trên Windows cần một file `.ico` hợp lệ để generate Windows resource.

Template này đã có sẵn:

```text
src-tauri/icons/icon.ico
```

Và config mặc định:

```json
"icon": ["icons/icon.ico"]
```

Nếu thay icon, tạo bằng:

```powershell
npx tauri icon path\to\source-icon.png
```

Sau đó kiểm tra `src-tauri/icons/icon.ico` vẫn còn tồn tại trước khi package.

### App release mở kèm cửa sổ console

Đảm bảo dòng này có ở đầu `src-tauri/src/main.rs`:

```rust
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
```

### Web dev gọi API được nhưng packaged app không gọi được

Kiểm tra:

- Frontend có chạy trong Tauri không: `window.__TAURI_INTERNALS__`.
- Command đã đăng ký trong `invoke_handler`.
- Tên command trong frontend khớp tên Rust command.
- Network hoặc API key trả lỗi gì trong message.

## Checklist Release

- `npm run build` pass.
- `npm run package:windows` pass hoặc workflow pass.
- Installer xuất hiện trong `src-tauri/target/release/bundle/nsis/`.
- Tên app, version và identifier đã đúng.
- Không còn `com.example.*`.
- Không commit `target/`, `dist/`, `node_modules/`.
- API key không nằm trong source.
