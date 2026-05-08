# Architecture

## Mục Tiêu

Template này giữ lại phần hạ tầng đã dùng trong FlowState Manager:

- Frontend web app nhanh để phát triển UI.
- Desktop shell bằng Tauri để package app native.
- Rust command bridge cho các tác vụ cần native capability hoặc gọi API ngoài.
- Quy trình Windows installer bằng NSIS.

## Luồng Dev

```text
React UI
  -> Vite dev server on 127.0.0.1:1420
  -> optional Vite proxy /api/deepseek
```

Luồng này phù hợp để phát triển UI nhanh. Không cần mở Tauri nếu chỉ sửa layout, state hoặc logic frontend.

## Luồng Packaged App

```text
React UI bundled in dist/
  -> Tauri webview
  -> Rust command request_deepseek_text
  -> DeepSeek HTTPS API via reqwest
```

Khi app đã package, frontend không gọi DeepSeek trực tiếp. Command Rust xử lý HTTP request, trả text về frontend qua Tauri invoke.

## File Chính

- `src/App.tsx`: UI mẫu, localStorage, DeepSeek bridge call.
- `src/styles.css`: visual foundation responsive.
- `vite.config.ts`: Vite config, dev proxy, build target.
- `src-tauri/src/lib.rs`: Rust command backend.
- `src-tauri/src/main.rs`: entrypoint, có `windows_subsystem = "windows"` để bản release không bật console window.
- `src-tauri/tauri.conf.json`: product identity, window config, build path, bundle target.

## Khi Thêm Native Feature

Thêm command Rust trong `src-tauri/src/lib.rs`:

```rust
#[tauri::command]
fn my_command(input: String) -> Result<String, String> {
    Ok(input)
}
```

Đăng ký command trong `invoke_handler`:

```rust
.invoke_handler(tauri::generate_handler![request_deepseek_text, my_command])
```

Gọi từ frontend:

```ts
const result = await invoke<string>("my_command", { input: "hello" })
```

## Khi Không Cần DeepSeek

Nếu app mới không dùng AI:

- Xóa UI nhập API key trong `src/App.tsx`.
- Xóa `request_deepseek_text` và các struct liên quan trong `src-tauri/src/lib.rs`.
- Gỡ `reqwest` khỏi `src-tauri/Cargo.toml`.
- Gỡ proxy `/api/deepseek` khỏi `vite.config.ts`.
