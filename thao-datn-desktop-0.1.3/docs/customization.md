# Customization Guide

## 1. Đổi Tên App

Chạy script:

```powershell
.\scripts\prepare-new-app.ps1 `
  -ProductName "My Desktop App" `
  -PackageName "my-desktop-app" `
  -Identifier "com.yourcompany.my-desktop-app"
```

Quy ước:

- `ProductName`: tên hiển thị trên cửa sổ và installer.
- `PackageName`: tên npm và Rust package, nên dùng kebab-case.
- `Identifier`: định danh Tauri, phải unique, thường theo reverse DNS.

## 2. Đổi UI

Thay nội dung trong:

```text
src/App.tsx
src/styles.css
```

Giữ lại các pattern nếu cần:

- `localStorage` để lưu state đơn giản.
- `invoke(...)` để gọi backend Rust.
- Vite proxy để test API ngoài khi chạy web dev.

## 3. Đổi Window Size

Sửa:

```text
src-tauri/tauri.conf.json
```

Các trường thường đổi:

```json
{
  "width": 1180,
  "height": 760,
  "minWidth": 940,
  "minHeight": 640
}
```

## 4. Icon App

Template đã có sẵn fallback icon ở:

```text
src-tauri/icons/icon.ico
```

Và `src-tauri/tauri.conf.json` mặc định đã trỏ tới file này để Windows packaging chạy được ngay.

Khi có branding, tạo icon bằng Tauri CLI:

```powershell
npx tauri icon path\to\source-icon.png
```

Sau đó kiểm tra thư mục:

```text
src-tauri/icons/
```

Và cập nhật `src-tauri/tauri.conf.json` nếu cần:

```json
{
  "bundle": {
    "active": true,
    "targets": ["nsis"],
    "icon": [
      "icons/32x32.png",
      "icons/128x128.png",
      "icons/128x128@2x.png",
      "icons/icon.ico"
    ]
  }
}
```

Không xóa `icons/icon.ico` nếu chưa có file `.ico` thay thế hợp lệ.

## 5. Environment Variables

Frontend chỉ đọc env có prefix:

```text
VITE_
TAURI_
```

Ví dụ:

```text
VITE_APP_NAME="My Desktop App"
```

Không đặt API key production trong `.env` nếu app sẽ ship cho người dùng. Với app desktop, key người dùng nên nhập trong UI hoặc lưu bằng secure storage plugin nếu cần bảo mật hơn.

## 6. Checklist Trước Khi Tạo App Mới

- Đã đổi `ProductName`.
- Đã đổi `PackageName`.
- Đã đổi Tauri `identifier`.
- Đã chạy `npm install` và commit `package-lock.json`.
- Đã chạy `npm run build`.
- Đã chạy `npm run package:windows` hoặc workflow GitHub Actions một lần cho template gốc.
- Đã thay icon trước khi publish public release.
