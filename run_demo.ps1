# Khởi chạy Web Demo (Backend FastAPI + Frontend React) trên Windows
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "1/2 Dang mo Backend FastAPI tai http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 2

Write-Host "2/2 Dang mo Frontend React tai http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"

Start-Sleep -Seconds 2
Start-Process "http://localhost:5173"
Write-Host "Xong! Neu trang chua tai kip, vui long nhan F5 sau vai giay." -ForegroundColor Green
