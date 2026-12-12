@echo off
rem Windows launcher: starts the server and opens Denoise in the browser. Closing this window stops the app.
rem PyPI only has CPU-only torch for Windows, so torch comes from the PyTorch CUDA index; triton-windows makes torch.compile work.
cd /d "%~dp0"
title Denoise - close this window to stop the app
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
"%UV%" run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" gui.py
if errorlevel 1 (
  echo.
  echo Denoise stopped with an error. See the messages above.
  pause
)
