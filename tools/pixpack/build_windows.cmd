@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if not defined PIXPACK_SRC goto missing
if not exist "%PIXPACK_SRC%\pixpack.py" goto missing
if not defined CARGO_TARGET_DIR set "CARGO_TARGET_DIR=%CD%\target"
set "PIXPACK_MILC_CLI=%CARGO_TARGET_DIR%\release\milc-cli.exe"
cargo build --release --locked --bin milc-cli --bin milc-gui || exit /b 1
python -B -X utf8 tools\pixpack\test_pixpack.py || exit /b 1
python -B -X utf8 tools\pixpack\test_pixels.py || exit /b 1
python -B -X utf8 tools\pixpack\test_prediction.py || exit /b 1
if not exist target\pixpack mkdir target\pixpack
python -m PyInstaller --clean --noconfirm --onefile --console --name milc-pixpack --icon assets\icon.ico --exclude-module tkinter --paths "%PIXPACK_SRC%" --workpath target\pixpack\build --specpath target\pixpack --distpath dist\windows tools\pixpack\milc_pixpack.py || exit /b 1
copy /y "%PIXPACK_MILC_CLI%" "dist\windows\" >nul || exit /b 1
copy /y "%CARGO_TARGET_DIR%\release\milc-gui.exe" "dist\windows\" >nul || exit /b 1
dist\windows\milc-cli.exe pixpack --help || exit /b 1
exit /b 0
:missing
echo Set PIXPACK_SRC to the trusted directory containing pixpack.py. 1>&2
exit /b 2
