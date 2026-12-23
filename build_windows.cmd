@echo off
rem Requires Rust with MSVC and the Visual Studio C++ build tools.
setlocal
cd /d "%~dp0" || exit /b 1
if not defined CARGO_TARGET_DIR set "CARGO_TARGET_DIR=%CD%\target"
cargo build --release --locked --bin milc-cli --bin milc-gui --bin milc-entropy || exit /b 1
if not exist "dist\windows" mkdir "dist\windows"
copy /y "%CARGO_TARGET_DIR%\release\milc-gui.exe" "dist\windows\" >nul || exit /b 1
copy /y "%CARGO_TARGET_DIR%\release\milc-cli.exe" "dist\windows\" >nul || exit /b 1
copy /y "%CARGO_TARGET_DIR%\release\milc-entropy.exe" "dist\windows\" >nul || exit /b 1
copy /y "LICENSE" "dist\windows\" >nul || exit /b 1
copy /y "NOTICE" "dist\windows\" >nul || exit /b 1
copy /y "THIRD-PARTY.md" "dist\windows\" >nul || exit /b 1
copy /y "docs\NATIVE-LICENSES.txt" "dist\windows\" >nul || exit /b 1
copy /y "docs\WINDOWS-NOTICES.txt" "dist\windows\" >nul || exit /b 1
copy /y "docs\lossy-adaptive-quality.md" "dist\windows\" >nul || exit /b 1
copy /y "docs\local-quality.md" "dist\windows\" >nul || exit /b 1
copy /y "docs\local-rate.md" "dist\windows\" >nul || exit /b 1
copy /y "benchmarks\local-rate.json" "dist\windows\" >nul || exit /b 1
copy /y "docs\lossy-atlas.md" "dist\windows\" >nul || exit /b 1
copy /y "benchmarks\lossy-atlas.json" "dist\windows\" >nul || exit /b 1
copy /y "docs\rgb-textures.md" "dist\windows\" >nul || exit /b 1
copy /y "benchmarks\rgb-textures.json" "dist\windows\" >nul || exit /b 1
copy /y "docs\adaptive-textures.md" "dist\windows\" >nul || exit /b 1
copy /y "benchmarks\adaptive-textures.json" "dist\windows\" >nul || exit /b 1
copy /y "benchmarks\local_rate.py" "dist\windows\" >nul || exit /b 1
echo Built "%~dp0dist\windows"
