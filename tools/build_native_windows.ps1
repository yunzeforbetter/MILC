# Build the optional Windows x64 static photo codecs and the two MILC programs.
# Use a short, dedicated cache directory. Requires VS 2022, cmake, nasm and Perl.
[CmdletBinding()]
param(
    [string]$Cache=(Join-Path $env:LOCALAPPDATA "MILC\codec-cache"),
    [string]$CMake="cmake.exe",
    [string]$Perl="perl.exe",
    [switch]$Offline,
    [switch]$SdkOnly,
    [switch]$ReuseLibraries
)
$ErrorActionPreference="Stop"
$root=Split-Path -Parent $PSScriptRoot
$Cache=[IO.Path]::GetFullPath($Cache)
$null=[IO.Directory]::CreateDirectory($Cache)
function Invoke-MilcTool {
    param([string]$Executable,[string[]]$Arguments)
    $bin=(Get-Command $Executable -CommandType Application | Select-Object -First 1).Source
    # Windows PowerShell may turn redirected CMake warnings into terminating errors.
    $ErrorActionPreference="Continue"
    & $bin @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed ($LASTEXITCODE) $Executable $Arguments" }
}
function Get-MilcSource {
    param([string]$Name,[string]$Url,[string]$Expected,[string]$Folder,[int]$Strip=1)
    $archive=Join-Path $Cache "$Name.tgz"
    if (!(Test-Path -LiteralPath $archive -PathType Leaf)) {
        if ($Offline) { throw "Missing $archive" }
        Invoke-MilcTool curl.exe @("-fsSL","--retry","2","--proto","=https","--proto-redir","=https",$Url,"-o","$archive.part")
        if ((Get-FileHash -LiteralPath "$archive.part" -Algorithm SHA256).Hash -ne $Expected) { throw "Bad SHA-256 $Name" }
        Move-Item -LiteralPath "$archive.part" -Destination $archive
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $Expected) { throw "Bad SHA-256 $archive" }
    $dir=Join-Path $Cache $Folder
    $null=[IO.Directory]::CreateDirectory($dir)
    Invoke-MilcTool tar.exe @("xf",$archive,"-C",$dir,"--strip-components","$Strip")
}
$oldCL=$env:CL
$oldTarget=$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS
$oldJ=$env:MILC_JXL_DIR
$oldA=$env:MILC_AVIF_DIR
$oldSrc=$env:MILC_JXL_SRC
Push-Location $root
try {
    $jxl="$Cache\libjxl-0.13.0"
    $avif="$Cache\libavif-1.4.2"
    if (!$ReuseLibraries) {
        $gh="https://codeload.github.com"
        Get-MilcSource jxl "$gh/libjxl/libjxl/tar.gz/refs/tags/v0.13.0" "24D18C9AF2D1F5A17730B3F8D3F70A5C16E5AC303F5D9D5FE9DC00CF7CA82AF2" "libjxl-0.13.0"
        Get-MilcSource brotli "$gh/google/brotli/tar.gz/db24a98aed38a16de78cc05ca15cdd8dc2a0d92d" "113B9685DFC14DD2F3360D077283266EEC2FBDFB0FE3E5600F11BE151DA0D68E" "libjxl-0.13.0\third_party\brotli"
        Get-MilcSource highway "$gh/google/highway/tar.gz/457c891775a7397bdb0376bb1031e6e027af1c48" "5124B0501C98D9930DBB065BFA1A5BBBD59CE0F12FACB7E1E33AAEF01A5F1F1A" "libjxl-0.13.0\third_party\highway"
        Get-MilcSource skcms "$gh/google/skcms/tar.gz/96d9171c94b937a1b5f0293de7309ac16311b722" "9BB4B5BBA0B7C04F6C2BCE9FF713D61E23C9A20C4945161AE16290498AD74627" "libjxl-0.13.0\third_party\skcms"
        Get-MilcSource avif "$gh/AOMediaCodec/libavif/tar.gz/refs/tags/v1.4.2" "2B645287340BA5A631D268B551DC2D72BD73AC33335962DD36DCDB6D8366921D" "libavif-1.4.2"
        Get-MilcSource aom "https://aomedia.googlesource.com/aom/+archive/refs/tags/v3.14.1.tar.gz" "0160675BCC9893F7E4374598EA38E53F38DC74844F969F22A302AD33B87EBDE2" aom 0
        $perlPath=(Get-Command $Perl -CommandType Application | Select-Object -First 1).Source
        $null=Get-Command nasm.exe -CommandType Application
        $base=@("-G","Visual Studio 17 2022","-A","x64","-DBUILD_SHARED_LIBS=OFF","-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded","-DCMAKE_POLICY_DEFAULT_CMP0091=NEW")
        $env:CL="/MP4"
        Invoke-MilcTool $CMake ($base+@("-S",$jxl,"-B","$Cache\jxbuild","-DJPEGXL_STATIC=ON","-DJPEGXL_ENABLE_SKCMS=ON","-DJPEGXL_ENABLE_TOOLS=OFF","-DJPEGXL_ENABLE_OPENEXR=OFF","-DJPEGXL_ENABLE_EXAMPLES=OFF","-DJPEGXL_ENABLE_JNI=OFF","-DJPEGXL_ENABLE_SJPEG=OFF","-DJPEGXL_ENABLE_BENCHMARK=OFF","-DJPEGXL_ENABLE_MANPAGES=OFF","-DJPEGXL_ENABLE_DOXYGEN=OFF","-DJPEGXL_BUNDLE_LIBPNG=OFF","-DBUILD_TESTING=OFF"))
        Invoke-MilcTool $CMake @("--build","$Cache\jxbuild","--config","Release","--target","jxl","--parallel","3")
        $env:CL=$oldCL
        Invoke-MilcTool $CMake ($base+@("-S",$avif,"-B","$Cache\avbuild","-DFETCHCONTENT_SOURCE_DIR_LIBAOM=$Cache\aom","-DPERL_EXECUTABLE=$perlPath","-DAVIF_CODEC_AOM=LOCAL","-DAVIF_LIBYUV=OFF","-DAVIF_LIBSHARPYUV=OFF","-DENABLE_TESTS=OFF","-DENABLE_EXAMPLES=OFF","-DENABLE_TOOLS=OFF","-DENABLE_DOCS=OFF","-DENABLE_NASM=ON"))
        Invoke-MilcTool $CMake @("--build","$Cache\avbuild","--config","Release","--target","avif","--parallel","6")
    }
    $sdk="$Cache\sdk"
    $null=[IO.Directory]::CreateDirectory("$sdk\lib")
    $null=[IO.Directory]::CreateDirectory("$sdk\include\jxl")
    $null=[IO.Directory]::CreateDirectory("$sdk\include\avif")
    Copy-Item -Path "$Cache\jxbuild\lib\include\jxl\*.h" -Destination "$sdk\include\jxl" -Force
    Copy-Item -Path "$avif\include\avif\*.h" -Destination "$sdk\include\avif" -Force
    foreach ($name in @("jxl","jxl_cms","hwy","brotlienc","brotlidec","brotlicommon")) {
        $path=Get-ChildItem -LiteralPath "$Cache\jxbuild" -Recurse -File -Filter "$name.lib" | Where-Object {$_.Directory.Name -eq "Release"} | Select-Object -First 1
        if (!$path) {throw "Missing $name.lib"}
        Copy-Item -LiteralPath $path.FullName -Destination "$sdk\lib" -Force
    }
    Copy-Item -LiteralPath "$Cache\avbuild\Release\avif_internal.lib" -Destination "$sdk\lib\avif.lib" -Force
    Copy-Item -LiteralPath "$Cache\avbuild\_deps\libaom-build\Release\aom.lib" -Destination "$sdk\lib" -Force
    if (!$SdkOnly) {
        $env:MILC_JXL_DIR=$sdk
        $env:MILC_AVIF_DIR=$sdk
        $env:MILC_JXL_SRC=$jxl
        $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS="-C target-feature=+crt-static"
        $options=@("--release","--locked","--features","native-codecs")
        if ($Offline) {$options+="--offline"}
        Invoke-MilcTool cargo (@("build","--bin","milc-cli","--bin","milc-gui","--bin","milc-entropy")+$options)
        Invoke-MilcTool cargo (@("test")+$options+@("--","--test-threads=3"))
        $target=if ($env:CARGO_TARGET_DIR) {$env:CARGO_TARGET_DIR}else{"target"}
        $dist="$root\dist\windows-full"
        $null=[IO.Directory]::CreateDirectory($dist)
        Copy-Item -LiteralPath @("$target\release\milc-cli.exe","$target\release\milc-gui.exe","$target\release\milc-entropy.exe","LICENSE","NOTICE","THIRD-PARTY.md","docs\NATIVE-LICENSES.txt","docs\WINDOWS-NOTICES.txt","docs\lossy-adaptive-quality.md","docs\local-quality.md","docs\local-rate.md","benchmarks\local-rate.json","docs\lossy-atlas.md","benchmarks\lossy-atlas.json","docs\rgb-textures.md","benchmarks\rgb-textures.json","docs\adaptive-textures.md","benchmarks\adaptive-textures.json","benchmarks\local_rate.py","docs\smart-compression.md","docs\local-bands.md") -Destination $dist -Force
        Write-Output "Built $dist"
    }
} finally {
    $env:CL=$oldCL
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS=$oldTarget
    $env:MILC_JXL_DIR=$oldJ
    $env:MILC_AVIF_DIR=$oldA
    $env:MILC_JXL_SRC=$oldSrc
    Pop-Location
}
