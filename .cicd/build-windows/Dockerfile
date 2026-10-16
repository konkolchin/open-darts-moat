# escape=`

FROM mcr.microsoft.com/windows/servercore:ltsc2022

SHELL ["cmd", "/S", "/C"]

# [TIMER] markers below print a timestamp before each expensive step, so a
# slow or hung build can be attributed from the job log (steps run in order,
# so consecutive markers bracket each step). They call powershell rather than
# echoing %TIME% because cmd expands %TIME% once when it parses a whole &&
# chain - every marker in a step would print the same value. Cached steps do
# not re-run, so their markers will not reappear.

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 01-vs-buildtools ' + (Get-Date -Format o))"
# Step 1: Install Visual Studio Build Tools: the C++ workload with the latest MSVC toolset (v143) and Windows SDK
# 10.0.26100, which also provides rc.exe and mt.exe.
# The workload requires the Edge WebView2 runtime, which only IDE components use. Its updater would install new
# versions during later steps and in job containers, so the runtime and the updater are removed. So is the package
# cache of the installers, which is only needed to repair or uninstall them. All of this happens in this step:
# files deleted in a later step would still take space in the image.
RUN curl -SL --output vs_buildtools.exe https://aka.ms/vs/17/release/vs_buildtools.exe `
    && start /w vs_buildtools.exe --quiet --wait --norestart --nocache `
       --installPath "C:\BuildTools" `
       --add Microsoft.VisualStudio.Workload.VCTools `
       --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
       --add Microsoft.VisualStudio.Component.Windows11SDK.26100 `
    && del /q vs_buildtools.exe `
    && powershell -NoProfile -Command `
       "Get-ScheduledTask -TaskName 'MicrosoftEdgeUpdate*' -ErrorAction SilentlyContinue | Unregister-ScheduledTask -Confirm:$false; `
       Get-Service -Name 'edgeupdate*' -ErrorAction SilentlyContinue | ForEach-Object { Stop-Service $_.Name -Force; sc.exe delete $_.Name }; `
       Get-Process | Where-Object { $_.Path -like 'C:\Program Files (x86)\Microsoft\*' } | Stop-Process -Force; `
       'C:\Program Files (x86)\Microsoft\EdgeWebView', 'C:\Program Files (x86)\Microsoft\EdgeCore', `
       'C:\Program Files (x86)\Microsoft\EdgeUpdate', 'C:\ProgramData\Package Cache' | `
       Where-Object { Test-Path $_ } | Remove-Item -Recurse -Force"

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 02-cmake ' + (Get-Date -Format o))"
# Step 2: Install CMake 3.29.3
RUN curl -SL --output cmake.zip https://github.com/Kitware/CMake/releases/download/v3.29.3/cmake-3.29.3-windows-x86_64.zip `
    && powershell -NoProfile -Command "if ((Get-FileHash cmake.zip -Algorithm SHA256).Hash -ne '6423ED300E6AA1B15C4AEAE9A7399157F53FC84A2FB7242CA64C8DFD83E5F8A6') { throw 'SHA256 mismatch: cmake.zip' }" `
    && powershell -Command "Expand-Archive -Path cmake.zip -DestinationPath C:\cmake" `
    && del /q cmake.zip

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 03-miniforge ' + (Get-Date -Format o))"
# Step 3: Install Miniforge (conda-forge). Pinned: "latest" would change the base python/conda silently.
# The package cache C:\conda\pkgs is removed here and in step 7: an image layer stores each file that conda
# hard-links from it into an environment twice, and conda downloads packages again when it needs them.
RUN curl -SL --output miniforge.exe https://github.com/conda-forge/miniforge/releases/download/26.7.2-0/Miniforge3-26.7.2-0-Windows-x86_64.exe `
    && powershell -NoProfile -Command "if ((Get-FileHash miniforge.exe -Algorithm SHA256).Hash -ne '71CF9519087BE74FA53021219FF292BEB2FC05FA49E0BB6EB0E0B6B14FCCBAAB') { throw 'SHA256 mismatch: miniforge.exe' }" `
    && start /w miniforge.exe /S /D=C:\conda `
    && del /q miniforge.exe `
    && rmdir /S /Q C:\conda\pkgs

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 04-git ' + (Get-Date -Format o))"
# Step 4: Install Git
RUN curl -SL --output git-installer.exe https://github.com/git-for-windows/git/releases/download/v2.45.2.windows.1/Git-2.45.2-64-bit.exe `
    && powershell -NoProfile -Command "if ((Get-FileHash git-installer.exe -Algorithm SHA256).Hash -ne 'CE022A6A19E58BBBD4823F51CF798B006B4A683B93B0616A7BB5BEEEE901DA98') { throw 'SHA256 mismatch: git-installer.exe' }" `
    && start /w git-installer.exe /VERYSILENT /NORESTART /NOCANCEL /SP- /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /DIR="C:\Git" `
    && del /q git-installer.exe

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 05-sdk-path ' + (Get-Date -Format o))"
# Step 5: Add Windows SDK tools (rc.exe, mt.exe) to PATH
RUN powershell -Command `
    "$rcPath = (Get-ChildItem 'C:\Program Files (x86)\Windows Kits' -Recurse -Filter 'rc.exe' | Where-Object { $_.FullName -match 'x64' } | Select-Object -First 1).DirectoryName; `
    $oldPath = [Environment]::GetEnvironmentVariable('PATH','Machine'); `
    [Environment]::SetEnvironmentVariable('PATH', \"$rcPath;$oldPath\", 'Machine'); `
    Write-Host \"Added SDK path: $rcPath\""

# Step 6: Set up environment variables
# PATH is prepended to the machine value in a single step: setx truncates values
# longer than 1024 characters without an error, and expanding %PATH% there would
# also bake the build-time process PATH into the machine value.
RUN powershell -NoProfile -Command `
    "$new = 'C:\cmake\cmake-3.29.3-windows-x86_64\bin;C:\Git\cmd;C:\conda;C:\conda\Scripts;C:\conda\Library\bin;' + [Environment]::GetEnvironmentVariable('PATH','Machine'); `
    [Environment]::SetEnvironmentVariable('PATH', $new, 'Machine'); `
    Write-Host \"PATH length: $($new.Length)\""

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 07-conda-env ' + (Get-Date -Format o))"
# Step 7: Create conda environment for the gmsh build.
# Build-time only: gmsh's Python API is a pure-Python ctypes wrapper around gmsh.dll (the wheel is tagged py2.py3-none),
# so this version does NOT constrain which Python the CI matrix runs against.
ARG PY_VER=3.11
RUN C:\conda\Scripts\conda.exe create -n darts python=%PY_VER% --yes `
    && rmdir /S /Q C:\conda\pkgs

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 08-gmsh ' + (Get-Date -Format o))"
# Step 8: Compile and install gmsh without graphical dependencies (DENABLE_FLTK=0)
# GMSH_REF is the git tag of the gmsh release that Linux and local installs get from PyPI (see
# helper_scripts/build_windows_image.ps1, which resolves it from the requirement in pyproject.toml).
# The default is only used for a manual `docker build`.
# The sources and the build tree are removed in the same step, so that they take no space in the image.
ARG GMSH_REF=gmsh_4_13_0

RUN git clone --depth 1 --branch %GMSH_REF% https://gitlab.onelab.info/gmsh/gmsh.git C:\src\gmsh `
    && call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat" `
    && call C:\conda\Scripts\activate.bat darts `
    && mkdir C:\src\gmsh\build `
    && cd C:\src\gmsh\build `
    && cmake .. -G "NMake Makefiles" `
       -DCMAKE_BUILD_TYPE=Release `
       -DCMAKE_INSTALL_PREFIX=C:/gmsh `
       -DENABLE_FLTK=0 `
       -DENABLE_BUILD_DYNAMIC=1 `
       -DENABLE_OPENMP=0 `
       -DENABLE_TESTS=0 `
       -DPython3_ROOT_DIR=C:/conda/envs/darts `
       -DPython3_EXECUTABLE=C:/conda/envs/darts/python.exe `
    && nmake `
    && nmake install `
    && cd /d C:\ `
    && rmdir /S /Q C:\src\gmsh

# gmsh.py looks for gmsh-<major>.<minor>.dll (for example gmsh-4.13.dll); MSVC emits plain gmsh.dll.
# The name is read from the installed gmsh.py, so it follows GMSH_REF.
RUN powershell -NoProfile -Command `
    "$name = [regex]::Match((Get-Content C:\gmsh\lib\gmsh.py -Raw), 'libname = \"(gmsh-[0-9.]+\.dll)\"').Groups[1].Value; `
    if (-not $name) { throw 'libname not found in gmsh.py' }; `
    Copy-Item C:\gmsh\lib\gmsh.dll (Join-Path C:\gmsh\lib $name); `
    Write-Host \"gmsh.dll copied to $name\""

RUN powershell -NoProfile -Command `
    "$new = 'C:\gmsh\bin;C:\gmsh\lib;' + [Environment]::GetEnvironmentVariable('PATH','Machine'); `
    [Environment]::SetEnvironmentVariable('PATH', $new, 'Machine'); `
    Write-Host \"PATH length: $($new.Length)\""
# PYTHONPATH makes this headless Gmsh the one that is imported; the PyPI build needs graphical libraries that
# Server Core does not have. pip also finds it there and counts it as the installed gmsh, but cannot replace it
# (no RECORD file): install open-darts in this image without pip --upgrade.
RUN setx /M PYTHONPATH "C:\gmsh\lib"

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 99-image-complete ' + (Get-Date -Format o))"

# Load the MSVC developer environment, then run the container command in it
ENTRYPOINT ["cmd", "/c", "C:\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat", "&&"]
CMD ["cmd"]
