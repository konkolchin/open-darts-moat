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
# Step 1: Install Visual Studio Build Tools with C++ workload.
RUN curl -SL --output vs_buildtools.exe https://aka.ms/vs/17/release/vs_buildtools.exe `
    && start /w vs_buildtools.exe --quiet --wait --norestart --nocache `
       --installPath "C:\BuildTools" `
       --add Microsoft.VisualStudio.Workload.MSBuildTools `
       --add Microsoft.VisualStudio.Workload.VCTools `
       --add Microsoft.VisualStudio.ComponentGroup.NativeDesktop.Core `
       --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
       --add Microsoft.VisualStudio.Component.VC.140 `
       --add Microsoft.VisualStudio.Component.VC.v141.x86.x64 `
       --add Microsoft.VisualStudio.Component.Windows10SDK.19041 `
       --add Microsoft.VisualStudio.Component.Windows10SDK `
       --add Microsoft.Component.MSBuild `
       --includeRecommended `
    && del /q vs_buildtools.exe

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 02-windows-sdk ' + (Get-Date -Format o))"
# Step 2: Install Windows SDK (ensures rc.exe and mt.exe are available)
RUN curl.exe -SL --output winsdksetup.exe "https://go.microsoft.com/fwlink/?linkid=2272610" `
    && start /w winsdksetup.exe /features OptionId.DesktopCPPx64 /quiet /norestart `
    && del /q winsdksetup.exe

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 03-cmake ' + (Get-Date -Format o))"
# Step 3: Install CMake 3.29.3
RUN curl -SL --output cmake.zip https://github.com/Kitware/CMake/releases/download/v3.29.3/cmake-3.29.3-windows-x86_64.zip `
    && powershell -NoProfile -Command "if ((Get-FileHash cmake.zip -Algorithm SHA256).Hash -ne '6423ED300E6AA1B15C4AEAE9A7399157F53FC84A2FB7242CA64C8DFD83E5F8A6') { throw 'SHA256 mismatch: cmake.zip' }" `
    && powershell -Command "Expand-Archive -Path cmake.zip -DestinationPath C:\cmake" `
    && del /q cmake.zip

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 04-miniforge ' + (Get-Date -Format o))"
# Step 4: Install Miniforge (conda-forge). Pinned: "latest" would change the base python/conda silently.
RUN curl -SL --output miniforge.exe https://github.com/conda-forge/miniforge/releases/download/26.7.2-0/Miniforge3-26.7.2-0-Windows-x86_64.exe `
    && powershell -NoProfile -Command "if ((Get-FileHash miniforge.exe -Algorithm SHA256).Hash -ne '71CF9519087BE74FA53021219FF292BEB2FC05FA49E0BB6EB0E0B6B14FCCBAAB') { throw 'SHA256 mismatch: miniforge.exe' }" `
    && start /w miniforge.exe /S /D=C:\conda `
    && del /q miniforge.exe

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 05-git ' + (Get-Date -Format o))"
# Step 5: Install Git
RUN curl -SL --output git-installer.exe https://github.com/git-for-windows/git/releases/download/v2.45.2.windows.1/Git-2.45.2-64-bit.exe `
    && powershell -NoProfile -Command "if ((Get-FileHash git-installer.exe -Algorithm SHA256).Hash -ne 'CE022A6A19E58BBBD4823F51CF798B006B4A683B93B0616A7BB5BEEEE901DA98') { throw 'SHA256 mismatch: git-installer.exe' }" `
    && start /w git-installer.exe /VERYSILENT /NORESTART /NOCANCEL /SP- /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS /DIR="C:\Git" `
    && del /q git-installer.exe

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 06-sdk-path ' + (Get-Date -Format o))"
# Step 6: Add Windows SDK tools (rc.exe, mt.exe) to PATH
RUN powershell -Command `
    "$rcPath = (Get-ChildItem 'C:\Program Files (x86)\Windows Kits' -Recurse -Filter 'rc.exe' | Where-Object { $_.FullName -match 'x64' } | Select-Object -First 1).DirectoryName; `
    $oldPath = [Environment]::GetEnvironmentVariable('PATH','Machine'); `
    [Environment]::SetEnvironmentVariable('PATH', \"$rcPath;$oldPath\", 'Machine'); `
    Write-Host \"Added SDK path: $rcPath\""

# Step 7: Set up environment variables
# PATH is prepended to the machine value in a single step: setx truncates values
# longer than 1024 characters without an error, and expanding %PATH% there would
# also bake the build-time process PATH into the machine value.
RUN powershell -NoProfile -Command `
    "$new = 'C:\cmake\cmake-3.29.3-windows-x86_64\bin;C:\Git\cmd;C:\conda;C:\conda\Scripts;C:\conda\Library\bin;' + [Environment]::GetEnvironmentVariable('PATH','Machine'); `
    [Environment]::SetEnvironmentVariable('PATH', $new, 'Machine'); `
    Write-Host \"PATH length: $($new.Length)\""

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 08-conda-env ' + (Get-Date -Format o))"
# Step 8: Create conda environment for the gmsh build.
# Build-time only: gmsh's Python API is a pure-Python ctypes wrapper around gmsh.dll (the wheel is tagged py2.py3-none),
# so this version does NOT constrain which Python the CI matrix runs against.
ARG PY_VER=3.11
RUN C:\conda\Scripts\conda.exe create -n darts python=%PY_VER% --yes

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 09a-gmsh-clone ' + (Get-Date -Format o))"
# Step 9: Compile and install gmsh without graphical dependencies (DENABLE_FLTK=0)
# GMSH_REF is the git tag of the gmsh release that Linux and local installs get from PyPI (see
# helper_scripts/build_windows_image.ps1, which resolves it from the requirement in pyproject.toml).
# The default is only used for a manual `docker build`.
ARG GMSH_REF=gmsh_4_13_0

RUN git clone https://gitlab.onelab.info/gmsh/gmsh.git C:\src\gmsh `
    && cd C:\src\gmsh `
    && git checkout %GMSH_REF%

RUN powershell -NoProfile -Command "Write-Host ('[TIMER] 09b-gmsh-compile ' + (Get-Date -Format o))"
RUN call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat" `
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
    && nmake install

# gmsh.py looks for gmsh-<major>.<minor>.dll (for example gmsh-4.13.dll); MSVC emits plain gmsh.dll.
# The name is read from the installed gmsh.py, so it follows GMSH_REF.
RUN powershell -NoProfile -Command `
    "$name = [regex]::Match((Get-Content C:\gmsh\lib\gmsh.py -Raw), 'libname = \"(gmsh-[0-9.]+\.dll)\"').Groups[1].Value; `
    if (-not $name) { throw 'libname not found in gmsh.py' }; `
    Copy-Item C:\gmsh\lib\gmsh.dll (Join-Path C:\gmsh\lib $name); `
    Write-Host \"gmsh.dll copied to $name\""

RUN rmdir /S /Q C:\src\gmsh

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
