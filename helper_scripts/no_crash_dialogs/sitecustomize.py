"""Keep Windows Debug builds of open-DARTS from opening modal crash dialogs.

Python imports sitecustomize at start-up when its folder is on PYTHONPATH, so every
process of a run (pytest, darts, subprocesses) gets this without code changes:

    set PYTHONPATH=<repo>\\helper_scripts\\no_crash_dialogs;%PYTHONPATH%                  (cmd)
    $env:PYTHONPATH = "<repo>\\helper_scripts\\no_crash_dialogs;$env:PYTHONPATH"   (PowerShell)

A Debug (/MDd) build checks container bounds and _ASSERTs; a failure opens the
"Abort / Retry / Ignore" (debug) box and the process waits for a click, so a
non-interactive run hangs. With this module:
- Debug CRT reports go to stderr, e.g. "valarray(416) : Assertion failed: valarray
  subscript out of range", and the process ends (exit code 3 or 0xC0000409).
- abort() shows no message box and does not call Windows Error Reporting.
- SetErrorMode suppresses the "stopped working / debug" box of a crash (access
  violation); faulthandler prints the Python stack of the crash to stderr.

It does nothing on other platforms, and the CRT part does nothing for a Release
build, which does not load the Debug CRT (ucrtbased.dll). To debug a crash
interactively, leave this folder off PYTHONPATH and press Retry in the dialog.
"""

import ctypes
import faulthandler
import sys

if sys.platform == 'win32':
    faulthandler.enable()

    SEM_FAILCRITICALERRORS = 0x0001
    SEM_NOGPFAULTERRORBOX = 0x0002
    SEM_NOOPENFILEERRORBOX = 0x8000
    ctypes.windll.kernel32.SetErrorMode(
        SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    )

    try:
        # the Debug CRT; every /MDd extension module shares its report state
        crt = ctypes.CDLL('ucrtbased.dll')
    except OSError:
        crt = None
    if crt is not None:
        _CRTDBG_MODE_FILE = 0x1
        _CRTDBG_FILE_STDERR = ctypes.c_void_p(-5)
        crt._CrtSetReportFile.argtypes = [ctypes.c_int, ctypes.c_void_p]
        for report_type in (0, 1, 2):  # _CRT_WARN, _CRT_ERROR, _CRT_ASSERT
            crt._CrtSetReportMode(report_type, _CRTDBG_MODE_FILE)
            crt._CrtSetReportFile(report_type, _CRTDBG_FILE_STDERR)
        _WRITE_ABORT_MSG = 0x1
        _CALL_REPORTFAULT = 0x2
        crt._set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT)
