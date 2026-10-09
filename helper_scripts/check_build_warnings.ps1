# Fail the Windows build job when open-DARTS was compiled with warnings on development or main.
#
# Reads the OPENDARTS_WARNING_COUNT line that build_darts_cmake.bat writes to the build log.
# On other branches warnings are reported by the build but do not fail the job.
param(
    [string]$Log = 'make_darts.log'
)

$match = Select-String -Path $Log -Pattern 'OPENDARTS_WARNING_COUNT=(\d+)' | Select-Object -Last 1
$warnCount = if ($match) { [int]$match.Matches[0].Groups[1].Value } else { 0 }

if ($warnCount -gt 0 -and ($env:CI_COMMIT_BRANCH -eq "development" -or $env:CI_COMMIT_BRANCH -eq "main")) {
    Write-Host "FAILED: $warnCount open-DARTS compilation warning(s) on $($env:CI_COMMIT_BRANCH) branch"
    exit 1
}
