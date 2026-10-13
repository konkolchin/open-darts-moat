# Build and push the Windows builder image used by the Windows CI jobs.
#
# Called by the windows-image-builder job (.cicd/jobs/build-images.yml). Kaniko cannot produce
# Windows images, so this runs `docker build` on a host with a Docker daemon in Windows-container
# mode. The job's variables are read from the environment:
#   DOCKER_HASH_FILES     semicolon-separated files whose content defines the image tag
#   IMAGE_NAME            image name inside the project registry
#   GMSH_PY_VER           python version passed to the Dockerfile (used only to build gmsh)
#   GMSH_REF              optional: gmsh git ref to build, overrides the version resolved below
#   DOCKER_BUILD_MEMORY   memory limit of `docker build`
#   UPDATE_DOCKER_IMAGE   "1" forces a rebuild even if the content-hash tag exists
#
# The image is tagged "sha-<content hash>"; the build is skipped when that tag is already in the
# registry. The tag handed to the downstream jobs is written to windows-builder.env (dotenv).
#
# $ErrorActionPreference is deliberately not set to Stop: the 'docker manifest inspect' miss below
# is expected and must not abort the script. Failures that matter are thrown explicitly.

# --- gmsh version ---
# Linux and local installs get gmsh from PyPI, constrained by pyproject.toml (e.g. 'gmsh<=4.13'). The
# Windows image compiles gmsh from source, so build the git tag of the same PyPI release (4.13.0 ->
# gmsh_4_13_0) to run the same gmsh everywhere. The ref is part of the content hash, so the image is
# rebuilt when the resolved release changes.
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function ConvertTo-PaddedVersion([string]$text) {
    $parts = @($text.Split('.') | ForEach-Object { [int]$_ })
    while ($parts.Count -lt 4) { $parts += 0 }
    return [version]($parts[0..3] -join '.')
}

function Test-VersionSpecifier([version]$version, [string]$specifier) {
    foreach ($clause in $specifier.Split(',')) {
        $c = $clause.Trim()
        if (-not $c) { continue }
        if ($c -notmatch '^(<=|>=|==|!=|<|>)\s*([0-9]+(\.[0-9]+)*)$') {
            throw "Unsupported gmsh version specifier '$c' in pyproject.toml"
        }
        $limit = ConvertTo-PaddedVersion $Matches[2]
        $ok = switch ($Matches[1]) {
            '<=' { $version -le $limit }
            '>=' { $version -ge $limit }
            '==' { $version -eq $limit }
            '!=' { $version -ne $limit }
            '<'  { $version -lt $limit }
            '>'  { $version -gt $limit }
        }
        if (-not $ok) { return $false }
    }
    return $true
}

if ($env:GMSH_REF) {
    $GMSH_REF = $env:GMSH_REF
    Write-Host "GMSH_REF override => $GMSH_REF"
} else {
    $pyproject = Get-Content -LiteralPath 'pyproject.toml' -Raw
    if ($pyproject -notmatch "'gmsh\s*([^']*)'") { throw "No gmsh requirement found in pyproject.toml" }
    $specifier = $Matches[1]
    Write-Host "gmsh requirement in pyproject.toml: '$specifier'"
    $pypi = Invoke-RestMethod -Uri 'https://pypi.org/pypi/gmsh/json'
    $best = $pypi.releases.PSObject.Properties |
        Where-Object { $_.Name -match '^[0-9]+(\.[0-9]+)*$' -and @($_.Value | Where-Object { -not $_.yanked }).Count -gt 0 } |
        ForEach-Object { [pscustomobject]@{ Name = $_.Name; Version = (ConvertTo-PaddedVersion $_.Name) } } |
        Where-Object { Test-VersionSpecifier $_.Version $specifier } |
        Sort-Object Version | Select-Object -Last 1
    if (-not $best) { throw "No gmsh release on PyPI satisfies '$specifier'" }
    $numbers = @($best.Name.Split('.'))
    while ($numbers.Count -lt 3) { $numbers += '0' }
    $GMSH_REF = 'gmsh_' + ($numbers -join '_')
    Write-Host "PyPI gmsh release satisfying '$specifier': $($best.Name) => git tag $GMSH_REF"
}
# Fail here rather than hours into the image build if the tag does not exist upstream.
$remoteRef = git ls-remote --tags https://gitlab.onelab.info/gmsh/gmsh.git "refs/tags/$GMSH_REF"
if (-not $remoteRef) { throw "gmsh ref '$GMSH_REF' not found in the gmsh repository" }

# --- content hash ---
$files = $env:DOCKER_HASH_FILES.Split(';') | Where-Object { $_ -ne '' } | ForEach-Object { $_.Trim() }
Write-Host "Files included in content hash: $($files -join ' ')"
$bytes = New-Object System.Collections.Generic.List[byte]
foreach ($f in $files) {
    # A silently skipped input would yield a tag that no longer tracks image content, so fail loudly.
    try {
        # Resolve to an absolute path: .NET methods resolve relative paths against
        # [Environment]::CurrentDirectory, which PowerShell does not keep in sync with $PWD.
        $full = (Resolve-Path -LiteralPath $f -ErrorAction Stop).Path
        $bytes.AddRange([System.IO.File]::ReadAllBytes($full))
    } catch {
        throw "Hash input unreadable: $f - $($_.Exception.Message)"
    }
}
# Build args affect image content too, so hash them alongside the files.
$bytes.AddRange([System.Text.Encoding]::UTF8.GetBytes("PY_VER=$env:GMSH_PY_VER;GMSH_REF=$GMSH_REF"))
$sha = [System.BitConverter]::ToString(
    [System.Security.Cryptography.SHA256]::Create().ComputeHash($bytes.ToArray())
).Replace('-', '').ToLower()
$IMAGE_TAG = "sha-" + $sha.Substring(0, 16)
$FULL_IMAGE = "$env:CI_REGISTRY_IMAGE/$env:IMAGE_NAME"
Write-Host "Docker context hash => $IMAGE_TAG"

# --- is this content already in the registry? ---
$NEEDS_BUILD = $true
if ($env:UPDATE_DOCKER_IMAGE -ne "1") {
    docker manifest inspect "${FULL_IMAGE}:${IMAGE_TAG}" *> $null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Image ${FULL_IMAGE}:${IMAGE_TAG} already exists - skipping build"
        $NEEDS_BUILD = $false
    } else {
        Write-Host "Image not found in registry - building..."
    }
} else {
    Write-Host "UPDATE_DOCKER_IMAGE=1 - forcing rebuild"
}

# --- build and push (only when needed) ---
# Push only from sources that run under a real member's account. Trigger, API and cross-project
# pipelines may lack registry write access (same rule as docker-image-builder for the Linux image).
$PUSH_OK = @('push', 'web', 'schedule', 'merge_request_event') -contains $env:CI_PIPELINE_SOURCE
# Tags besides sha-<hash>: latest follows development and the default branch only, the git tag is added
# in release-tag pipelines; neither comes from a merge request pipeline. Jobs that do not receive the
# sha-<hash> tag through the dotenv hand-off run on latest, so another branch, even a protected one,
# must not move it.
$latestBranches = @('development', $env:CI_DEFAULT_BRANCH)
$extraTags = @()
if ($env:CI_PIPELINE_SOURCE -ne 'merge_request_event') {
    if ($env:CI_COMMIT_BRANCH -and $latestBranches -contains $env:CI_COMMIT_BRANCH) { $extraTags += "${FULL_IMAGE}:latest" }
    if ($env:CI_COMMIT_TAG) { $extraTags += "${FULL_IMAGE}:$env:CI_COMMIT_TAG" }
}
if ($NEEDS_BUILD) {
    $tags = @("${FULL_IMAGE}:${IMAGE_TAG}") + $extraTags
    $tagArgs = @()
    foreach ($t in $tags) { $tagArgs += @("-t", $t) }
    docker build -m $env:DOCKER_BUILD_MEMORY --build-arg PY_VER=$env:GMSH_PY_VER --build-arg GMSH_REF=$GMSH_REF $tagArgs -f .cicd/build-windows/Dockerfile .cicd/build-windows
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
    if ($PUSH_OK) {
        foreach ($t in $tags) {
            docker push $t
            if ($LASTEXITCODE -ne 0) { throw "docker push $t failed" }
        }
    } else {
        Write-Host "Pipeline source '$env:CI_PIPELINE_SOURCE' does not push images - build only"
    }
} elseif ($PUSH_OK -and $extraTags.Count -gt 0) {
    # The content-hash image is already in the registry, typically pushed by the merge request
    # pipeline that introduced this Dockerfile. Without this step the pipeline on the protected
    # branch would skip the build and never publish latest. Add the extra tags to the existing
    # image without rebuilding it; layers are already in the registry, so the push only sends manifests.
    $sourceImage = "${FULL_IMAGE}:${IMAGE_TAG}"
    $sourceManifest = "$(docker manifest inspect $sourceImage)"
    if ($LASTEXITCODE -ne 0) { throw "docker manifest inspect $sourceImage failed" }
    $pending = @()
    foreach ($t in $extraTags) {
        $manifest = "$(docker manifest inspect $t 2>$null)"
        if ($LASTEXITCODE -ne 0 -or $manifest -ne $sourceManifest) { $pending += $t }
    }
    if ($pending.Count -eq 0) {
        Write-Host "Tags already point to $sourceImage - nothing to publish"
    } else {
        docker pull $sourceImage
        if ($LASTEXITCODE -ne 0) { throw "docker pull $sourceImage failed" }
        foreach ($t in $pending) {
            docker tag $sourceImage $t
            if ($LASTEXITCODE -ne 0) { throw "docker tag $t failed" }
            docker push $t
            if ($LASTEXITCODE -ne 0) { throw "docker push $t failed" }
            Write-Host "Published $t from the existing $sourceImage"
        }
    }
}

# --- hand the image to the build/test jobs ---
# The content-hash tag is used whenever it is in the registry (just pushed, or already there), so a
# merge request that changes the Dockerfile is tested on its own image; otherwise the jobs fall back
# to WINDOWS_BUILDER_IMAGE from .gitlab-ci.yml.
$builderImage = if ($PUSH_OK -or -not $NEEDS_BUILD) { "${FULL_IMAGE}:${IMAGE_TAG}" } else { $env:WINDOWS_BUILDER_IMAGE }
Write-Host "WINDOWS_BUILDER_IMAGE for downstream jobs => $builderImage"
[System.IO.File]::WriteAllText((Join-Path $PWD 'windows-builder.env'), "WINDOWS_BUILDER_IMAGE=$builderImage`n")

# A failed 'docker manifest inspect' above leaves a non-zero $LASTEXITCODE that must not become the job result.
exit 0
