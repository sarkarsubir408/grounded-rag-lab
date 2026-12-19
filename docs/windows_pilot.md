# Controlled six-case Windows pilot

**Blocked before live scoring.** Use the original private archive outside
the repository. Its SHA-256 and all ten manifest entries matched here.
All 83 wheel hashes matched their respective name/version lock entries.
These are file checks. The nine historical mocked tests and the lost
146-test checkout are separate records. Neither establishes a live score.

The previous Windows failure recorded three blocked `subprocess.Popen`
events by the mock DAG check in `preflight`, before the first Ollama
request. The message about outbound activity does not establish a network
connection or identify the caller. The diagnostic adds a location-only
audit observer before the original blocking hook. It checks the original
manifest digest and file hashes, verifies the runtime lock, then runs
only the mock DAG. It never clears blocked events. In Linux the original
guard still rejected a synthetic Popen audit event while the observer
printed module/function/line only. No Windows or live judge result yet.

## PowerShell from the research checkout

Use a fresh PowerShell session, a trusted checkout and the original ZIP.
Leave prior extractions and failure records intact. Stop on any error.
Use a clean temporary working directory with owner-only write access.
Disconnect external networking including VPN before the pilot, keeping
loopback available. Do not download models or install into the app.

```powershell
$diagnostic = (Resolve-Path .\scripts\diagnose_pilot.py).Path
$zip = Join-Path $HOME 'Downloads\Milestone-8-Windows-DeepEval-Pilot.zip'
$expected = 'da2b6795f5d616c2eab1b7813fa34ae9ca9a4aaea636a10cefce6a94cb19a5ba'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne $expected) { throw 'Wrong archive' }
$work = Join-Path $HOME ('m8-check-' + [guid]::NewGuid().ToString('N'))
Expand-Archive -LiteralPath $zip -DestinationPath $work
$files = @(Get-ChildItem -LiteralPath $work -Recurse -File -Filter bundle.sha256)
if ($files.Count -ne 1) { throw 'Expected one manifest' }
Set-Location -LiteralPath $files[0].DirectoryName
Get-Content .\bundle.sha256 | ForEach-Object {
    $hash, $name = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash -ne $hash) { throw $name }
}
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONHASHSEED = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
py -3.11 -m venv .pilot-venv
if ($LASTEXITCODE) { throw 'Need x64 Windows CPython 3.11' }
$python = ".\.pilot-venv\Scripts\python.exe"
& $python -m pip install --disable-pip-version-check --no-index --find-links .\wheelhouse --only-binary=:all: --require-hashes -r requirements-win-py311.lock
if ($LASTEXITCODE) { throw 'Locked install failed' }
& $python -m pip check
if ($LASTEXITCODE) { throw 'Dependency mismatch' }
& $python -P -B $diagnostic --offline-host
if ($LASTEXITCODE) { throw 'Stop and preserve diagnostic output' }
& $python -B selfcheck.py
if ($LASTEXITCODE) { throw 'Self-check failed' }
```

If a process is blocked, retain the event and module/function/line trace
locally for review. Do not whitelist subprocesses, edit the frozen runner,
disable the guard or assume a particular library caused it. Stop if the
diagnostic emits any process events even if another package catches errors.

## Live readiness on the isolated host only

Start the existing local Ollama app if needed. Confirm the installed
`qwen3:4b` and a listener on 127.0.0.1:11434. Stop on any non-loopback
binding, absent weights, cloud model or unavailable server.

```powershell
ollama --version
ollama list
Get-NetTCPConnection -LocalPort 11434 -State Listen | Select-Object LocalAddress,LocalPort
```

Run only after checking the above. Preflight makes two live synthetic
structured-output probes, one per path. Verify the saved digest, local
hardware, settings and both results before continuing.

```powershell
$note = Read-Host 'Enter actual CPU/GPU and how the host is offline'
if (-not $note.Trim()) { throw 'Hardware and isolation required' }
& $python -B pilot.py .\m8-preflight --preflight-only --offline-host --hardware-note $note
if ($LASTEXITCODE) { throw 'Inspect m8-preflight\execution_failure.json if present' }
Get-Content .\m8-preflight\preflight.json
```

Only after successful review, use the fresh output directory below.
The runner repeats preflight. Keep the same host and model throughout.

```powershell
& $python -B pilot.py .\m8-pilot-run --offline-host --hardware-note $note
if ($LASTEXITCODE) { throw 'Preserve m8-pilot-run and stop' }
Get-Content .\m8-pilot-run\scoring.json
```

Stop on missing results, blocked activity, identity changes or malformed
output. Otherwise the same reviewer performs the paired timed audit once.

```powershell
& $python -B audit.py .\m8-pilot-run
if ($LASTEXITCODE) { throw 'Preserve the audit folder and stop' }
Get-Content .\m8-pilot-run\timed_audit\decision.json
```

Keep outputs private. Use only CS-01/05/06/13/14/15, previously viewed,
owner-approved AI-assisted labels. Apply the bundled frozen protocol,
including complete traces, exact quotes, no silently scored failures,
zero outbound attempts or paid calls, at most six calls per answer per
path, no lower answer agreement and at least 20% combined export and review
time savings. Retain the custom evaluator pending evidence. The 24-case
confirmation requires independent reviewers and separate approval.
