# Read-only inventory of this machine against what pnn_multiplex needs (Windows).
# Changes nothing. Exits non-zero if anything required is missing.
#
#   powershell -ExecutionPolicy Bypass -File scripts\check_requirements.ps1
#
# Package versions are NOT written here: they are read from environment\requirements-*.txt.
# Only minimums that file cannot express (Python version, RAM, disk) are set below.
# NOTE: written to mirror check_requirements.sh; NOT yet tested on a Windows machine.
$ErrorActionPreference = 'Continue'

# ---- minimums not expressible in the requirements files ----
$MinRamGB  = 8      # assumed minimum (not measured)
$MinDiskGB = 15     # assumed: three environments + ~330 MB weights + your images
$Envs = @(
  @{ Name = 'pnn-analysis'; Python = '3.11'; Req = 'requirements-analysis.txt' },
  @{ Name = 'pnn-seg';      Python = '3.11'; Req = 'requirements-seg.txt' },
  @{ Name = 'cpn';          Python = '3.8';  Req = 'requirements-cpn.txt' }
)
$CpnTag = 'v0.5'
# ------------------------------------------------------------

$Root = Split-Path -Parent $PSScriptRoot
$script:Fail = $false
function Row($Item, $Status, $Detail) {
  '{0,-30} {1,-8} {2}' -f $Item, $Status, $Detail
  if ($Status -in 'FAIL', 'MISSING') { $script:Fail = $true }
}
function CfgValue($Key) {
  $m = Select-String -Path (Join-Path $Root 'config.yaml') -Pattern "^\s*${Key}:\s*([^\s#]+)" | Select-Object -First 1
  if ($m) { $m.Matches[0].Groups[1].Value }
}
function AbsPath($p) { if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $Root $p } }

'{0,-30} {1,-8} {2}' -f 'ITEM', 'STATUS', 'DETAIL'
'{0,-30} {1,-8} {2}' -f '----', '------', '------'

# ---- machine ----
$os = Get-CimInstance Win32_OperatingSystem
Row 'operating system' 'INFO' "$($os.Caption) $($os.Version), $($env:PROCESSOR_ARCHITECTURE)"
$ramGB = [math]::Floor($os.TotalVisibleMemorySize / 1MB)
Row 'RAM' $(if ($ramGB -ge $MinRamGB) { 'PASS' } else { 'FAIL' }) "$ramGB GB (min $MinRamGB)"
$drive = (Get-Item $Root).PSDrive
$diskGB = [math]::Floor($drive.Free / 1GB)
Row 'free disk' $(if ($diskGB -ge $MinDiskGB) { 'PASS' } else { 'FAIL' }) "$diskGB GB free (min $MinDiskGB)"
$gpu = (Get-CimInstance Win32_VideoController | Select-Object -First 1).Name
Row 'accelerator' 'INFO' $(if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "NVIDIA GPU: $gpu" } else { "none usable found ($gpu); detection runs on CPU" })

# ---- tools ----
if (Get-Command git -ErrorAction SilentlyContinue) { Row 'git' 'PASS' (git --version) } else { Row 'git' 'MISSING' 'not on PATH' }
if (Get-Command make -ErrorAction SilentlyContinue) { Row 'make' 'PASS' 'found' } else { Row 'make' 'INFO' 'not found; optional on Windows, run the python commands from the Makefile instead (see README)' }
$haveConda = [bool](Get-Command conda -ErrorAction SilentlyContinue)
if ($haveConda) { Row 'conda' 'PASS' (conda --version) } else { Row 'conda' 'MISSING' 'not on PATH (install Miniconda; open a NEW terminal afterwards)' }

# ---- environments ----
$problems = @()
foreach ($e in $Envs) {
  $name = $e.Name; $req = Join-Path $Root "environment\$($e.Req)"
  if (-not $haveConda) { Row "env: $name" 'MISSING' 'conda not available'; continue }
  $known = (conda env list) | ForEach-Object { ($_ -split '\s+')[0] }
  if ($known -notcontains $name) { Row "env: $name" 'MISSING' 'not created'; continue }
  $py = (conda run -n $name python -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
  if ($py -ne $e.Python) { Row "env: $name" 'FAIL' "python $py, need $($e.Python)"; continue }
  $out = conda run -n $name python -I (Join-Path $Root 'scripts\_check_packages.py') $req 2>&1 | ForEach-Object { "$_" }
  $summary = $out | Where-Object { $_ -match '^\d+ \d+ \d+ \d+$' } | Select-Object -First 1
  if (-not $summary) { Row "env: $name" 'FAIL' 'package check could not run'; continue }
  $n = $summary -split ' '
  if ([int]$n[2] -eq 0 -and [int]$n[3] -eq 0) { Row "env: $name" 'PASS' "python $py, $($n[1])/$($n[0]) pinned packages match" }
  else {
    Row "env: $name" 'FAIL' "python $py, packages: $summary (pinned ok missing wrong)"
    $problems += "[$name]"; $problems += ($out | Where-Object { $_ -match '^(missing|wrong)' } | Select-Object -First 8)
  }
}

# ---- external PNN detector ----
$repo = AbsPath (CfgValue 'cpn_repo'); $model = AbsPath (CfgValue 'pnn_model')
if (Test-Path (Join-Path $repo 'predict.py')) {
  $tag = (git -C $repo describe --tags --exact-match 2>$null)
  if ($tag -eq $CpnTag) { Row 'PNN detector repo' 'PASS' "$repo @ $tag" }
  else { Row 'PNN detector repo' 'WARN' "at '$(git -C $repo describe --tags --always)', weights are for $CpnTag (OK only if you know this commit works)" }
} else { Row 'PNN detector repo' 'MISSING' "$repo (needed only for PNN detection)" }
if (Test-Path $model) { Row 'PNN weights' 'PASS' $model } else { Row 'PNN weights' 'MISSING' "$model (needed only for PNN detection)" }

if ($problems) { ''; 'Package problems (first few per environment):'; $problems }
''
if (-not $script:Fail) { 'All requirements met.'; exit 0 }
'Something is missing. Preview the fix with:  powershell -File scripts\install.ps1 -DryRun'
exit 1
