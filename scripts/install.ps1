# Install what scripts\check_requirements.ps1 finds missing, and nothing else (Windows).
#
#   powershell -File scripts\install.ps1 -DryRun   # list what would be installed; change nothing
#   powershell -File scripts\install.ps1           # list it, ask, then install
#   powershell -File scripts\install.ps1 -Yes      # skip the question (CI)
#   powershell -File scripts\install.ps1 -NoPnn    # skip the PNN detector (env cpn, repo, weights)
#
# Package versions are NOT written here: pip installs from environment\requirements-*.txt.
# Safe to re-run. Does not request admin rights; winget may prompt by itself.
# NOTE: written to mirror install.sh; NOT yet tested on a Windows machine.
param([switch]$DryRun, [switch]$Yes, [switch]$NoPnn)
$ErrorActionPreference = 'Stop'

$Envs = @(
  @{ Name = 'pnn-analysis'; Python = '3.11'; Req = 'requirements-analysis.txt' },
  @{ Name = 'pnn-seg';      Python = '3.11'; Req = 'requirements-seg.txt' },
  @{ Name = 'cpn';          Python = '3.8';  Req = 'requirements-cpn.txt' }
)
$CpnUrl = 'https://github.com/ciampluca/counting_perineuronal_nets'
$CpnTag = 'v0.5'
$WeightsUrl = 'https://github.com/ciampluca/counting_perineuronal_nets/releases/download/v0.5/pnn_v2_fasterrcnn_640.zip'

$Root = Split-Path -Parent $PSScriptRoot
function CfgValue($Key) {
  $m = Select-String -Path (Join-Path $Root 'config.yaml') -Pattern "^\s*${Key}:\s*([^\s#]+)" | Select-Object -First 1
  if ($m) { $m.Matches[0].Groups[1].Value }
}
function AbsPath($p) { if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $Root $p } }

$Plan = New-Object System.Collections.ArrayList   # each: @{ Label; Show; Run (scriptblock) }
$Manual = New-Object System.Collections.ArrayList
function Add-Step($Label, $Show, [scriptblock]$Run) { [void]$Plan.Add(@{ Label = $Label; Show = $Show; Run = $Run }) }

# ---- system tools ----
$haveWinget = [bool](Get-Command winget -ErrorAction SilentlyContinue)
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  if ($haveWinget) { Add-Step 'install git (winget)' 'winget install --id Git.Git -e' { winget install --id Git.Git -e } }
  else { [void]$Manual.Add('git is missing. Install it from https://git-scm.com/download/win') }
}
$haveConda = [bool](Get-Command conda -ErrorAction SilentlyContinue)
if (-not $haveConda) {
  if ($haveWinget) { Add-Step 'install Miniconda (winget)' 'winget install --id Anaconda.Miniconda3 -e' { winget install --id Anaconda.Miniconda3 -e } }
  else { [void]$Manual.Add('conda is missing. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html') }
  [void]$Manual.Add('After conda is installed, OPEN A NEW TERMINAL and re-run this script to create the environments.')
}

# ---- environments ----
if ($haveConda) {
  $known = (conda env list) | ForEach-Object { ($_ -split '\s+')[0] }
  foreach ($e in $Envs) {
    $name = $e.Name; $py = $e.Python; $req = Join-Path $Root "environment\$($e.Req)"
    if ($NoPnn -and $name -eq 'cpn') { continue }
    $pip = [scriptblock]::Create("conda run --no-capture-output -n $name python -m pip install -r `"$req`"")
    if ($known -notcontains $name) {
      Add-Step "create env $name (python $py)" "conda create -y -n $name python=$py pip" ([scriptblock]::Create("conda create -y -n $name python=$py pip"))
      Add-Step "pip install pinned packages into $name" "conda run -n $name python -m pip install -r $req" $pip
    } else {
      conda run -n $name python -I (Join-Path $Root 'scripts\_check_packages.py') $req *> $null
      if ($LASTEXITCODE -ne 0) { Add-Step "fix packages in existing env $name" "conda run -n $name python -m pip install -r $req" $pip }
    }
  }
}

# ---- PNN detector repo + weights ----
if (-not $NoPnn) {
  $repo = AbsPath (CfgValue 'cpn_repo'); $model = AbsPath (CfgValue 'pnn_model')
  $zip = Join-Path $Root 'model_zoo\pnn_v2_fasterrcnn_640.zip'
  if (-not (Test-Path (Join-Path $repo 'predict.py'))) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
      Add-Step "clone the PNN detector repo at $CpnTag into $repo" "git clone --branch $CpnTag $CpnUrl $repo" ([scriptblock]::Create("git clone --branch $CpnTag $CpnUrl `"$repo`""))
    } else { [void]$Manual.Add("Clone $CpnUrl (tag $CpnTag) into $repo once git is installed.") }
  }
  if (-not (Test-Path $model)) {
    Add-Step 'download the PNN weights (~330 MB) from the project''s v0.5 release' "Invoke-WebRequest $WeightsUrl -OutFile $zip" ([scriptblock]::Create("Invoke-WebRequest -Uri '$WeightsUrl' -OutFile '$zip'"))
    Add-Step 'unzip the weights into model_zoo\' "Expand-Archive $zip -DestinationPath model_zoo" ([scriptblock]::Create("Expand-Archive -Force -Path '$zip' -DestinationPath '$(Join-Path $Root 'model_zoo')'"))
  }
}

# ---- report, confirm, run ----
if ($Plan.Count -eq 0 -and $Manual.Count -eq 0) { 'Nothing to install: all requirements are met.'; exit 0 }
if ($Plan.Count -gt 0) {
  'This script would:'; $i = 1
  foreach ($s in $Plan) { '  {0}. {1}' -f $i, $s.Label; "       > $($s.Show)"; $i++ }
}
if ($Manual.Count -gt 0) { ''; 'Manual steps (this script will not do these):'; $Manual | ForEach-Object { "  - $_" } }
if ($DryRun) { ''; '(dry run: nothing was changed)'; exit 0 }
if ($Plan.Count -eq 0) { exit 1 }
if (-not $Yes) {
  $answer = Read-Host "`nProceed? [y/N]"
  if ($answer -notmatch '^(y|yes)$') { 'Aborted; nothing changed.'; exit 1 }
}
New-Item -ItemType Directory -Force -Path (Join-Path $Root 'model_zoo') | Out-Null
foreach ($s in $Plan) {
  ''; ">> $($s.Label)"
  & $s.Run
  if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) { Write-Error "FAILED: $($s.Label)"; exit 1 }
}
''; 'Done. Verifying:'
& (Join-Path $Root 'scripts\check_requirements.ps1')
