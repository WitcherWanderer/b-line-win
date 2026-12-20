# Starts the native Windows B-Line server on one Arc Pro card. Usually called by win\start.bat.
param([Parameter(Mandatory)][string]$Model, [Parameter(Mandatory)][string]$Drafter, [int]$Port = 8084, [int]$Card = 0, [int]$Resident = 1,
      [int]$Context = 524288, [int]$ImageMinTokens = 1024, [int]$ImageMaxTokens = 4096)
$root = Split-Path $PSScriptRoot
$one = if ($env:BLINE_ONEAPI) { $env:BLINE_ONEAPI } else { "${env:ProgramFiles(x86)}\Intel\oneAPI\2026.0" }
$env:PATH = "$root\build-win;$one\bin;$env:PATH"
$env:ZE_AFFINITY_MASK = "$Card"                   # the Level Zero device number of the card
$env:ONEAPI_DEVICE_SELECTOR = 'level_zero:*'
$env:XEN_WSL = '1'; $env:XEN_WSL_ESTIMATE = '1'   # budget the card's memory the way the WSL2 setup does
$env:XEN_PLE_RESIDENT = "$Resident"               # 1 = the 20 GB table in RAM, 0 = read from disk
$env:XEN_MODEL_ENV = 'qwen4-35b-a3b'; $env:XEN_QWEN38_MROPE = '1'; $env:XEN_EFFORT_RAISE = '1'; $env:XEN_THINKING_BUDGET = '8192'
$env:XEN_DRAFTER_FEAT_TAP = '1'; $env:XEN_DECODE_WIRE = 'bf16'
# 1 image token = 32 x 32 pixels
$a = (Get-Content "$PSScriptRoot\server-args.txt" -Raw).Trim().Replace('524288', "$Context").Replace('--vision-max-pixels 1048576', "--vision-max-pixels $($ImageMaxTokens * 1024) --vision-min-pixels $($ImageMinTokens * 1024)") -split '\s+'
$a = @('--model', $Model.Replace('\', '/'), '--drafter-model', $Drafter.Replace('\', '/'), '--port', $Port) + $a
& "$root\build-win\bline-server.exe" @a
exit $LASTEXITCODE
