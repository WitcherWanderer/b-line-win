# Starts the native Windows B-Line server with Muse-Glimmer 1.5 30B on one Arc Pro card.
param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Qat, [Parameter(Mandatory)][string]$Drafter, [string]$Vision = '',
      [int]$Port = 8084, [int]$Card = 0, [int]$Context = 131072, [int]$Slots = 2, [string]$Kv = 'int8', [int]$TreeWide = 23, [string]$Name = 'Muse-Glimmer-1.5-30B-BLine-B70',
      [int]$ImageMaxTokens = 4096, [string[]]$Extra = @())
$root = Split-Path $PSScriptRoot
$one = if ($env:BLINE_ONEAPI) { $env:BLINE_ONEAPI } else { "${env:ProgramFiles(x86)}\Intel\oneAPI\2026.0" }
$env:PATH = "$root\build-win;$one\bin;$env:PATH"
$env:ZE_AFFINITY_MASK = "$Card"
$env:ONEAPI_DEVICE_SELECTOR = 'level_zero:*'
$env:XEN_WSL = '1'; $env:XEN_WSL_ESTIMATE = '1'
$env:XEN_MUSE_QAT_FULL = '1'; $env:XEN_MUSE_QAT_HEAD = '1'; $env:XEN_MUSE_QAT_ONEDNN = '1'; $env:XEN_MUSE_QAT_DIR = $Qat.Replace('\', '/')
$env:XEN_DFLASH_TREE_TEMP = '1.4'
$a = @('--model', $Base.Replace('\', '/'), '--drafter-model', $Drafter.Replace('\', '/'), '--host', '127.0.0.1', '--port', $Port, '--served-model-name', $Name,
  '--tp', 1, '--card', 0, '--slots', $Slots, '--context', $Context, '--kv', $Kv, '--drafter-int4', 1, '--draft-vocab', 0, '--drafter-cut', 0, '--drafter-tree', 7,
  '--drafter-wide', 15, '--drafter-tree-wide', $TreeWide, '--prefix-cache', 1, '--prefix-cache-gib', 4, '--warmup', 1, '--max-body-bytes', 67108864, '--sse-keepalive-ms', 5000)
if ($Vision) { $a += @('--vision', 1, '--vision-model', $Vision.Replace('\', '/'), '--vision-max-pixels', ($ImageMaxTokens * 1024), '--vision-images', 4) }
& "$root\build-win\bline-server.exe" @a @Extra
exit $LASTEXITCODE
