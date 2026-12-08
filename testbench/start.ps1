param(
  [int]$Port = 8091,
  [string]$ModelDir = ""
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ModelDir) {
  $ModelDir = (Resolve-Path (Join-Path $Here "..\model")).Path
}
if (-not (Test-Path (Join-Path $ModelDir "weights\yolo_large.pt"))) {
  throw "找不到检测模型：$ModelDir\weights\yolo_large.pt"
}

$env:MODEL_DIR = $ModelDir
$env:PORT = "$Port"
$env:DEVICE = "cpu"

Write-Host "启动工具识别测试台：http://127.0.0.1:$Port"
python app.py
