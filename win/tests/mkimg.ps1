Add-Type -AssemblyName System.Drawing
# Draws the pictures check_img.py sends, into build-win/testimg.
$o = Join-Path (Split-Path (Split-Path $PSScriptRoot)) 'build-win\testimg'; New-Item -ItemType Directory -Force $o | Out-Null
function New-Pic($w, $h, $draw) { $b = New-Object Drawing.Bitmap $w, $h; $g = [Drawing.Graphics]::FromImage($b); $g.SmoothingMode = 'AntiAlias'; $g.TextRenderingHint = 'AntiAlias'; $g.Clear([Drawing.Color]::White); & $draw $g; $g.Dispose(); $b }
$shapes = New-Pic 800 500 { param($g)
  $g.FillEllipse([Drawing.Brushes]::Red, 40, 60, 180, 180); $g.FillRectangle([Drawing.Brushes]::Blue, 300, 70, 170, 170)
  $g.FillPolygon([Drawing.Brushes]::Green, [Drawing.Point[]]@((New-Object Drawing.Point 650, 60), (New-Object Drawing.Point 560, 240), (New-Object Drawing.Point 740, 240)))
  $g.DrawString('ORDER 58213', (New-Object Drawing.Font 'Arial', 44), [Drawing.Brushes]::Black, 190, 340) }
$shapes.Save("$o\shapes.png", [Drawing.Imaging.ImageFormat]::Png); $shapes.Save("$o\shapes.jpg", [Drawing.Imaging.ImageFormat]::Jpeg)
$shapes.Save("$o\shapes.gif", [Drawing.Imaging.ImageFormat]::Gif); $shapes.Save("$o\shapes.bmp", [Drawing.Imaging.ImageFormat]::Bmp)
$rows = @('Item          Qty   Price', 'Bolt M6        120    14.75', 'Gasket ring     35    62.10', 'Copper pipe      8   219.99', 'Valve 3/4 in    17    48.35', 'Invoice KX-7742 due 14 March 2027')
$doc = New-Pic 1000 620 { param($g) $f = New-Object Drawing.Font 'Consolas', 22; $y = 40; foreach ($r in $rows) { $g.DrawString($r, $f, [Drawing.Brushes]::Black, 50, $y); $y += 85 } }
$doc.Save("$o\table.png", [Drawing.Imaging.ImageFormat]::Png)
$cat = New-Pic 500 400 { param($g) $g.FillRectangle([Drawing.Brushes]::Orange, 100, 100, 300, 200) }; $cat.Save("$o\orange.png", [Drawing.Imaging.ImageFormat]::Png)
