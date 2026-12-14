param([string]$src, [string]$out)
New-Item -ItemType Directory -Force $out | Out-Null
Get-ChildItem $out -Filter *.png | Remove-Item -Confirm:$false
$ppt = New-Object -ComObject PowerPoint.Application
try {
  $pres = $ppt.Presentations.Open($src, -1, 0, 0)
  for ($i = 1; $i -le $pres.Slides.Count; $i++) { $pres.Slides.Item($i).Export((Join-Path $out ("s{0:D2}.png" -f $i)), "PNG", 1600, 900) }
  "rendered $($pres.Slides.Count)"
  $pres.Close()
} finally { $ppt.Quit() }
