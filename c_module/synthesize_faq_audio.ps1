param(
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [string]$Cases
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if (-not $Cases) { $Cases = Join-Path $PSScriptRoot 'data/faq_retest.json' }
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
$toSpeechTask = $asTask.MakeGenericMethod($streamType)

$voiceNames = @('Microsoft Yaoyao', 'Microsoft Kangkang')
$voices = foreach ($name in $voiceNames) {
    $voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
        Where-Object { $_.Language -eq 'zh-CN' -and $_.DisplayName -eq $name } |
        Select-Object -First 1
    if (-not $voice) { throw "Missing Windows voice $name" }
    $voice
}

$testCases = (Get-Content -Raw -LiteralPath $Cases -Encoding UTF8 | ConvertFrom-Json).test
$folder = New-Item -ItemType Directory -Path $OutputDir -Force
$synth = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::new()
try {
    $manifest = for ($i = 0; $i -lt $testCases.Count; $i++) {
        $case = $testCases[$i]
        if ($case.id -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid case identifier' }
        $voice = $voices[$i % $voices.Count]
        $synth.Voice = $voice
        $operation = $synth.SynthesizeTextToStreamAsync($case.text)
        $task = $toSpeechTask.Invoke($null, @($operation))
        $stream = $task.GetAwaiter().GetResult()
        try {
            $inputStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
            try {
                $file = Join-Path $folder.FullName ($case.id + '.wav')
                $outputStream = [System.IO.File]::Create($file)
                try { $inputStream.CopyTo($outputStream) }
                finally { $outputStream.Dispose() }
            } finally { $inputStream.Dispose() }
        } finally { $stream.Dispose() }
        @{
            id = $case.id
            text = $case.text
            voice = $voice.DisplayName
            wav = $case.id + '.wav'
            sha256 = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
        }
    }
    ConvertTo-Json -InputObject @($manifest) -Depth 3 |
        Set-Content -LiteralPath (Join-Path $folder.FullName 'manifest.json') -Encoding UTF8
} finally {
    $synth.Dispose()
}
