param([ValidateSet(0,1,5)][int]$Frames = 0)
# Windows PowerShell 5.1. Bind the exact external video device, never the default.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Devices.Enumeration.DeviceInformation,Windows.Devices.Enumeration,ContentType=WindowsRuntime]
$null = [Windows.Devices.Enumeration.DeviceClass,Windows.Devices.Enumeration,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCapture,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.Capture.MediaCaptureInitializationSettings,Windows.Media.Capture,ContentType=WindowsRuntime]
$null = [Windows.Media.MediaProperties.ImageEncodingProperties,Windows.Media.MediaProperties,ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$extensions = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Length -eq 1
}
$generic = $extensions | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$action = $extensions | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' } | Select-Object -First 1
function Wait-CameraOperation($Operation, [Type]$ResultType) {
    $method = if ($ResultType) { $generic.MakeGenericMethod($ResultType) } else { $action }
    $task = $method.Invoke($null, @($Operation))
    try {
        if (-not $task.Wait(4000)) { $Operation.Cancel(); throw 'timeout' }
    } catch {
        $cause = $_.Exception.GetBaseException()
        [Console]::Error.WriteLine(('camera {0} 0x{1:X8}' -f $phase,$cause.HResult))
        throw
    }
    if ($ResultType) { $task.Result }
}
$devices = Wait-CameraOperation ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync(
    [Windows.Devices.Enumeration.DeviceClass]::VideoCapture)) ([Windows.Devices.Enumeration.DeviceInformationCollection])
$camera = @($devices | Where-Object { $_.Name -eq 'GENERAL WEBCAM' -and $_.IsEnabled })
if ($camera.Count -ne 1 -or -not $camera[0].Id) { throw 'external camera missing or ambiguous' }
$settings = New-Object Windows.Media.Capture.MediaCaptureInitializationSettings
$settings.VideoDeviceId = $camera[0].Id
$settings.StreamingCaptureMode = [Windows.Media.Capture.StreamingCaptureMode]::Video
$settings.SharingMode = [Windows.Media.Capture.MediaCaptureSharingMode]::ExclusiveControl
$encoding = [Windows.Media.MediaProperties.ImageEncodingProperties]::CreatePng()
if ($Frames -eq 0) { Write-Output 'GENERAL WEBCAM present'; exit 0 }
$source = New-Object Windows.Media.Capture.MediaCapture
$output = [Console]::OpenStandardOutput()
try {
    $phase = 'initialize'
    Wait-CameraOperation ($source.InitializeAsync($settings))
    Start-Sleep -Milliseconds 350
    $phase = 'photo'
    for ($i=0; $i -lt $Frames; $i++) {
        $memory = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
        try {
            Wait-CameraOperation ($source.CapturePhotoToStreamAsync($encoding,$memory))
            $memory.Seek(0)
            $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($memory)
            $stream.CopyTo($output)
            $output.Flush()
            $stream.Dispose()
        } finally { $memory.Dispose() }
    }
} finally { $source.Dispose() }
