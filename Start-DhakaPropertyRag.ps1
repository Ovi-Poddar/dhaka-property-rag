[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8081,
    [ValidateNotNullOrEmpty()]
    [string]$Model = 'gpt-5.4-mini',
    [ValidateSet('text-embedding-3-small', 'text-embedding-3-large')]
    [string]$EmbeddingModel = 'text-embedding-3-small',
    [switch]$ReplaceKey
)

$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') {
    throw 'This launcher requires Windows credential encryption. Use the process-only setup on other platforms.'
}

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $python = (Get-Command python -CommandType Application).Source
}
$localAppData = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
if ([string]::IsNullOrWhiteSpace($localAppData)) {
    throw 'Windows did not return a local application data directory.'
}
$credentialDirectory = Join-Path $localAppData 'DhakaPropertyRAG'
$credentialPath = Join-Path $credentialDirectory 'openai-key.clixml'

$savedPath = $credentialPath
$previousProjectKey = Join-Path $localAppData 'LightningDocs-RAG/openai-key.clixml'
if (-not (Test-Path -LiteralPath $savedPath -PathType Leaf) -and
    (Test-Path -LiteralPath $previousProjectKey -PathType Leaf)) {
    $savedPath = $previousProjectKey
}

if ($ReplaceKey -or -not (Test-Path -LiteralPath $savedPath -PathType Leaf)) {
    $secureKey = Read-Host 'OpenAI API key (saved encrypted for this Windows account)' -AsSecureString
    if (-not $secureKey -or $secureKey.Length -eq 0) {
        throw 'No key was entered.'
    }
    $credential = [PSCredential]::new('OpenAI', $secureKey)
    $null = [IO.Directory]::CreateDirectory($credentialDirectory)
    $temporaryPath = Join-Path $credentialDirectory ([IO.Path]::GetRandomFileName())
    try {
        $credential | Export-Clixml -LiteralPath $temporaryPath
        if (Test-Path -LiteralPath $credentialPath -PathType Leaf) {
            [IO.File]::Replace($temporaryPath, $credentialPath, [NullString]::Value)
        } else {
            [IO.File]::Move($temporaryPath, $credentialPath)
        }
    } finally {
        if (Test-Path -LiteralPath $temporaryPath -PathType Leaf) {
            Remove-Item -LiteralPath $temporaryPath
        }
    }
} else {
    try {
        $credential = Import-Clixml -LiteralPath $savedPath
        if ($credential -isnot [PSCredential] -or $credential.Password.Length -eq 0) {
            throw 'Invalid saved credential.'
        }
    } catch {
        throw 'Could not read the saved key for this Windows account. Run the launcher with -ReplaceKey.'
    }
}

$previousKey = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'Process')
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:OPENAI_API_KEY = $credential.GetNetworkCredential().Password
    & $python -m dhaka_property_rag --port $Port --openai-model $Model --embedding-model $EmbeddingModel
    if ($LASTEXITCODE -ne 0) {
        throw "Dhaka Property RAG exited with code $LASTEXITCODE."
    }
} finally {
    Pop-Location
    if ($null -eq $previousKey) {
        Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
    } else {
        $env:OPENAI_API_KEY = $previousKey
    }
}
