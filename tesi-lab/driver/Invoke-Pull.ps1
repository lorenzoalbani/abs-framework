#requires -Version 7.0
<#
.SYNOPSIS
  Pull headless di TUTTI gli agenti del lab: porta in locale lo stato DEPLOYATO
  (incluse le settings messe in UI, non push-abili) come snapshot agents-as-code.

.DESCRIPTION
  Per ogni cartella-agente con binding (.mcs/conn.json) esegue:
      pac copilot pull --project-dir <dir>
  (usa il binding; NIENTE --environment — agents-as-code-reference §P2/§5).

  DEFAULT = SNAPSHOT: copia driver/agents/ -> driver/agents-pulled/ e pulla NELLA COPIA,
  così il path di build (agents/) resta la fonte di verità (regola harness F4:
  «pull fuori dal path di build · author-locale + push = fonte di verità»).
  Con -InPlace pulla direttamente in driver/agents/ (SOVRASCRIVE l'autoring locale con
  lo stato cloud — usalo solo se vuoi che il deployato diventi la fonte di verità).

  Il pull è pulito perché il seme è file-upload-free (knowledge reference-based). Il crash
  F4 (System.InvalidOperationException in SyncDataverseClient.DownloadKnowledgeFileAsync)
  colpisce solo i create-born con file-knowledge penzolante. ⚠️ pac ESCE 0 anche sul crash
  -> il successo si valida sull'OUTPUT (assenza di Exception/InvalidOperation) + presenza di
  agent.mcs.yml, NON sull'exit code.

  Pull post-publish dà lo schema più completo (agents-as-code-reference §5 P3): gli agenti
  sono pubblicati, quindi lo snapshot cattura lo stato pieno (settings UI comprese).

.NOTES
  Modalita' GUIDA: questo script lo lanci TU (profilo `pac auth` attivo sul tenant di lab).
  Copilot NON esegue comandi sul tenant. Catena completa (ref §5):
      create -> bind -> author -> push -> [settings in UI] -> pull -> publish

.EXAMPLE
  ./Invoke-Pull.ps1 -DryRun
  # piano: elenca cosa verrebbe pullato e dove, senza copiare né chiamare pac.

.EXAMPLE
  ./Invoke-Pull.ps1
  # SNAPSHOT di tutti i 57 in driver/agents-pulled/ (build path intatto).

.EXAMPLE
  ./Invoke-Pull.ps1 -Only v01,v08 -InPlace
  # pull IN-PLACE di 2 agenti (accetta variant_id vNN o schema_name crbab_tlabNN).
#>
[CmdletBinding()]
param(
    [string]$AgentsRoot,          # sorgente: cartelle-agente bound (default driver/agents)
    [string]$OutRoot,             # destinazione snapshot (default driver/agents-pulled)
    [string]$Csv,                 # variants.csv (per il filtro -Only e le etichette di log)
    [string[]]$Only,              # filtro: variant_id (v01) o schema_name (crbab_tlab01)
    [switch]$InPlace,             # pulla in AgentsRoot senza copiare (sovrascrive l'autoring)
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# .NET usa Environment.CurrentDirectory (dir d'avvio della shell), non $PWD di pwsh:
# risolviamo tutto in assoluto (come Invoke-FaseB.ps1).
function Resolve-Abs {
    param([string]$Path)
    if (-not $Path) { return $Path }
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path (Get-Location).Path $Path }
    [IO.Path]::GetFullPath($Path)
}

if (-not $AgentsRoot) { $AgentsRoot = Join-Path $root 'agents' }
if (-not $OutRoot) { $OutRoot = Join-Path $root 'agents-pulled' }
if (-not $Csv) { $Csv = Join-Path $root '..\matrix\variants.csv' }
$AgentsRoot = Resolve-Abs $AgentsRoot
$OutRoot = Resolve-Abs $OutRoot
$Csv = Resolve-Abs $Csv
$logPath = Join-Path $root 'run-log.csv'

# --- log (stesso schema/formato di Invoke-FaseB.ps1) ------------------------
function Write-Log {
    param($Vid, $Stage, $Status, $Detail = '')
    [pscustomobject]@{ ts = (Get-Date -Format o); variant = $Vid; stage = $Stage; status = $Status; detail = $Detail } |
        Export-Csv -Path $logPath -Append -NoTypeInformation
    $col = switch ($Status) { 'ok' { 'Green' } 'dry' { 'Cyan' } 'skip' { 'Yellow' } default { 'Red' } }
    Write-Host ('[{0,-4}] {1,-6} {2,-12} {3}' -f $Status, $Stage, $Vid, $Detail) -ForegroundColor $col
}

# --- mappa schema_name -> variant_id (etichette log leggibili + filtro -Only) ---
$schemaToVid = @{}
if (Test-Path $Csv) {
    Import-Csv $Csv | ForEach-Object { if ($_.schema_name) { $schemaToVid[$_.schema_name] = $_.variant_id } }
}

# --- set di agenti: cartelle con binding (.mcs/conn.json) -------------------
$folders = Get-ChildItem $AgentsRoot -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName '.mcs\conn.json') }

if ($Only) {
    $wantSchema = $Only | ForEach-Object {
        $x = $_
        $hit = ($schemaToVid.GetEnumerator() | Where-Object { $_.Value -eq $x }).Key   # se è un variant_id
        if ($hit) { $hit } else { $x }                                                 # altrimenti è già uno schema_name
    }
    $folders = $folders | Where-Object { $wantSchema -contains $_.Name }
}

if (-not $folders) {
    Write-Host "Nessuna cartella-agente con binding (.mcs\conn.json) sotto $AgentsRoot." -ForegroundColor Red
    return
}

$mode = if ($InPlace) { 'IN-PLACE (sovrascrive agents/)' } else { 'SNAPSHOT' }
$dest = if ($InPlace) { $AgentsRoot } else { $OutRoot }
Write-Host ("Agenti: {0} · modo: {1} · dest: {2}" -f $folders.Count, $mode, $dest) -ForegroundColor Cyan
if (-not $InPlace -and -not $DryRun) { New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null }

# --- loop pull --------------------------------------------------------------
$ok = 0; $fail = 0
foreach ($f in $folders) {
    $schema = $f.Name
    $vid = if ($schemaToVid[$schema]) { $schemaToVid[$schema] } else { $schema }

    # destinazione del pull
    if ($InPlace) {
        $target = $f.FullName
    }
    else {
        $target = Join-Path $OutRoot $schema
        if (-not $DryRun) {
            if (Test-Path $target) { Remove-Item $target -Recurse -Force }
            Copy-Item $f.FullName $target -Recurse -Force   # copia binding + files -> pull nella copia
        }
    }

    if ($DryRun) { Write-Log $vid 'pull' 'dry' "pac copilot pull --project-dir $target"; continue }

    try {
        $out = & pac copilot pull --project-dir $target *>&1 | Out-String
        $crashed = $out -match 'Exception|InvalidOperation|Unhandled|Stack trace'
        $agentYaml = Join-Path $target 'agent.mcs.yml'
        if ($crashed) {
            $fail++; Write-Log $vid 'pull' 'err' 'crash/exception nell''output pac (F4?) — vedi log completo'
        }
        elseif (-not (Test-Path $agentYaml)) {
            $fail++; Write-Log $vid 'pull' 'err' 'agent.mcs.yml assente post-pull'
        }
        else {
            $ok++; Write-Log $vid 'pull' 'ok' $target
        }
    }
    catch {
        $fail++; Write-Log $vid 'pull' 'err' $_.Exception.Message
    }
}

$sumCol = if ($fail) { 'Yellow' } else { 'Green' }
Write-Host ("`nFatto: {0} ok · {1} err · su {2} agenti  ({3})" -f $ok, $fail, $folders.Count, $mode) -ForegroundColor $sumCol
if (-not $InPlace) { Write-Host "Snapshot in: $OutRoot" -ForegroundColor Cyan }
