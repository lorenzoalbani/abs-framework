#requires -Version 7.0
<#
.SYNOPSIS
  FASE B — driver dell'esperimento Design->Quality. Consuma matrix/variants.csv e porta
  ogni agente attraverso il loop headless  create -> clone -> edita -> push -> publish.

.DESCRIPTION
  SPINA factor-agnostica (approccio ponytail): edita SOLO i campi CONFERMATI (UI->pull 16/07)
  che raggiungono l'agente as-code, poi push + publish. I fattori non ancora cablati
  (link indice Azure = portal-only · tool = connessione env-level · self-reflection =
  deep-reasoning) sono STUB marcati, da attivare quando i prerequisiti sono pronti.

  Mappa fattore (colonna variants.csv) -> campo YAML (verificato su lab-clone/Smoke01):
    primary_model        -> agent.mcs.yml    aISettings.model.modelNameHint
    orchestration        -> settings.mcs.yml configuration.settings.GenerativeActionsEnabled
    use_model_knowledge  -> settings.mcs.yml configuration.aISettings.useModelKnowledge
    semantic_search      -> settings.mcs.yml configuration.aISettings.isSemanticSearchEnabled
    (costante) web off   -> agent.mcs.yml    gptCapabilities.webBrowsing
    display_name         -> agent.mcs.yml    mcs.metadata.description  (RICHIESTA dal publish)
    knowledge_target     -> knowledge/*.mcs.yml  {Public|SharePoint}SearchSource.site  (solo native; host *.sharepoint.com -> SharePoint; TBD -> skip)
                            name+description della knowledge = CONGELATE per-corpus ($FrozenKnowledge, panoramica §5.4) via -Corpus / colonna 'corpus'

  STAGE non ancora cablati (vedi in fondo): create (nascita net-new + cattura botId via
  `pac copilot list`) e bind (clone per il binding .mcs/conn.json). Richiedono il seme
  pulito file-upload-free + verifica del formato di `pac copilot list`.

.NOTES
  Modalita' GUIDA: questo script lo lanci TU. Copilot NON esegue comandi sul tenant.
  Riferimenti: panoramica-disegno-sperimentale-cap5-v2.md §3/§8 · agents-as-code-reference.md.

.EXAMPLE
  # 1) Prova a secco (nessuna scrittura, nessuna chiamata pac): mostra i diff pianificati
  ./Invoke-FaseB.ps1 -Only v01 -WorkspaceDir ..\lab-clone\Smoke01 -Stage author -DryRun

.EXAMPLE
  # 2) Applica davvero i fattori a un workspace gia' clonato, poi push + publish
  ./Invoke-FaseB.ps1 -Only v01 -WorkspaceDir ..\lab-clone\Smoke01 -Stage all
#>
[CmdletBinding()]
param(
    [string]$Csv,
    [string]$AgentsRoot,
    [string]$SeedTemplate,                                   # template estratto dal seme (per lo stage 'create')
    [string]$Solution = 'Default',                           # solution unique name (per 'create')
    [string]$WorkspaceDir,                                   # override: punta a UN clone esistente (test 1 agente)
    [ValidateSet('create', 'bind', 'author', 'push', 'publish', 'all')]
    [string[]]$Stage = @('all'),
    [string[]]$Only,                                         # filtro per variant_id (es. v01,v02)
    [ValidateSet('primary', 'ofat', 'anchor')][string]$Block,
    [ValidateSet('native', 'azure')][string]$Phase,
    [ValidateSet('scifact', 'fiqa', 'nfcorpus')][string]$Corpus,   # FILTRA le righe di quel corpus (esecuzione scalata) + fallback description se la riga non ha 'corpus'
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# .NET [IO.File]/[IO.Path] usano Environment.CurrentDirectory (dir d'avvio della shell), NON $PWD di pwsh:
# risolviamo tutto in assoluto per evitare che i path relativi puntino altrove.
function Resolve-Abs {
    param([string]$Path)
    if (-not $Path) { return $Path }
    if (-not [IO.Path]::IsPathRooted($Path)) { $Path = Join-Path (Get-Location).Path $Path }
    [IO.Path]::GetFullPath($Path)
}

if (-not $Csv) { $Csv = Join-Path $root '..\matrix\variants.csv' }
if (-not $AgentsRoot) { $AgentsRoot = Join-Path $root 'agents' }
if (-not $SeedTemplate) { $SeedTemplate = Join-Path $root '..\semino-template.yaml' }
$Csv = Resolve-Abs $Csv
$AgentsRoot = Resolve-Abs $AgentsRoot
$SeedTemplate = Resolve-Abs $SeedTemplate
if ($WorkspaceDir) { $WorkspaceDir = Resolve-Abs $WorkspaceDir }
$logPath = Join-Path $root 'run-log.csv'

# --- template CONGELATO: nome + description per-corpus della knowledge source ------
# Fonte: panoramica-disegno-sperimentale-cap5.md §2-ter (congelate, uniformi, a-priori).
# In generativo l'orchestratore instrada PER description = leva PULITA di routing (non tocca la Y).
# name/description sono create-time (mcs.metadata, F1) -> il driver crea fresh -> cotti al create.
$FrozenKnowledge = @{
    scifact  = @{ Name = 'Scientific Research Documents'; Description = 'This knowledge source contains peer-reviewed scientific research abstracts in biomedical and life sciences. Use it to answer questions and verify factual claims about scientific findings, experiments, biology, medicine, and health.' }
    fiqa     = @{ Name = 'Financial Documents'; Description = 'This knowledge source contains financial documents including opinions, news, and analysis. Use it to answer questions and verify factual claims about finance, markets, companies, and investing.' }
    nfcorpus = @{ Name = 'Medical & Nutrition Documents'; Description = 'This knowledge source contains medical and nutrition research documents. Use it to answer questions and verify factual claims about health, nutrition, diseases, and treatments.' }
}

# --- instructions CONGELATE: stringa unica domain-neutral su TUTTI gli agenti (panoramica §5.5) ---
# Impone il grounding + permette l'astensione. Guardrail: MAI «citation»/«reference»/keyword «reason»
# (l'orchestratore le sopprimerebbe e con useModelKnowledge=off bloccherebbe la risposta).
$FrozenInstructions = "You are a knowledge assistant. Use the information in your connected knowledge sources to answer the user's questions and address their statements. Base your answer only on that information. If the knowledge sources do not contain enough information to answer, say so clearly instead of guessing. Keep your answers accurate, concise, and neutral in tone."

# --- log --------------------------------------------------------------------
function Write-Log {
    param($Vid, $Stage, $Status, $Detail = '')
    [pscustomobject]@{ ts = (Get-Date -Format o); variant = $Vid; stage = $Stage; status = $Status; detail = $Detail } |
        Export-Csv -Path $logPath -Append -NoTypeInformation
    $col = switch ($Status) { 'ok' { 'Green' } 'dry' { 'Cyan' } 'skip' { 'Yellow' } default { 'Red' } }
    Write-Host ('[{0,-4}] {1,-8} {2,-5} {3}' -f $Status, $Stage, $Vid, $Detail) -ForegroundColor $col
}

# --- edit YAML (value-replace su chiave unica, indentazione preservata) ------
function Set-YamlScalar {
    param([string]$File, [string]$Key, [string]$Value)
    $text = [IO.File]::ReadAllText($File)
    $re = [regex]::new("(?m)^(?<indent>[ \t]*)$([regex]::Escape($Key))\s*:.*$")
    if (-not $re.IsMatch($text)) { throw "chiave '$Key' assente in $([IO.Path]::GetFileName($File))" }
    $eval = [System.Text.RegularExpressions.MatchEvaluator] {
        param($m) "$($m.Groups['indent'].Value)${Key}: $Value"
    }
    if (-not $DryRun) { [IO.File]::WriteAllText($File, $re.Replace($text, $eval, 1)) }
    "$Key=$Value"
}

function ConvertTo-Bool { param($v, $trueVal) if ($v -eq $trueVal) { 'true' } else { 'false' } }

# --- applica i fattori PUSH-ABILI (solo agent.mcs.yml) a un workspace --------
# finding 16/07: `push` propaga solo agent.mcs.yml (contenuto). Le settings (orchestration/useModelKnowledge/
# semantic) NON si pushano -> vengono dal SEME al create-time; qui le VERIFICHIAMO soltanto (Test-Settings).
# NB: l'agente create-born ha agent.mcs.yml NUDO (solo `kind:`) -> se manca modelNameHint scriviamo il file completo.
function Edit-Agent {
    param($Dir, $Row)
    # Riscrive SEMPRE l'agent.mcs.yml completo dalla riga (idempotente): displayName corto + description +
    # modelNameHint + instructions congelate + extensionData sempre coerenti, anche in re-author.
    Write-AgentYaml $Dir $Row
}

# scrive un agent.mcs.yml COMPLETO per l'agente create-born (nudo). Struttura modellata sul seme/Smoke01.
function Write-AgentYaml {
    param($Dir, $Row)
    $agent = Join-Path $Dir 'agent.mcs.yml'
    $name = ($Row.display_name -replace '[^A-Za-z0-9]', '')
    $dn = $Row.display_name
    $desc = $Row.description
    $model = $Row.primary_model
    $yaml = @"
mcs.metadata:
  componentName: $name
  description: "$desc"
kind: GptComponentMetadata
displayName: "$dn"
instructions: $FrozenInstructions
gptCapabilities:
  webBrowsing: false
  codeInterpreter: false
aISettings:
  model:
    modelNameHint: $model
  extensionData:
    lastUsedCustomModel: {}
"@
    if (-not $DryRun) { [IO.File]::WriteAllText($agent, $yaml) }
    "agent.mcs.yml nudo->completo: modelNameHint=$model · instructions · description · webBrowsing=false · extensionData"
}

# settings.mcs.yml NON e' push-abile -> non lo scriviamo: verifichiamo che il clone (ereditato dal seme) abbia i valori attesi.
function Test-Settings {
    param($Dir, $Row)
    $file = Join-Path $Dir 'settings.mcs.yml'
    if (-not (Test-Path $file)) { return @{ status = 'skip'; detail = 'settings.mcs.yml assente' } }
    $text = [IO.File]::ReadAllText($file)
    $want = [ordered]@{
        GenerativeActionsEnabled = (ConvertTo-Bool $Row.orchestration 'generative')
        useModelKnowledge        = (ConvertTo-Bool $Row.use_model_knowledge 'on')
        isSemanticSearchEnabled  = (ConvertTo-Bool $Row.semantic_search 'on')
    }
    $bad = foreach ($k in $want.Keys) {
        $m = [regex]::Match($text, "(?m)^\s*$k\s*:\s*(?<v>\S+)")
        $actual = if ($m.Success) { $m.Groups['v'].Value } else { '<assente>' }
        if ($actual -ne $want[$k]) { "$k=$actual (atteso $($want[$k]))" }
    }
    if ($bad) { @{ status = 'warn'; detail = "da sistemare a create-time/UI: $($bad -join '; ')" } }
    else { @{ status = 'ok'; detail = 'settings del seme corrette' } }
}

# --- knowledge (managed_url native): autora la source reference-based -------
# PublicSiteSearchSource (URL pubblica) o SharePointSearchSource (sito SharePoint),
# distinti dall'host (*.sharepoint.com = SharePoint). Shape identica (verificata 16/07
# sul clone 'provolone'): cambia solo `source.kind` + componentName/description.
function Edit-Knowledge {
    param($Dir, $Row)
    if ($Row.retrieval_config -eq 'azure_index') {
        return @{ status = 'skip'; detail = "azure: link indice '$($Row.index_id)' = PASSO MANUALE nel portale (D5)" }
    }
    if ($Row.knowledge_target -match 'TBD') {
        return @{ status = 'skip'; detail = 'knowledge_target=TBD -> authoring URL rimandato (corpus/SharePoint)' }
    }
    $url = $Row.knowledge_target
    $kdir = Join-Path $Dir 'knowledge'
    if ((Test-Path $kdir) -and (Get-ChildItem $kdir -Filter *.mcs.yml -ErrorAction SilentlyContinue |
                Where-Object { (Get-Content $_.FullName -Raw) -match [regex]::Escape("site: $url") })) {
        return @{ status = 'skip'; detail = "knowledge '$url' gia' presente" }
    }
    # nome + description CONGELATI per-corpus (panoramica §2-ter): leva pulita di routing generativo.
    # corpus = colonna 'corpus' della riga se presente, altrimenti il parametro -Corpus (nessun default).
    $corpusKey = if ($Row.PSObject.Properties['corpus'] -and $Row.corpus) { "$($Row.corpus)".ToLower() } else { $Corpus }
    if (-not $corpusKey) { throw "Edit-Knowledge ($($Row.variant_id)): corpus non specificato -> aggiungi la colonna 'corpus' in variants.csv oppure passa -Corpus scifact|fiqa|nfcorpus" }
    $frozen = $FrozenKnowledge[$corpusKey]
    if (-not $frozen) { throw "Edit-Knowledge: corpus '$corpusKey' senza nome/description congelati (vedi `$FrozenKnowledge)" }
    $label = $frozen.Name
    $desc = $frozen.Description
    # host *.sharepoint.com -> SharePointSearchSource; altrimenti sito pubblico (Bing)
    $kind = if ($url -match 'sharepoint\.com') { 'SharePointSearchSource' } else { 'PublicSiteSearchSource' }
    $alphabet = [char[]]'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    $id = -join (1..21 | ForEach-Object { $alphabet | Get-Random })
    $stripped = ($label -replace '[^A-Za-z0-9]', '')
    $file = Join-Path $kdir ('{0}.topic.{1}_{2}.mcs.yml' -f $Row.schema_name, $stripped, $id)
    $yaml = @"
mcs.metadata:
  componentName: "$label"
  description: "$desc"
kind: KnowledgeSourceConfiguration
source:
  kind: $kind
  site: $url
"@
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $kdir | Out-Null
        [IO.File]::WriteAllText($file, $yaml)
    }
    @{ status = 'ok'; detail = "knowledge ($kind) -> $url" }
}

# --- wrapper pac (rispetta -DryRun) -----------------------------------------
function Invoke-Pac {
    param([string[]]$Argv, $Vid, $Stage)
    if ($DryRun) { Write-Log $Vid $Stage 'dry' ('pac ' + ($Argv -join ' ')); return }
    & pac @Argv
    if ($LASTEXITCODE -ne 0) { Write-Log $Vid $Stage 'FAIL' "exit $LASTEXITCODE"; throw "pac $Stage fallito ($Vid)" }
    Write-Log $Vid $Stage 'ok'
}

function Invoke-Push {
    param($Dir, $Row)
    Invoke-Pac @('copilot', 'push', '--project-dir', $Dir) $Row.variant_id 'push'
}

function Invoke-Publish {
    param($Dir, $Row)
    if ($DryRun) { Write-Log $Row.variant_id 'publish' 'dry' 'pull (sync settings UI) + publish --bot <AgentId da conn.json>'; return }
    # PULL prima del publish: sincronizza lo stato CLOUD (incluse le settings messe in UI una-tantum)
    # nel workspace locale; senza, publish crasha (System.ArgumentException) su definizione disallineata (verificato 21/07).
    & pac copilot pull --project-dir $Dir 2>&1 | Out-String | Write-Host
    Write-Log $Row.variant_id 'pull' 'ok'
    $conn = Get-Content (Join-Path $Dir '.mcs\conn.json') -Raw | ConvertFrom-Json
    # --bot vuole l'AgentId (GUID). pac puo' CRASHARE sul poll dello stato (FromJsonString) uscendo comunque 0
    # -> criterio di successo = stringa "Published successfully / Succeeded", NON l'exit code.
    $out = & pac copilot publish --bot $conn.AgentId 2>&1 | Out-String
    Write-Host $out
    if ($out -match 'Published successfully|Succeeded') { Write-Log $Row.variant_id 'publish' 'ok' }
    else { Write-Log $Row.variant_id 'publish' 'FAIL' 'publish NON confermato (config incompleta? completare settings in UI)'; throw "publish fallito ($($Row.variant_id))" }
}

# create = nascita net-new dell'agente. NB (finding 16/07): il create-born e' NUDO (solo generative + topic;
# agent-content e aISettings NON arrivano) -> author lo riempie via push, le settings vanno messe in UI.
function Invoke-Create {
    param($Row)
    if ($WorkspaceDir) { Write-Log $Row.variant_id 'create' 'skip' 'create ignora -WorkspaceDir (solo net-new)'; return }
    if ($DryRun) { Write-Log $Row.variant_id 'create' 'dry' "create --displayName '$($Row.display_name)' --schemaName $($Row.schema_name) --solution $Solution"; return }
    if (& pac copilot list | Where-Object { $_ -match [regex]::Escape($Row.display_name) }) {
        Write-Log $Row.variant_id 'create' 'skip' 'agente gia'' esistente (idempotenza)'; return
    }
    if (-not (Test-Path $SeedTemplate)) { throw "seed-template non trovato: $SeedTemplate (estrai: pac copilot extract-template ...)" }
    Invoke-Pac @('copilot', 'create', '--templateFileName', $SeedTemplate,
        '--displayName', $Row.display_name, '--schemaName', $Row.schema_name,
        '--solution', $Solution) $Row.variant_id 'create'
}

# bind = clone del net-new -> crea .mcs/conn.json (binding) che push/publish richiedono.
# clone --bot vuole il GUID (schema RIFIUTATO, verificato 16/07) -> lo risolvo dal displayName via `pac copilot list`.
# NB: dopo un `create` fresco l'agente puo' non comparire subito in `list` -> attesa iniziale + retry.
# --display-name forza il nome-cartella = schemaName (folder pulita, ASCII).
function Invoke-Bind {
    param($Row, $Root)
    if ($WorkspaceDir) { Write-Log $Row.variant_id 'bind' 'skip' 'bind ignora -WorkspaceDir (solo net-new)'; return }
    $target = Join-Path $Root $Row.schema_name
    if (Test-Path (Join-Path $target '.mcs\conn.json')) { Write-Log $Row.variant_id 'bind' 'skip' 'workspace gia'' bindato'; return }
    if ($DryRun) { Write-Log $Row.variant_id 'bind' 'dry' "list->GUID('$($Row.display_name)') + clone --display-name $($Row.schema_name)"; return }
    $guid = $null
    Start-Sleep -Seconds 5
    foreach ($try in 1..4) {
        $guid = & pac copilot list | Where-Object { $_ -match [regex]::Escape($Row.display_name) } |
            ForEach-Object { [regex]::Match($_, '[0-9a-fA-F]{8}-([0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}').Value } |
            Where-Object { $_ } | Select-Object -First 1
        if ($guid) { break }
        Write-Log $Row.variant_id 'bind' 'skip' "GUID non ancora in list (tentativo $try/4) -> attendo 5s"
        Start-Sleep -Seconds 5
    }
    if (-not $guid) { Write-Log $Row.variant_id 'bind' 'FAIL' "GUID non trovato in list per '$($Row.display_name)'"; throw "bind: agente non trovato ($($Row.variant_id))" }
    & pac @('copilot', 'clone', '--bot', $guid, '--output-dir', $Root, '--display-name', $Row.schema_name)
    # exit code di pac inaffidabile -> il criterio di successo e' l'esistenza di .mcs/conn.json
    if (Test-Path (Join-Path $target '.mcs\conn.json')) { Write-Log $Row.variant_id 'bind' 'ok' "guid=$guid" }
    else { Write-Log $Row.variant_id 'bind' 'FAIL' "clone senza conn.json (guid=$guid)"; throw "bind fallito ($($Row.variant_id))" }
}

# --- MAIN -------------------------------------------------------------------
if ($WorkspaceDir -and (-not $Only -or $Only.Count -ne 1)) {
    throw '-WorkspaceDir richiede esattamente un -Only <variant_id> (override su UN clone).'
}
if (-not (Test-Path $Csv)) { throw "variants.csv non trovato: $Csv" }

$rows = Import-Csv $Csv
if ($Only) { $rows = $rows | Where-Object { $_.variant_id -in $Only } }
if ($Block) { $rows = $rows | Where-Object { $_.block -eq $Block } }
if ($Phase) { $rows = $rows | Where-Object { $_.phase -eq $Phase } }
if ($Corpus) { $rows = $rows | Where-Object { $_.corpus -eq $Corpus } }
if (-not $rows) { throw 'nessun agente dopo i filtri (-Only/-Block/-Phase/-Corpus).' }

$stages = if ($Stage -contains 'all') { @('create', 'bind', 'author', 'push', 'publish') } else { $Stage }
Write-Host ("FASE B driver — {0} agenti × [{1}]{2}" -f @($rows).Count, ($stages -join ','),
    $(if ($DryRun) { ' (DRY-RUN)' } else { '' })) -ForegroundColor Magenta

foreach ($row in $rows) {
    $dir = Resolve-Abs $(if ($WorkspaceDir) { $WorkspaceDir } else { Join-Path $AgentsRoot $row.schema_name })
    foreach ($st in $stages) {
        # author/push/publish richiedono un workspace gia' clonato; create/bind lo generano.
        if ($st -in 'author', 'push', 'publish' -and -not (Test-Path (Join-Path $dir 'agent.mcs.yml'))) {
            Write-Log $row.variant_id $st 'skip' "nessun workspace in '$dir' (esegui prima create/bind)"
            continue
        }
        switch ($st) {
            'create' { Invoke-Create $row }
            'bind' { Invoke-Bind $row $AgentsRoot }
            'author' {
                $agentDetail = Edit-Agent $dir $row
                Write-Log $row.variant_id 'author' $(if ($DryRun) { 'dry' } else { 'ok' }) $agentDetail
                $s = Test-Settings $dir $row
                Write-Log $row.variant_id 'settings' $s.status $s.detail
                $k = Edit-Knowledge $dir $row
                Write-Log $row.variant_id 'knowl' $(if ($k.status -eq 'ok' -and $DryRun) { 'dry' } else { $k.status }) $k.detail
            }
            'push' { Invoke-Push    $dir $row }
            'publish' { Invoke-Publish $dir $row }
        }
    }
}
Write-Host "Fatto. Log incrementale: $logPath" -ForegroundColor Magenta

# ===========================================================================
# NOTE operative dopo il loop create -> bind -> author -> push -> publish:
#   - settings (useModelKnowledge/semantic): NON push-abili e NON ereditate da `create`
#     -> impostarle in UI per-agente (bundle col link Azure). `Test-Settings` avvisa quali.
#   - estensioni fattori ancora da cablare:
#       * azure link : link indice Azure AI Search -> agente = PORTAL-ONLY (24 a mano) [D5]
#       * tool=on    : autora actions/<Connector>-<op>.mcs.yml + connectionreferences.mcs.yml
#                      (+ 1 connessione env-level una-tantum)
#       * self_reflection=on : hint «motivo/reason» in agent.mcs.yml -> instructions
#       * orchestration=classic (v07) : settings non push-abile -> toggle UI
#       * grounding=on (v04/v41/v51): useModelKnowledge=on (UI) + knowledge = sito <Corpus>_NoGold (negative-rejection)
#   - idempotenza: ri-eseguire `create` su uno schema esistente da' errore (da gestire allo scale).
# ===========================================================================
