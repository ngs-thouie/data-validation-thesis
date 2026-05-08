import { useEffect, useMemo, useState } from "react"
import type { ReactNode } from "react"
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Check,
  Clock3,
  Database,
  FileSearch,
  Filter,
  FileUp,
  Gauge,
  GitBranch,
  Layers3,
  ListChecks,
  Play,
  RefreshCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Workflow,
  X
} from "lucide-react"
import type { LucideIcon } from "lucide-react"

type Page = "overview" | "review" | "trace" | "data-flow"
type FraudFilter = "all" | "fraud" | "legit"
type RoutingFilter = "all" | "AUTO_ACCEPT" | "AUTO_REJECT" | "HITL"
type RuleDecision = -1 | 0 | 1
type HumanDecision = "legit" | "fraud"
type AnalysisStatus = "empty" | "imported" | "running" | "completed" | "error"
type PipelineStatus = "pending" | "running" | "completed" | "error"

interface Transaction {
  id: number
  amount: number
  step: number
  isFlaggedFraud: boolean
  type_TRANSFER: boolean
  type_CASH_OUT: boolean
  type_PAYMENT: boolean
  type_CASH_IN: boolean
  type_DEBIT: boolean
  is_merchant_dest: boolean
  orig_zero_before: boolean
  dest_zero_before: boolean
  amount_log: number
  hour: number
  day: number
  isFraud: boolean
  type: string
  nameOrig: string
  nameDest: string
  ml_score: number
  rule_decision: RuleDecision
  is_fraud: boolean
  routing: "AUTO_ACCEPT" | "AUTO_REJECT" | "HITL"
  routing_case: string
}

interface Thresholds {
  ml: number
  thetaLow: number
  thetaHigh: number
}

interface SystemRun {
  scores: number[]
  rules: RuleDecision[]
  y: number[]
  s1: number[]
  s2: number[]
  s3: number[]
  s4: number[]
  auto: boolean[]
  hitl: boolean[]
  case1: boolean[]
  case2: boolean[]
  case3: boolean[]
  case4: boolean[]
  case5: boolean[]
}

interface MetricResult {
  system: string
  precision: number
  recall: number
  f1: number
  auc?: number
  tp: number
  fp: number
  tn: number
  fn: number
}

interface ReviewDecision {
  transactionId: number
  decision: HumanDecision
  decidedAt: string
}

interface DatasetSource {
  name: string
  size: number
  importedAt: string
}

interface PipelineStage {
  key: "ingest" | "rules" | "model" | "routing" | "metrics"
  label: string
  value: number
  status: PipelineStatus
  tone?: "success" | "danger" | "warning"
}

const storageKey = "fraud-sentinel-desktop.v1"
const defaultThresholds: Thresholds = {
  ml: 0.55,
  thetaLow: 0.1,
  thetaHigh: 0.9
}

const featureImportance = [
  ["dest_zero_before", 0.2203],
  ["type_TRANSFER", 0.1707],
  ["type_PAYMENT", 0.0932],
  ["type_CASH_OUT", 0.0818],
  ["amount_log", 0.0741],
  ["orig_zero_before", 0.0688],
  ["is_merchant_dest", 0.0687],
  ["type_CASH_IN", 0.0621],
  ["hour", 0.0586],
  ["amount", 0.0518]
] as const

const navigation: Array<{ page: Page; label: string; icon: LucideIcon }> = [
  { page: "overview", label: "Overview", icon: BarChart3 },
  { page: "data-flow", label: "Data Flow", icon: Workflow },
  { page: "review", label: "Review Queue", icon: ListChecks },
  { page: "trace", label: "Transaction Trace", icon: FileSearch }
]

const tracePageSize = 25
const queuePageSize = 12
const auditPageSize = 8

const initialPipeline: PipelineStage[] = [
  { key: "ingest", label: "CSV Ingest", value: 0, status: "pending" },
  { key: "rules", label: "Rule Engine", value: 0, status: "pending", tone: "success" },
  { key: "model", label: "ML Scores", value: 0, status: "pending" },
  { key: "routing", label: "HITL Routing", value: 0, status: "pending", tone: "warning" },
  { key: "metrics", label: "Metrics", value: 0, status: "pending", tone: "success" }
]

export function App() {
  const [page, setPage] = useState<Page>("overview")
  const [thresholds, setThresholds] = useState<Thresholds>(defaultThresholds)
  const [transactions, setTransactions] = useState<Transaction[]>([])
  const [datasetSource, setDatasetSource] = useState<DatasetSource | null>(null)
  const [analysisStatus, setAnalysisStatus] = useState<AnalysisStatus>("empty")
  const [analysisRun, setAnalysisRun] = useState<SystemRun | null>(null)
  const [pipelineSteps, setPipelineSteps] = useState<PipelineStage[]>(initialPipeline)
  const [importError, setImportError] = useState("")
  const [selectedId, setSelectedId] = useState(0)
  const [fraudFilter, setFraudFilter] = useState<FraudFilter>("all")
  const [routingFilter, setRoutingFilter] = useState<RoutingFilter>("all")
  const [query, setQuery] = useState("")
  const [decisions, setDecisions] = useState<Record<number, ReviewDecision>>(() => loadDecisions())

  const metrics = useMemo(() => (analysisRun ? buildMetrics(analysisRun) : []), [analysisRun])
  const selected = transactions.find((item) => item.id === selectedId) ?? transactions[0] ?? null

  const filteredTransactions = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase()
    return transactions.filter((item) => {
      const fraudMatches =
        fraudFilter === "all" || (fraudFilter === "fraud" ? item.is_fraud : !item.is_fraud)
      const routingMatches = routingFilter === "all" || getRouting(item, thresholds) === routingFilter
      const queryMatches = !normalizedQuery || matchesTransactionQuery(item, normalizedQuery)
      return fraudMatches && routingMatches && queryMatches
    })
  }, [fraudFilter, query, routingFilter, thresholds, transactions])

  const hitlQueue = useMemo(() => {
    if (!analysisRun) return []
    return transactions
      .filter((item, index) => analysisRun.hitl[index])
      .sort((a, b) => b.ml_score - a.ml_score)
  }, [analysisRun, transactions])

  async function importCsvFile(file: File | null) {
    if (!file) return
    setImportError("")
    setAnalysisStatus("imported")
    try {
      const csv = await file.text()
      const imported = parseTransactions(csv)
      setTransactions(imported)
      setDatasetSource({
        name: file.name,
        size: file.size,
        importedAt: new Date().toISOString()
      })
      setAnalysisRun(null)
      setPipelineSteps([
        { ...initialPipeline[0], value: imported.length, status: "completed" },
        ...initialPipeline.slice(1)
      ])
      setSelectedId(imported[0]?.id ?? 0)
      setFraudFilter("all")
      setRoutingFilter("all")
      setQuery("")
      setDecisions({})
      localStorage.removeItem(storageKey)
    } catch (error) {
      setAnalysisStatus("error")
      setImportError(error instanceof Error ? error.message : "Could not import CSV file.")
      setTransactions([])
      setDatasetSource(null)
      setAnalysisRun(null)
      setPipelineSteps(initialPipeline.map((step) => ({ ...step, status: step.key === "ingest" ? "error" : "pending" })))
    }
  }

  async function runAnalysis() {
    if (transactions.length === 0 || analysisStatus === "running") return
    setImportError("")
    setAnalysisRun(null)
    setAnalysisStatus("running")
    setPipelineSteps(initialPipeline.map((step) => ({ ...step, value: step.key === "ingest" ? transactions.length : 0 })))

    const markStage = (key: PipelineStage["key"], status: PipelineStatus, value?: number) => {
      setPipelineSteps((current) =>
        current.map((step) => (step.key === key ? { ...step, status, value: value ?? step.value } : step))
      )
    }

    try {
      markStage("ingest", "running", transactions.length)
      await wait(180)
      markStage("ingest", "completed", transactions.length)

      markStage("rules", "running")
      await wait(180)
      const rules = transactions.map(applyRule)
      markStage("rules", "completed", rules.filter((rule) => rule !== 0).length)

      markStage("model", "running")
      await wait(180)
      markStage("model", "completed", transactions.filter((item) => Number.isFinite(item.ml_score)).length)

      markStage("routing", "running")
      await wait(180)
      const nextRun = runSystems(transactions, thresholds)
      markStage("routing", "completed", nextRun.hitl.filter(Boolean).length)

      markStage("metrics", "running")
      await wait(180)
      const nextMetrics = buildMetrics(nextRun)
      markStage("metrics", "completed", nextMetrics.length)
      setAnalysisRun(nextRun)
      setAnalysisStatus("completed")
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Analysis failed.")
      setAnalysisStatus("error")
      setPipelineSteps((current) =>
        current.map((step) => (step.status === "running" ? { ...step, status: "error" } : step))
      )
    }
  }

  function updateThresholds(nextThresholds: Thresholds) {
    setThresholds(nextThresholds)
    if (analysisRun) {
      setAnalysisRun(null)
      setAnalysisStatus(transactions.length > 0 ? "imported" : "empty")
      setPipelineSteps((current) =>
        current.map((step) => ({ ...step, status: step.key === "ingest" && transactions.length > 0 ? "completed" : "pending" }))
      )
    }
  }

  function saveDecision(transactionId: number, decision: HumanDecision) {
    setDecisions((current) => {
      const next = {
        ...current,
        [transactionId]: {
          transactionId,
          decision,
          decidedAt: new Date().toISOString()
        }
      }
      localStorage.setItem(storageKey, JSON.stringify(next))
      return next
    })
  }

  function clearDecision(transactionId: number) {
    setDecisions((current) => {
      const next = { ...current }
      delete next[transactionId]
      localStorage.setItem(storageKey, JSON.stringify(next))
      return next
    })
  }

  const reviewedCount = Object.keys(decisions).length
  const activePage = navigation.find((item) => item.page === page)
  const canShowResults = analysisStatus === "completed" && analysisRun && selected

  return (
    <main className="product-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <ShieldAlert />
          <div>
            <strong>Fraud Sentinel AI</strong>
            <span>Hybrid Data Validation System</span>
          </div>
        </div>
        <div className="topbar-status">
          <StatusPill tone={analysisStatus === "completed" ? "success" : analysisStatus === "running" ? "warning" : "info"} label={statusLabel(analysisStatus)} />
          <StatusPill tone="info" label={datasetSource ? datasetSource.name : "No CSV imported"} />
        </div>
      </header>

      <aside className="sidebar">
        <div className="sidebar-title">
          <span>Admin Portal</span>
          <strong>Nguyen Thi Ngoc Thao</strong>
        </div>
        <nav className="nav-list" aria-label="Main navigation">
          {navigation.map((item) => {
            const Icon = item.icon
            return (
              <button
                className={page === item.page ? "active" : ""}
                key={item.page}
                onClick={() => setPage(item.page)}
                type="button"
              >
                <Icon />
                <span>{item.label}</span>
              </button>
            )
          })}
        </nav>
        <div className="sidebar-summary">
          <span>Thresholds</span>
          <strong>ML {formatPercent(thresholds.ml)}</strong>
          <p>Low {formatPercent(thresholds.thetaLow)} / High {formatPercent(thresholds.thetaHigh)}</p>
          <p>{transactions.length.toLocaleString()} imported rows</p>
        </div>
      </aside>

      <section className="content-frame">
        <div className="page-heading">
          <div>
            <p>{activePage?.label ?? "Dashboard"}</p>
            <h1>{getPageTitle(page)}</h1>
          </div>
          <div className="heading-actions">
            <StatusPill tone="warning" label={`${hitlQueue.length} HITL cases`} />
            <StatusPill tone="success" label={`${reviewedCount} reviewed`} />
          </div>
        </div>

        {page === "overview" && (
          canShowResults ? (
            <OverviewPage
              datasetSource={datasetSource}
              metrics={metrics}
              run={analysisRun}
              thresholds={thresholds}
              transactions={transactions}
              onTrace={(id) => {
                setSelectedId(id)
                setPage("trace")
              }}
            />
          ) : (
            <EmptyAnalysisPanel error={importError} status={analysisStatus} />
          )
        )}

        {page === "review" && (
          canShowResults ? (
            <ReviewQueuePage
              decisions={decisions}
              hitlQueue={hitlQueue}
              selected={selected}
              thresholds={thresholds}
              onClearDecision={clearDecision}
              onDecision={saveDecision}
              onSelect={setSelectedId}
            />
          ) : (
            <EmptyAnalysisPanel error={importError} status={analysisStatus} />
          )
        )}

        {page === "trace" && (
          canShowResults ? (
            <TracePage
              fraudFilter={fraudFilter}
              onFraudFilter={setFraudFilter}
              onQuery={setQuery}
              onRoutingFilter={setRoutingFilter}
              onSelect={setSelectedId}
              query={query}
              routingFilter={routingFilter}
              selected={selected}
              thresholds={thresholds}
              transactions={filteredTransactions}
            />
          ) : (
            <EmptyAnalysisPanel error={importError} status={analysisStatus} />
          )
        )}

        {page === "data-flow" && (
          <DataFlowPage
            analysisStatus={analysisStatus}
            datasetSource={datasetSource}
            error={importError}
            metrics={metrics}
            onImport={importCsvFile}
            onRun={runAnalysis}
            onThresholds={updateThresholds}
            pipelineSteps={pipelineSteps}
            run={analysisRun}
            thresholds={thresholds}
            transactions={transactions}
          />
        )}
      </section>
    </main>
  )
}

function OverviewPage(props: {
  datasetSource: DatasetSource | null
  metrics: MetricResult[]
  run: SystemRun
  thresholds: Thresholds
  transactions: Transaction[]
  onTrace: (id: number) => void
}) {
  const fraudCount = props.transactions.filter((item) => item.is_fraud).length
  const blockedCount = props.run.s4.filter(Boolean).length
  const autoCount = props.run.auto.filter(Boolean).length
  const highRisk = props.transactions.filter((item) => item.ml_score >= props.thresholds.thetaHigh).length
  const recent = [...props.transactions].sort((a, b) => b.ml_score - a.ml_score).slice(0, 7)

  return (
    <div className="page-grid overview-grid">
      <MetricTile icon={Database} label="Dataset" value={props.transactions.length.toLocaleString()} detail={props.datasetSource?.name ?? "imported CSV"} />
      <MetricTile icon={ShieldAlert} label="Fraud labels" value={fraudCount.toLocaleString()} detail={`${formatPercent(fraudCount / props.transactions.length)} fraud rate`} tone="danger" />
      <MetricTile icon={ShieldCheck} label="Blocked by S4" value={blockedCount.toLocaleString()} detail="hybrid + HITL" tone="success" />
      <MetricTile icon={Clock3} label="Auto routed" value={autoCount.toLocaleString()} detail={`${formatPercent(autoCount / props.transactions.length)} coverage`} />

      <section className="panel wide-panel trace-table-panel">
        <PanelTitle icon={BarChart3} title="System Comparison" subtitle="Rule-only, ML-only, hybrid and HITL outputs" />
        <div className="metrics-table">
          <div className="table-row table-head">
            <span>System</span>
            <span>Precision</span>
            <span>Recall</span>
            <span>F1</span>
            <span>TP / FP / FN</span>
          </div>
          {props.metrics.map((metric) => (
            <div className="table-row" key={metric.system}>
              <strong>{metric.system}</strong>
              <span>{formatPercent(metric.precision)}</span>
              <span>{formatPercent(metric.recall)}</span>
              <span>{formatPercent(metric.f1)}</span>
              <span>
                {metric.tp} / {metric.fp} / {metric.fn}
              </span>
            </div>
          ))}
        </div>
      </section>

      <section className="panel trace-detail-panel">
        <PanelTitle icon={Gauge} title="Fraud Attempts vs Blocks" subtitle="Current threshold snapshot" />
        <div className="ratio-stack">
          <RatioBar label="Known fraud" value={fraudCount} total={props.transactions.length} tone="danger" />
          <RatioBar label="S4 blocked" value={blockedCount} total={props.transactions.length} tone="success" />
          <RatioBar label="High risk score" value={highRisk} total={props.transactions.length} tone="warning" />
        </div>
      </section>

      <section className="panel data-card ingestion-card">
        <PanelTitle icon={Activity} title="System Health" subtitle="Runtime indicators" />
        <div className="health-list">
          <HealthItem label="Rule engine" value="Online" tone="success" />
          <HealthItem label="ML score feed" value="Loaded from imported CSV" tone="success" />
          <HealthItem label="Human review queue" value={`${props.run.hitl.filter(Boolean).length} pending`} tone="warning" />
          <HealthItem label="Threshold source" value="Analyst controls" tone="info" />
        </div>
      </section>

      <section className="panel wide-panel">
        <PanelTitle icon={AlertTriangle} title="Highest Risk Transactions" subtitle="Sorted by ML fraud score" />
        <TransactionTable transactions={recent} thresholds={props.thresholds} onSelect={props.onTrace} compact />
      </section>
    </div>
  )
}

function ReviewQueuePage(props: {
  decisions: Record<number, ReviewDecision>
  hitlQueue: Transaction[]
  selected: Transaction
  thresholds: Thresholds
  onClearDecision: (transactionId: number) => void
  onDecision: (transactionId: number, decision: HumanDecision) => void
  onSelect: (transactionId: number) => void
}) {
  const [queueQuery, setQueueQuery] = useState("")
  const [queuePage, setQueuePage] = useState(1)
  const [auditPage, setAuditPage] = useState(1)
  const reviewSelection = props.hitlQueue.find((item) => item.id === props.selected.id) ?? props.hitlQueue[0] ?? null
  const selectedDecision = reviewSelection ? props.decisions[reviewSelection.id] : null

  const filteredQueue = useMemo(() => {
    const normalizedQuery = queueQuery.trim().toLowerCase()
    return normalizedQuery ? props.hitlQueue.filter((item) => matchesTransactionQuery(item, normalizedQuery)) : props.hitlQueue
  }, [props.hitlQueue, queueQuery])

  const auditItems = useMemo(() => {
    return Object.values(props.decisions).sort((a, b) => b.decidedAt.localeCompare(a.decidedAt))
  }, [props.decisions])

  const pagedQueue = paginate(filteredQueue, queuePage, queuePageSize)
  const pagedAudit = paginate(auditItems, auditPage, auditPageSize)

  useEffect(() => {
    setQueuePage(1)
  }, [queueQuery, props.hitlQueue.length])

  useEffect(() => {
    setAuditPage(1)
  }, [auditItems.length])

  return (
    <div className="review-layout">
      <section className="panel queue-panel">
        <PanelTitle icon={ListChecks} title="Active Queue" subtitle={`${filteredQueue.length} of ${props.hitlQueue.length} transactions require review`} />
        <label className="queue-search">
          <Search />
          <input
            onChange={(event) => setQueueQuery(event.target.value)}
            placeholder="Find transaction ID, origin, destination"
            value={queueQuery}
          />
        </label>
        <div className="queue-list">
          {pagedQueue.items.length === 0 && <p className="empty-state">No review cases match this search.</p>}
          {pagedQueue.items.map((item) => {
            const decision = props.decisions[item.id]
            return (
              <button
                className={reviewSelection?.id === item.id ? "queue-item selected" : "queue-item"}
                key={item.id}
                onClick={() => props.onSelect(item.id)}
                type="button"
              >
                <span>
                  <strong>#{item.id.toString().padStart(5, "0")}</strong>
                  <small>{formatCurrency(item.amount)}</small>
                </span>
                <StatusPill
                  tone={decision ? (decision.decision === "fraud" ? "danger" : "success") : "warning"}
                  label={decision ? decision.decision.toUpperCase() : formatPercent(item.ml_score)}
                />
              </button>
            )
          })}
        </div>
        <PaginationControls page={queuePage} pageCount={pagedQueue.pageCount} total={filteredQueue.length} onPage={setQueuePage} />
      </section>

      <section className="panel case-panel">
        {reviewSelection ? (
          <>
            <div className="case-header">
              <div>
                <p>Manual Review Case</p>
                <h2>Transaction #{reviewSelection.id.toString().padStart(5, "0")}</h2>
              </div>
              <StatusPill tone={reviewSelection.is_fraud ? "danger" : "success"} label={reviewSelection.is_fraud ? "Ground truth fraud" : "Ground truth legit"} />
            </div>

            <div className="case-grid">
              <DetailBlock label="Origin" value={reviewSelection.nameOrig} />
              <DetailBlock label="Destination" value={reviewSelection.nameDest} />
              <DetailBlock label="Type" value={reviewSelection.type} />
              <DetailBlock label="Amount" value={formatCurrency(reviewSelection.amount)} />
              <DetailBlock label="ML score" value={formatPercent(reviewSelection.ml_score)} />
              <DetailBlock label="Routing" value={getRouting(reviewSelection, props.thresholds)} />
            </div>

            <RiskPanel transaction={reviewSelection} thresholds={props.thresholds} />

            <div className="decision-strip">
              {selectedDecision ? (
                <>
                  <div>
                    <span>Human decision</span>
                    <strong>{selectedDecision.decision === "fraud" ? "Rejected as fraud" : "Approved as legitimate"}</strong>
                  </div>
                  <button className="ghost-button" onClick={() => props.onClearDecision(reviewSelection.id)} type="button">
                    <RefreshCcw />
                    Re-review
                  </button>
                </>
              ) : (
                <>
                  <button className="decision-button approve" onClick={() => props.onDecision(reviewSelection.id, "legit")} type="button">
                    <Check />
                    Approve legitimate
                  </button>
                  <button className="decision-button reject" onClick={() => props.onDecision(reviewSelection.id, "fraud")} type="button">
                    <X />
                    Reject fraud
                  </button>
                </>
              )}
            </div>
          </>
        ) : (
          <p className="empty-state">No HITL transactions are available for review. Auto accepted and auto rejected transactions are excluded from this queue.</p>
        )}
      </section>

      <section className="panel audit-panel">
        <PanelTitle icon={FileSearch} title="Audit Log" subtitle="Local review decisions" />
        <div className="audit-list">
          {Object.values(props.decisions).length === 0 && <p className="empty-state">No analyst decisions yet.</p>}
          {pagedAudit.items.map((decision) => {
              const item = props.hitlQueue.find((candidate) => candidate.id === decision.transactionId)
              return (
                <div className="audit-row" key={decision.transactionId}>
                  <span>#{decision.transactionId.toString().padStart(5, "0")}</span>
                  <strong>{decision.decision === "fraud" ? "Fraud" : "Legitimate"}</strong>
                  <small>{item ? formatPercent(item.ml_score) : "archived"}</small>
                </div>
              )
            })}
        </div>
        <PaginationControls page={auditPage} pageCount={pagedAudit.pageCount} total={auditItems.length} onPage={setAuditPage} />
      </section>
    </div>
  )
}

function TracePage(props: {
  fraudFilter: FraudFilter
  onFraudFilter: (value: FraudFilter) => void
  onQuery: (value: string) => void
  onRoutingFilter: (value: RoutingFilter) => void
  onSelect: (transactionId: number) => void
  query: string
  routingFilter: RoutingFilter
  selected: Transaction
  thresholds: Thresholds
  transactions: Transaction[]
}) {
  const [tracePage, setTracePage] = useState(1)
  const pagedTransactions = paginate(props.transactions, tracePage, tracePageSize)

  useEffect(() => {
    setTracePage(1)
  }, [props.transactions.length, props.query, props.fraudFilter, props.routingFilter])

  return (
    <div className="trace-layout">
      <section className="panel wide-panel">
        <PanelTitle icon={Filter} title="Transaction Search" subtitle={`${props.transactions.length} matching records`} />
        <div className="filter-row">
          <label className="search-box">
            <Search />
            <input
              onChange={(event) => props.onQuery(event.target.value)}
              placeholder="Search transaction, origin, destination"
              value={props.query}
            />
          </label>
          <select value={props.fraudFilter} onChange={(event) => props.onFraudFilter(event.target.value as FraudFilter)}>
            <option value="all">All labels</option>
            <option value="fraud">Fraud only</option>
            <option value="legit">Legit only</option>
          </select>
          <select value={props.routingFilter} onChange={(event) => props.onRoutingFilter(event.target.value as RoutingFilter)}>
            <option value="all">All routing</option>
            <option value="AUTO_ACCEPT">Auto accept</option>
            <option value="AUTO_REJECT">Auto reject</option>
            <option value="HITL">HITL</option>
          </select>
        </div>
        <TransactionTable transactions={pagedTransactions.items} thresholds={props.thresholds} onSelect={props.onSelect} />
        <PaginationControls page={tracePage} pageCount={pagedTransactions.pageCount} total={props.transactions.length} onPage={setTracePage} />
      </section>

      <section className="panel data-card controls-card">
        <PanelTitle icon={FileSearch} title="Deep-Dive" subtitle={`Transaction #${props.selected.id.toString().padStart(5, "0")}`} />
        <div className="case-grid one-column">
          <DetailBlock label="Amount" value={formatCurrency(props.selected.amount)} />
          <DetailBlock label="Type" value={props.selected.type} />
          <DetailBlock label="Hour / Day" value={`${props.selected.hour}:00 / day ${props.selected.day}`} />
          <DetailBlock label="Source zero before" value={props.selected.orig_zero_before ? "Yes" : "No"} />
          <DetailBlock label="Destination zero before" value={props.selected.dest_zero_before ? "Yes" : "No"} />
          <DetailBlock label="System flag" value={props.selected.isFlaggedFraud ? "Yes" : "No"} />
        </div>
        <RiskPanel transaction={props.selected} thresholds={props.thresholds} />
      </section>
    </div>
  )
}

function DataFlowPage(props: {
  analysisStatus: AnalysisStatus
  datasetSource: DatasetSource | null
  error: string
  metrics: MetricResult[]
  onImport: (file: File | null) => void | Promise<void>
  onRun: () => void | Promise<void>
  onThresholds: (value: Thresholds) => void
  pipelineSteps: PipelineStage[]
  run: SystemRun | null
  thresholds: Thresholds
  transactions: Transaction[]
}) {
  const ingested = props.transactions.length
  const neutral = props.run?.rules.filter((item) => item === 0).length ?? 0

  function updateThreshold(key: keyof Thresholds, value: string) {
    props.onThresholds({
      ...props.thresholds,
      [key]: Number(value)
    })
  }

  return (
    <div className="data-flow-layout">
      <section className="panel data-card feature-card">
        <PanelTitle icon={Database} title="Data Ingestion" subtitle="Import CSV from local filesystem" />
        <div className="import-card">
          <label className="drop-zone">
            <FileUp />
            <strong>{props.datasetSource?.name ?? "Choose a CSV file"}</strong>
            <span>
              {props.datasetSource
                ? `${formatBytes(props.datasetSource.size)} imported ${formatTime(props.datasetSource.importedAt)}`
                : "No bundled demo file is loaded automatically."}
            </span>
            <input accept=".csv,text/csv" onChange={(event) => void props.onImport(event.target.files?.[0] ?? null)} type="file" />
          </label>
          {props.error && <p className="form-error">{props.error}</p>}
        </div>
        <div className="pipeline-stats">
          <MetricTile icon={Database} label="Rows" value={ingested.toLocaleString()} detail="imported records" />
          <MetricTile icon={GitBranch} label="Rule neutral" value={neutral.toLocaleString()} detail="delegated to model" />
        </div>
      </section>

      <section className="panel">
        <PanelTitle icon={SlidersHorizontal} title="Run Controls" subtitle="Tune thresholds, then run the pipeline" />
        <ThresholdControl label="ML threshold" value={props.thresholds.ml} onChange={(value) => updateThreshold("ml", value)} />
        <ThresholdControl label="Theta low" value={props.thresholds.thetaLow} onChange={(value) => updateThreshold("thetaLow", value)} />
        <ThresholdControl label="Theta high" value={props.thresholds.thetaHigh} onChange={(value) => updateThreshold("thetaHigh", value)} />
        <button className="run-button full-width" disabled={ingested === 0 || props.analysisStatus === "running"} onClick={() => void props.onRun()} type="button">
          <Play />
          {props.analysisStatus === "running" ? "Running pipeline" : "Run Analysis"}
        </button>
      </section>

      <section className="panel">
        <PanelTitle icon={BarChart3} title="Feature Importance" subtitle="From training_metrics.json" />
        <div className="importance-list">
          {featureImportance.slice(0, 6).map(([feature, weight]) => (
            <div className="importance-row" key={feature}>
              <span>{feature}</span>
              <strong>{formatPercent(weight)}</strong>
              <div>
                <span style={{ width: `${Math.round(weight * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="panel wide-panel pipeline-panel">
        <PanelTitle icon={Workflow} title="Processing Pipeline" subtitle="Live status from the current run" />
        <div className="pipeline">
          {props.pipelineSteps.map((step, index) => (
            <FragmentWithArrow key={step.key} showArrow={index < props.pipelineSteps.length - 1}>
              <PipelineStep icon={pipelineIcon(step.key)} label={step.label} status={step.status} value={step.value} tone={step.tone} />
            </FragmentWithArrow>
          ))}
        </div>
      </section>

      <section className="panel wide-panel metrics-panel">
        <PanelTitle icon={Gauge} title="Threshold Configuration Comparison" subtitle="Live recompute against loaded sample" />
        {props.run ? (
          <div className="metrics-table">
            <div className="table-row table-head">
              <span>System</span>
              <span>F1</span>
              <span>Precision</span>
              <span>Recall</span>
              <span>Confusion matrix</span>
            </div>
            {props.metrics.map((metric) => (
              <div className="table-row" key={metric.system}>
                <strong>{metric.system}</strong>
                <span>{formatPercent(metric.f1)}</span>
                <span>{formatPercent(metric.precision)}</span>
                <span>{formatPercent(metric.recall)}</span>
                <span>
                  TP {metric.tp} / FP {metric.fp} / TN {metric.tn} / FN {metric.fn}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="empty-state">Import a CSV file and run analysis to generate comparison metrics.</p>
        )}
      </section>
    </div>
  )
}

function EmptyAnalysisPanel(props: { error: string; status: AnalysisStatus }) {
  return (
    <section className="panel empty-analysis">
      <PanelTitle icon={FileUp} title="Import Required" subtitle="This app no longer loads the bundled demo CSV automatically" />
      <p>Choose a CSV file from the header or Data Flow page, then click Run Analysis to populate the dashboard.</p>
      {props.status === "running" && <StatusPill tone="warning" label="Pipeline running" />}
      {props.error && <p className="form-error">{props.error}</p>}
    </section>
  )
}

function FragmentWithArrow(props: { children: ReactNode; showArrow: boolean }) {
  return (
    <>
      {props.children}
      {props.showArrow && <ArrowRight />}
    </>
  )
}

function PaginationControls(props: {
  page: number
  pageCount: number
  total: number
  onPage: (page: number) => void
}) {
  if (props.total === 0) return null
  return (
    <div className="pagination">
      <span>
        Page {props.page} / {props.pageCount} · {props.total.toLocaleString()} records
      </span>
      <div>
        <button disabled={props.page <= 1} onClick={() => props.onPage(props.page - 1)} type="button">
          Previous
        </button>
        <button disabled={props.page >= props.pageCount} onClick={() => props.onPage(props.page + 1)} type="button">
          Next
        </button>
      </div>
    </div>
  )
}

function PanelTitle(props: { icon: LucideIcon; title: string; subtitle: string }) {
  const Icon = props.icon
  return (
    <div className="panel-title">
      <Icon />
      <div>
        <h2>{props.title}</h2>
        <p>{props.subtitle}</p>
      </div>
    </div>
  )
}

function MetricTile(props: {
  icon: LucideIcon
  label: string
  value: string
  detail: string
  tone?: "success" | "danger" | "warning"
}) {
  const Icon = props.icon
  return (
    <article className={`metric-tile ${props.tone ?? ""}`}>
      <Icon />
      <span>{props.label}</span>
      <strong>{props.value}</strong>
      <p>{props.detail}</p>
    </article>
  )
}

function TransactionTable(props: {
  transactions: Transaction[]
  thresholds: Thresholds
  onSelect: (transactionId: number) => void
  compact?: boolean
}) {
  return (
    <div className={props.compact ? "transaction-table compact" : "transaction-table"}>
      <div className="transaction-row table-head">
        <span>ID</span>
        <span>Type</span>
        <span>Amount</span>
        <span>Score</span>
        <span>Routing</span>
        {!props.compact && <span>Label</span>}
      </div>
      {props.transactions.map((item) => (
        <button className="transaction-row" key={item.id} onClick={() => props.onSelect(item.id)} type="button">
          <strong>#{item.id.toString().padStart(5, "0")}</strong>
          <span>{item.type}</span>
          <span>{formatCurrency(item.amount)}</span>
          <span>{formatPercent(item.ml_score)}</span>
          <StatusPill tone={routingTone(getRouting(item, props.thresholds))} label={getRouting(item, props.thresholds)} />
          {!props.compact && <StatusPill tone={item.is_fraud ? "danger" : "success"} label={item.is_fraud ? "Fraud" : "Legit"} />}
        </button>
      ))}
    </div>
  )
}

function RiskPanel(props: { transaction: Transaction; thresholds: Thresholds }) {
  const violations = getRuleViolations(props.transaction)
  const riskFactors = getRiskFactors(props.transaction)

  return (
    <div className="risk-panel">
      <div className="risk-score">
        <span>ML fraud score</span>
        <strong>{formatPercent(props.transaction.ml_score)}</strong>
        <div className="score-track">
          <span style={{ width: `${Math.round(props.transaction.ml_score * 100)}%` }} />
        </div>
        <p>
          ML threshold {formatPercent(props.thresholds.ml)}. Routing decision:{" "}
          <strong>{getRouting(props.transaction, props.thresholds)}</strong>
        </p>
      </div>
      <div className="risk-details">
        <div>
          <span>Rule signals</span>
          {violations.length === 0 ? <p>No hard rule violation.</p> : violations.map((item) => <p key={item}>{item}</p>)}
        </div>
        <div>
          <span>Top factors increasing fraud risk</span>
          {riskFactors.map((item) => (
            <p key={item}>{item}</p>
          ))}
        </div>
      </div>
    </div>
  )
}

function StatusPill(props: { tone: "success" | "danger" | "warning" | "info"; label: string }) {
  return <span className={`status-pill ${props.tone}`}>{props.label}</span>
}

function RatioBar(props: { label: string; value: number; total: number; tone: "success" | "danger" | "warning" }) {
  const width = Math.max(2, Math.round((props.value / Math.max(props.total, 1)) * 100))
  return (
    <div className="ratio-bar">
      <div>
        <span>{props.label}</span>
        <strong>
          {props.value.toLocaleString()} / {props.total.toLocaleString()}
        </strong>
      </div>
      <div className={`ratio-track ${props.tone}`}>
        <span style={{ width: `${width}%` }} />
      </div>
    </div>
  )
}

function HealthItem(props: { label: string; value: string; tone: "success" | "warning" | "info" }) {
  return (
    <div className="health-item">
      <span>{props.label}</span>
      <StatusPill tone={props.tone} label={props.value} />
    </div>
  )
}

function DetailBlock(props: { label: string; value: string }) {
  return (
    <div className="detail-block">
      <span>{props.label}</span>
      <strong>{props.value}</strong>
    </div>
  )
}

function ThresholdControl(props: { label: string; value: number; onChange: (value: string) => void }) {
  return (
    <label className="threshold-control">
      <span>{props.label}</span>
      <strong>{formatPercent(props.value)}</strong>
      <input max="1" min="0" onChange={(event) => props.onChange(event.target.value)} step="0.01" type="range" value={props.value} />
    </label>
  )
}

function PipelineStep(props: {
  icon: LucideIcon
  label: string
  status: PipelineStatus
  value: number
  tone?: "success" | "danger" | "warning"
}) {
  const Icon = props.icon
  return (
    <div className={`pipeline-step ${props.tone ?? ""} ${props.status}`}>
      <Icon />
      <span>{props.label}</span>
      <strong>{props.value.toLocaleString()}</strong>
      <small>{pipelineStatusLabel(props.status)}</small>
    </div>
  )
}

function parseTransactions(csv: string): Transaction[] {
  const lines = csv.trim().split(/\r?\n/).filter((line) => line.trim())
  if (lines.length < 2) {
    throw new Error("CSV file must include a header row and at least one transaction.")
  }

  const [headerLine, ...rows] = lines
  const headers = parseCsvLine(headerLine)
  const requiredHeaders = [
    "amount",
    "step",
    "isFlaggedFraud",
    "type_TRANSFER",
    "type_CASH_OUT",
    "type_PAYMENT",
    "type_CASH_IN",
    "type_DEBIT",
    "is_merchant_dest",
    "orig_zero_before",
    "dest_zero_before",
    "amount_log",
    "hour",
    "day",
    "isFraud",
    "type",
    "nameOrig",
    "nameDest",
    "ml_score",
    "rule_decision",
    "is_fraud",
    "routing",
    "routing_case"
  ]
  const missingHeaders = requiredHeaders.filter((header) => !headers.includes(header))
  if (missingHeaders.length > 0) {
    throw new Error(`CSV is missing required columns: ${missingHeaders.join(", ")}`)
  }

  return rows.map((row, index) => {
    const values = parseCsvLine(row)
    const record = Object.fromEntries(headers.map((header, valueIndex) => [header, values[valueIndex]]))
    const parsed: Transaction = {
      id: index + 1,
      amount: numberValue(record.amount),
      step: numberValue(record.step),
      isFlaggedFraud: boolValue(record.isFlaggedFraud),
      type_TRANSFER: boolValue(record.type_TRANSFER),
      type_CASH_OUT: boolValue(record.type_CASH_OUT),
      type_PAYMENT: boolValue(record.type_PAYMENT),
      type_CASH_IN: boolValue(record.type_CASH_IN),
      type_DEBIT: boolValue(record.type_DEBIT),
      is_merchant_dest: boolValue(record.is_merchant_dest),
      orig_zero_before: boolValue(record.orig_zero_before),
      dest_zero_before: boolValue(record.dest_zero_before),
      amount_log: numberValue(record.amount_log),
      hour: numberValue(record.hour),
      day: numberValue(record.day),
      isFraud: boolValue(record.isFraud),
      type: record.type,
      nameOrig: record.nameOrig,
      nameDest: record.nameDest,
      ml_score: numberValue(record.ml_score),
      rule_decision: Number(record.rule_decision) as RuleDecision,
      is_fraud: boolValue(record.is_fraud),
      routing: normalizeRouting(record.routing),
      routing_case: record.routing_case
    }
    return { ...parsed, rule_decision: applyRule(parsed) }
  })
}

function parseCsvLine(line: string) {
  const values: string[] = []
  let current = ""
  let quoted = false

  for (let index = 0; index < line.length; index += 1) {
    const character = line[index]
    const next = line[index + 1]
    if (character === "\"" && quoted && next === "\"") {
      current += "\""
      index += 1
    } else if (character === "\"") {
      quoted = !quoted
    } else if (character === "," && !quoted) {
      values.push(current.trim())
      current = ""
    } else {
      current += character
    }
  }

  values.push(current.trim())
  return values
}

function paginate<T>(items: T[], page: number, pageSize: number) {
  const pageCount = Math.max(1, Math.ceil(items.length / pageSize))
  const safePage = Math.min(Math.max(page, 1), pageCount)
  const start = (safePage - 1) * pageSize
  return {
    items: items.slice(start, start + pageSize),
    page: safePage,
    pageCount
  }
}

function runSystems(items: Transaction[], thresholds: Thresholds): SystemRun {
  const y = items.map((item) => Number(item.is_fraud))
  const scores = items.map((item) => item.ml_score)
  const rules = items.map(applyRule)

  const s1 = rules.map((rule) => Number(rule === 1))
  const s2 = scores.map((score) => Number(score >= thresholds.ml))
  const s3 = items.map((_, index) => {
    if (rules[index] === 1) return 1
    if (rules[index] === -1) return 0
    return Number(scores[index] >= thresholds.ml)
  })

  const case1 = items.map((_, index) => rules[index] !== 1 && scores[index] < thresholds.thetaLow)
  const case4 = items.map((_, index) => rules[index] === 1 && scores[index] > thresholds.thetaHigh)
  const auto = items.map((_, index) => case1[index] || case4[index])
  const hitl = auto.map((item) => !item)
  const s4 = items.map((_, index) => (hitl[index] ? y[index] : Number(case4[index])))
  const case2 = items.map((_, index) => rules[index] === 1 && scores[index] <= thresholds.thetaLow)
  const case5 = items.map((_, index) => rules[index] !== 1 && scores[index] > thresholds.thetaHigh)
  const case3 = items.map((_, index) => scores[index] >= thresholds.thetaLow && scores[index] <= thresholds.thetaHigh && !case4[index])

  return { scores, rules, y, s1, s2, s3, s4, auto, hitl, case1, case2, case3, case4, case5 }
}

function buildMetrics(run: SystemRun): MetricResult[] {
  return [
    getMetrics(run.y, run.s1, run.scores, "S1 Rule-only"),
    getMetrics(run.y, run.s2, run.scores, "S2 ML-only"),
    getMetrics(run.y, run.s3, run.scores, "S3 Hybrid"),
    getMetrics(run.y, run.s4, run.scores, "S4 Hybrid + HITL")
  ]
}

function getMetrics(yTrue: number[], yPred: number[], yScore: number[], system: string): MetricResult {
  let tp = 0
  let fp = 0
  let tn = 0
  let fn = 0
  yTrue.forEach((actual, index) => {
    const predicted = yPred[index]
    if (actual === 1 && predicted === 1) tp += 1
    if (actual === 0 && predicted === 1) fp += 1
    if (actual === 0 && predicted === 0) tn += 1
    if (actual === 1 && predicted === 0) fn += 1
  })
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp)
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn)
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall)
  return { system, precision, recall, f1, auc: aucScore(yTrue, yScore), tp, fp, tn, fn }
}

function applyRule(item: Transaction): RuleDecision {
  if (item.amount <= 0) return 1
  if (item.amount > 10_000_000) return 1
  if (!item.type_TRANSFER && !item.type_CASH_OUT) return -1
  if (item.isFlaggedFraud) return 1
  return 0
}

function getRouting(item: Transaction, thresholds: Thresholds): Transaction["routing"] {
  const rule = applyRule(item)
  if (rule !== 1 && item.ml_score < thresholds.thetaLow) return "AUTO_ACCEPT"
  if (rule === 1 && item.ml_score > thresholds.thetaHigh) return "AUTO_REJECT"
  return "HITL"
}

function getRuleViolations(item: Transaction): string[] {
  const violations: string[] = []
  if (item.amount <= 0) violations.push("R1 amount <= 0")
  if (item.amount > 10_000_000) violations.push("R2 amount > 10,000,000")
  if (!item.type_TRANSFER && !item.type_CASH_OUT) violations.push("R3 non-risky payment type accepted")
  if (item.isFlaggedFraud) violations.push("R4 flagged by source system")
  return violations
}

function getRiskFactors(item: Transaction): string[] {
  const factors: string[] = []
  if (item.dest_zero_before) factors.push("Destination account had zero balance before transfer")
  if (item.orig_zero_before) factors.push("Origin account had zero balance before transfer")
  if (item.type_TRANSFER) factors.push("Transfer transaction type carries elevated model weight")
  if (item.type_CASH_OUT) factors.push("Cash-out destination requires analyst attention")
  if (item.amount_log > 12) factors.push("Large transaction amount relative to sample")
  if (item.ml_score >= 0.75) factors.push("Model score is in the high-risk band")
  return factors.length ? factors : ["Low model risk and no major positive fraud factors"]
}

function aucScore(yTrue: number[], yScore: number[]) {
  const positives = yTrue.filter((item) => item === 1).length
  const negatives = yTrue.length - positives
  if (positives === 0 || negatives === 0) return 0

  const ranked = yScore
    .map((score, index) => ({ score, label: yTrue[index] }))
    .sort((a, b) => a.score - b.score)

  let rankSum = 0
  ranked.forEach((item, index) => {
    if (item.label === 1) rankSum += index + 1
  })

  return (rankSum - (positives * (positives + 1)) / 2) / (positives * negatives)
}

function loadDecisions(): Record<number, ReviewDecision> {
  try {
    const saved = localStorage.getItem(storageKey)
    return saved ? (JSON.parse(saved) as Record<number, ReviewDecision>) : {}
  } catch {
    localStorage.removeItem(storageKey)
    return {}
  }
}

function normalizeRouting(value: string): Transaction["routing"] {
  if (value === "AUTO_REJECT") return "AUTO_REJECT"
  if (value === "HITL") return "HITL"
  return "AUTO_ACCEPT"
}

function routingTone(value: Transaction["routing"]) {
  if (value === "AUTO_REJECT") return "danger"
  if (value === "HITL") return "warning"
  return "success"
}

function numberValue(value: string) {
  return Number(value || 0)
}

function boolValue(value: string) {
  return value === "1" || value === "True" || value === "true"
}

function matchesTransactionQuery(item: Transaction, normalizedQuery: string) {
  const query = normalizedQuery.trim().toLowerCase()
  const idQuery = query.replace(/^#/, "")
  const idMatches =
    /^\d+$/.test(idQuery) &&
    (String(item.id) === String(Number(idQuery)) || item.id.toString().padStart(5, "0") === idQuery)

  return (
    idMatches ||
    item.nameOrig.toLowerCase().includes(query) ||
    item.nameDest.toLowerCase().includes(query) ||
    item.type.toLowerCase().includes(query)
  )
}

function wait(milliseconds: number) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds))
}

function formatCurrency(value: number) {
  return new Intl.NumberFormat("en-US", {
    currency: "USD",
    maximumFractionDigits: 0,
    style: "currency"
  }).format(value)
}

function formatPercent(value: number) {
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`
}

function formatBytes(value: number) {
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

function formatTime(value: string) {
  return new Intl.DateTimeFormat("en-US", {
    hour: "2-digit",
    minute: "2-digit"
  }).format(new Date(value))
}

function statusLabel(value: AnalysisStatus) {
  switch (value) {
    case "empty":
      return "Waiting for CSV"
    case "imported":
      return "CSV imported"
    case "running":
      return "Pipeline running"
    case "completed":
      return "Analysis ready"
    case "error":
      return "Action required"
  }
}

function pipelineStatusLabel(value: PipelineStatus) {
  switch (value) {
    case "pending":
      return "Pending"
    case "running":
      return "Running"
    case "completed":
      return "Done"
    case "error":
      return "Error"
  }
}

function pipelineIcon(key: PipelineStage["key"]) {
  switch (key) {
    case "ingest":
      return Database
    case "rules":
      return Layers3
    case "model":
      return ShieldAlert
    case "routing":
      return Clock3
    case "metrics":
      return Gauge
  }
}

function getPageTitle(page: Page) {
  switch (page) {
    case "overview":
      return "Operational Overview"
    case "review":
      return "Human Review Queue"
    case "trace":
      return "Transaction Deep-Dive"
    case "data-flow":
      return "Data Flow Configuration"
  }
}
