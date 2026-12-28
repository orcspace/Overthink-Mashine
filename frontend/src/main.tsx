import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Braces,
  Box,
  Cable,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  CircuitBoard,
  Clipboard,
  Code2,
  Cpu,
  Database,
  Download,
  Ellipsis,
  FileCode2,
  FileUp,
  FolderOpen,
  GitBranch,
  GitCompareArrows,
  HardDrive,
  History,
  Layers3,
  ListTree,
  LoaderCircle,
  Microscope,
  Plus,
  Search,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Terminal,
  Trash2,
  UploadCloud,
  Workflow,
  X,
  Zap,
} from "lucide-react";
import "./styles.css";

type Dict = Record<string, any>;
type Tensor = {
  name: string;
  shape: number[];
  dtype: string;
  params: number;
  nbytes: number;
  [key: string]: any;
};
type Model = {
  id: string;
  name: string;
  format: string;
  parameters: number;
  bytes: number;
  config?: Dict;
  architecture?: Dict;
  tensors?: Tensor[];
  [key: string]: any;
};
type Page =
  | "workspace"
  | "architecture"
  | "tensors"
  | "surgery"
  | "compare"
  | "benchmark"
  | "history"
  | "research"
  | "api";
const NAV = [
  { id: "workspace", label: "Models", icon: Database },
  { id: "architecture", label: "Architecture", icon: Workflow },
  { id: "tensors", label: "Tensor explorer", icon: Layers3 },
  { id: "surgery", label: "Surgery", icon: SlidersHorizontal },
  { id: "compare", label: "Compare", icon: GitCompareArrows },
  { id: "benchmark", label: "Validation", icon: Activity },
  { id: "history", label: "History", icon: History },
  { id: "research", label: "Research", icon: Microscope },
  { id: "api", label: "Agent API", icon: Terminal },
] as const;
const FmtProgress = (progress: unknown) =>
  typeof progress === "number"
    ? Math.max(0, Math.min(100, progress > 1 ? progress : progress * 100)) + "%"
    : "0%";
const labels: Record<Page, string> = {
  workspace: "Model workspace",
  architecture: "Architecture",
  tensors: "Tensor explorer",
  surgery: "Model surgery",
  compare: "Checkpoint comparison",
  benchmark: "Validation lab",
  history: "Version history",
  research: "Research & benchmarks",
  api: "Agent API",
};
const endpoint = (id: string, suffix = "") =>
  "/api/models/" + encodeURIComponent(id) + suffix;
const fmt = (n: unknown, decimals = 0): string =>
  typeof n === "number" && Number.isFinite(n)
    ? n.toLocaleString("en-US", { maximumFractionDigits: decimals })
    : "—";
const compact = (n: unknown) =>
  typeof n !== "number" || !Number.isFinite(n)
    ? "—"
    : Math.abs(n) >= 1e9
      ? (n / 1e9).toFixed(2) + "B"
      : Math.abs(n) >= 1e6
        ? (n / 1e6).toFixed(2) + "M"
        : Math.abs(n) >= 1e3
          ? (n / 1e3).toFixed(1) + "K"
          : fmt(n, 0);
const bytes = (n: unknown) =>
  typeof n !== "number" || !Number.isFinite(n)
    ? "—"
    : n >= 2 ** 30
      ? (n / 2 ** 30).toFixed(2) + " GiB"
      : n >= 2 ** 20
        ? (n / 2 ** 20).toFixed(2) + " MiB"
        : n >= 1024
          ? (n / 1024).toFixed(1) + " KiB"
          : fmt(n) + " B";
const scientific = (n: unknown) =>
  typeof n === "number" && Number.isFinite(n)
    ? n !== 0 && (Math.abs(n) < 0.0001 || Math.abs(n) > 1e5)
      ? n.toExponential(3)
      : Number(n.toPrecision(6)).toString()
    : String(n ?? "—");
const shapeText = (s?: number[]) =>
  Array.isArray(s) ? (s.length ? s.join(" × ") : "scalar") : "—";
const modelName = (m?: Model | null) => m?.name || m?.id || "Model";
const modelFrom = (r: any): Model => r?.model ?? r?.inspection ?? r;
const arrayOf = (v: unknown): any[] => (Array.isArray(v) ? v : []);
const textError = (e: any): string =>
  typeof e === "string"
    ? e
    : e instanceof Error
      ? e.message
      : String(e ?? "Unexpected error");
function printValue(v: any): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return scientific(v);
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}
async function request(url: string, method = "GET", data?: any) {
  const isForm = data instanceof FormData;
  const response = await fetch(url, {
    method,
    headers:
      data !== undefined && !isForm
        ? { "Content-Type": "application/json" }
        : undefined,
    body: data === undefined ? undefined : isForm ? data : JSON.stringify(data),
  });
  const txt = await response.text();
  let result: any;
  try {
    result = txt ? JSON.parse(txt) : {};
  } catch {
    result = txt;
  }
  if (!response.ok) {
    let message = result?.detail ?? result?.error ?? result;
    if (Array.isArray(message))
      message = message.map((x) => x?.msg ?? String(x)).join("; ");
    if (typeof message === "object") message = JSON.stringify(message);
    throw new Error(
      String(message || "Request failed") + " (" + response.status + ")",
    );
  }
  return result;
}
function Busy({ label = "Loading" }: { label?: string }) {
  return (
    <div className="busy">
      <LoaderCircle size={20} className="spin" />
      <span>{label}…</span>
    </div>
  );
}
function InlineError({
  message,
  onClose,
}: {
  message: string;
  onClose?: () => void;
}) {
  return message ? (
    <div className="error" role="alert">
      <CircleAlert size={16} />
      <span>{message}</span>
      {onClose && (
        <button aria-label="Dismiss" className="icon-button" onClick={onClose}>
          <X size={14} />
        </button>
      )}
    </div>
  ) : null;
}
function Empty({
  icon: Icon = Box,
  title,
  detail,
  children,
}: {
  icon?: any;
  title: string;
  detail: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon size={24} />
      </div>
      <h3>{title}</h3>
      <p>{detail}</p>
      {children}
    </div>
  );
}
function Metric({
  label,
  value,
  icon: Icon,
  small,
}: {
  label: string;
  value: any;
  icon?: any;
  small?: string;
}) {
  return (
    <div className="metric">
      <div className="metric-label">
        {Icon && <Icon size={15} />}
        <span>{label}</span>
      </div>
      <div className="metric-value">{value}</div>
      {small && <div className="metric-small">{small}</div>}
    </div>
  );
}
function Chip({
  children,
  tone = "neutral",
}: {
  children: React.ReactNode;
  tone?: "neutral" | "green" | "amber" | "blue";
}) {
  return <span className={"chip " + tone}>{children}</span>;
}
function JsonView({
  value,
  caption = "Structured response",
}: {
  value: any;
  caption?: string;
}) {
  const [copied, setCopied] = useState(false);
  const str =
    typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return (
    <div className="json-wrap">
      <div className="json-head">
        <span>
          <Braces size={14} /> {caption}
        </span>
        <button
          className="icon-button"
          title="Copy JSON"
          aria-label="Copy JSON"
          onClick={async () => {
            try {
              await navigator.clipboard.writeText(str ?? "");
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            } catch {
              setCopied(false);
            }
          }}
        >
          {copied ? <Check size={14} /> : <Clipboard size={14} />}
        </button>
      </div>
      <pre>{str ?? "No response"}</pre>
    </div>
  );
}
function ModelSelect({
  models,
  id,
  onChange,
  label,
}: {
  models: Model[];
  id: string;
  onChange: (v: string) => void;
  label: string;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={id} onChange={(e) => onChange(e.target.value)}>
        <option value="">Select model</option>
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {modelName(m)} · {compact(m.parameters)}
          </option>
        ))}
      </select>
    </label>
  );
}
function SectionTitle({
  eyebrow,
  title,
  desc,
  actions,
}: {
  eyebrow?: string;
  title: string;
  desc?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="section-title">
      <div>
        {eyebrow && (
          <div className="eyebrow">
            <span className="eyebrow-line" />
            {eyebrow}
          </div>
        )}
        <h1>{title}</h1>
        {desc && <p>{desc}</p>}
      </div>
      {actions && <div className="title-actions">{actions}</div>}
    </div>
  );
}
function App() {
  const [page, setPage] = useState<Page>("workspace");
  const [models, setModels] = useState<Model[]>([]);
  const [activeId, setActiveId] = useState("");
  const [active, setActive] = useState<Model | null>(null);
  const [online, setOnline] = useState<boolean | null>(null);
  const [globalError, setGlobalError] = useState("");
  const [loadingModel, setLoadingModel] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [importOpen, setImportOpen] = useState(false);
  const [tensorName, setTensorName] = useState("");
  const [tensorFilter, setTensorFilter] = useState("");
  const [surgeryTensor, setSurgeryTensor] = useState("");
  const [surgeryGraph, setSurgeryGraph] = useState(false);
  const [validation, setValidation] = useState<Dict | null>(null);
  const [lastRunPair, setLastRunPair] = useState<{
    baseId: string;
    otherId: string;
  } | null>(null);
  const activeSequence = useRef(0);
  const initialLoaded = useRef(false);
  const refresh = useCallback(async () => {
    setRefreshing(true);
    try {
      await request("/api/health");
      setOnline(true);
      const data = await request("/api/models");
      const list = Array.isArray(data) ? data : arrayOf(data.models);
      setModels(list);
      if (!initialLoaded.current && list.length) {
        setActiveId(list[0].id);
        initialLoaded.current = true;
      }
      setGlobalError("");
      return list;
    } catch (e) {
      setOnline(false);
      setGlobalError(textError(e));
      return [];
    } finally {
      setRefreshing(false);
    }
  }, []);
  useEffect(() => {
    void refresh();
  }, [refresh]);
  useEffect(() => {
    const seq = ++activeSequence.current;
    if (!activeId) {
      setActive(null);
      setLoadingModel(false);
      return;
    }
    setLoadingModel(true);
    setActive(null);
    void request(endpoint(activeId))
      .then((result) => {
        if (seq === activeSequence.current) {
          setActive({ ...modelFrom(result), id: activeId });
          setTensorName("");
          setTensorFilter("");
          setSurgeryTensor("");
          setSurgeryGraph(false);
        }
      })
      .catch((e) => {
        if (seq === activeSequence.current) setGlobalError(textError(e));
      })
      .finally(() => {
        if (seq === activeSequence.current) setLoadingModel(false);
      });
  }, [activeId]);
  const selectModel = (id: string) => {
    setActiveId(id);
    setTensorName("");
    setTensorFilter("");
  };
  const openImported = async (newModel: Model) => {
    await refresh();
    if (newModel.id) {
      setActiveId(newModel.id);
      setImportOpen(false);
      setPage("workspace");
    }
  };
  const openTensor = (name: string, query = "") => {
    setTensorName(name);
    setTensorFilter(query);
    setPage("tensors");
  };
  const openSurgery = (name: string, graph = false) => {
    setSurgeryTensor(name);
    setSurgeryGraph(graph);
    setPage("surgery");
  };
  const changePage = (id: Page) => {
    setPage(id);
  };
  const showRequireModel = () =>
    loadingModel ? (
      <Busy label="Opening checkpoint" />
    ) : (
      <Empty
        icon={Database}
        title="No checkpoint selected"
        detail="Import a local model or create the tiny demo checkpoint to start exploring."
      >
        <button className="button primary" onClick={() => setImportOpen(true)}>
          <Plus size={16} /> Import model
        </button>
      </Empty>
    );
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="#workspace"
          onClick={(e) => {
            e.preventDefault();
            setPage("workspace");
          }}
        >
          <span className="brand-symbol">
            <CircuitBoard size={25} strokeWidth={2.1} />
          </span>
          <span>
            overthink<span className="brand-sub">MACHINE / LAB</span>
          </span>
        </a>
        <div className="sidebar-caption">WORKSPACE</div>
        <nav>
          {NAV.map((item) => (
            <button
              key={item.id}
              className={"nav-item " + (item.id === page ? "selected" : "")}
              onClick={() => changePage(item.id)}
              aria-current={item.id === page ? "page" : undefined}
              title={item.label}
              aria-label={item.label}
            >
              <item.icon size={18} strokeWidth={1.7} />
              <span>{item.label}</span>
              {page === item.id && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="version">
            <span className="version-dot" /> Local instance{" "}
            <span className="mono">v0.1</span>
          </div>
          <span>Original checkpoints are read-only.</span>
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumbs">
            <span className="breadcrumb-root">Workbench</span>
            <ChevronRight size={15} />
            <span>{NAV.find((x) => x.id === page)?.label}</span>
          </div>
          <div className="top-controls">
            <div className="quick-select">
              <Database size={14} />
              <select
                aria-label="Active model"
                value={activeId}
                onChange={(e) => selectModel(e.target.value)}
              >
                <option value="">No active model</option>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {modelName(m)}
                  </option>
                ))}
              </select>
              <ChevronDown size={13} />
            </div>
            <button
              title="Refresh connection"
              className={"connection " + (online === false ? "offline" : "")}
              onClick={() => void refresh()}
            >
              <span className="connection-dot" />
              {online === null
                ? "Connecting"
                : online
                  ? "Local API"
                  : "Offline"}
            </button>
            <button
              className="button primary small"
              onClick={() => setImportOpen(true)}
            >
              <Plus size={16} />
              <span>Import</span>
            </button>
          </div>
        </header>
        <main className="main-content">
          <InlineError
            message={globalError}
            onClose={() => setGlobalError("")}
          />
          {active?.source_changed && (
            <div className="callout warning">
              <CircleAlert size={16} />
              <span>
                The registered source changed on disk. Re-import the checkpoint
                before applying operations or relying on previous metadata.
              </span>
            </div>
          )}
          {page === "workspace" ? (
            <Workspace
              models={models}
              model={active}
              loading={loadingModel}
              refreshing={refreshing}
              select={selectModel}
              openImport={() => setImportOpen(true)}
              onImported={openImported}
              onNavigate={changePage}
            />
          ) : page === "research" ? (
            <ResearchPage />
          ) : page === "api" ? (
            <ApiPage />
          ) : page === "compare" ? (
            <ComparePage
              models={models}
              activeId={activeId}
              onResult={(v, pair) => {
                setValidation(v);
                setLastRunPair(pair);
              }}
            />
          ) : page === "benchmark" ? (
            <ValidationPage
              models={models}
              activeId={activeId}
              result={validation}
              pair={lastRunPair}
              onResult={(v, pair) => {
                setValidation(v);
                setLastRunPair(pair);
              }}
            />
          ) : !active ? (
            showRequireModel()
          ) : page === "architecture" ? (
            <ArchitecturePage model={active} openTensor={openTensor} onEditGraph={() => openSurgery("", true)} onOpenDerivative={async m=>{await refresh();setActiveId(m.id);setPage("history");}} />
          ) : page === "tensors" ? (
            <TensorPage
              model={active}
              selected={tensorName}
              initialSearch={tensorFilter}
              onSelect={setTensorName}
              onSurgery={openSurgery}
            />
          ) : page === "surgery" ? (
            <SurgeryPage
              model={active}
              initialTensor={surgeryTensor}
              showGraph={surgeryGraph}
              onApplied={async (m) => {
                await refresh();
                setActiveId(m.id);
                setPage("history");
              }}
            />
          ) : (
            <HistoryPage model={active} onNavigate={changePage} />
          )}
        </main>
        <footer className="main-footer">
          <span>
            <span className="tiny-dot" /> Local-first · Read-only originals
          </span>
          <span>Overthink Machine / neural engineering</span>
        </footer>
      </div>
      {importOpen && (
        <ImportModal
          close={() => setImportOpen(false)}
          onImported={openImported}
        />
      )}
    </div>
  );
}
function Workspace({
  models,
  model,
  loading,
  refreshing,
  select,
  openImport,
  onImported,
  onNavigate,
}: {
  models: Model[];
  model: Model | null;
  loading: boolean;
  refreshing: boolean;
  select: (s: string) => void;
  openImport: () => void;
  onImported: (m: Model) => Promise<void>;
  onNavigate: (p: Page) => void;
}) {
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState("");
  const makeDemo = async () => {
    setCreating(true);
    setError("");
    try {
      const r = await request("/api/models/demo", "POST", {});
      await onImported(modelFrom(r));
    } catch (e) {
      setError(textError(e));
    } finally {
      setCreating(false);
    }
  };
  const arch = model?.architecture;
  const counts = useMemo(() => {
    const result: Record<string, number> = {};
    model?.tensors?.forEach(
      (t) => (result[t.dtype] = (result[t.dtype] || 0) + t.params),
    );
    return Object.entries(result).sort((a, b) => b[1] - a[1]);
  }, [model]);
  return (
    <>
      <SectionTitle
        eyebrow="NEURAL ENGINEERING ENVIRONMENT"
        title="Model workspace"
        desc="Inspect. Understand. Reassemble. Every tensor, every layer."
        actions={
          <button className="button secondary" onClick={openImport}>
            <FolderOpen size={16} /> Import checkpoint
          </button>
        }
      />
      <div className="welcome-banner">
        <div className="welcome-copy">
          <div className="live-tag">
            <span className="tiny-dot" /> LOCAL MODEL LAB
          </div>
          <h2>Think beyond the weights.</h2>
          <p>
            Explore neural architectures and make reproducible, reversible
            tensor transformations. No original checkpoint is ever modified.
          </p>
          <div className="button-row">
            <button className="button primary" onClick={openImport}>
              <Plus size={16} /> Add a model
            </button>
            <button
              className="button secondary"
              disabled={creating}
              onClick={makeDemo}
            >
              {creating ? (
                <LoaderCircle className="spin" size={16} />
              ) : (
                <Sparkles size={16} />
              )}{" "}
              Create demo
            </button>
          </div>
        </div>
        <div className="hero-orbit" aria-hidden="true">
          <div className="orbit-ring orbit-a" />
          <div className="orbit-ring orbit-b" />
          <div className="orbit-ring orbit-c" />
          <div className="orbit-core">
            <CircuitBoard size={62} strokeWidth={1.1} />
          </div>
          <span className="orbit-point p1" />
          <span className="orbit-point p2" />
          <span className="orbit-point p3" />
          <div className="orbit-caption">01 / MODEL GRAPH</div>
        </div>
      </div>
      <InlineError message={error} />
      <div className="content-grid workspace-grid">
        <section className="panel models-panel">
          <div className="panel-head">
            <div>
              <h3>
                Model library{" "}
                <span className="muted-count">{models.length}</span>
              </h3>
              <p>Imported local checkpoints</p>
            </div>
            {refreshing ? (
              <LoaderCircle size={15} className="spin" />
            ) : (
              <Database size={18} className="muted-icon" />
            )}
          </div>
          {models.length ? (
            <div className="model-list">
              {models.map((m) => (
                <button
                  className={
                    "model-row " + (m.id === model?.id ? "active" : "")
                  }
                  key={m.id}
                  onClick={() => select(m.id)}
                >
                  <div className="model-icon">
                    <Box size={21} />
                  </div>
                  <div className="model-title">
                    <strong>{modelName(m)}</strong>
                    <small>
                      {m.format || "Checkpoint"} · {bytes(m.bytes)}
                    </small>
                  </div>
                  <span className="model-param mono">
                    {compact(m.parameters)}
                    <small>params</small>
                  </span>
                  <ChevronRight size={16} />
                </button>
              ))}
            </div>
          ) : (
            <Empty
              icon={Database}
              title="Your laboratory starts here"
              detail="Import a Safetensors file, an HF checkpoint folder or a supported GGUF file."
            >
              <button
                className="button secondary"
                onClick={makeDemo}
                disabled={creating}
              >
                Load a real tiny demo <ArrowRight size={15} />
              </button>
            </Empty>
          )}
        </section>
        <section className="panel model-detail">
          <div className="panel-head">
            <div>
              <h3>Selected model</h3>
              <p>Checkpoint summary</p>
            </div>
            {model && (
              <Chip tone="green">
                <span className="tiny-dot" /> Active
              </Chip>
            )}
          </div>
          {loading ? (
            <Busy label="Inspecting model" />
          ) : model ? (
            <>
              <div className="detail-heading">
                <span className="model-icon large">
                  <Box size={26} />
                </span>
                <div>
                  <h2>{modelName(model)}</h2>
                  <p>{model.format || "Unknown format"}</p>
                </div>
              </div>
              <div className="metrics mini">
                <Metric
                  label="Parameters"
                  value={compact(model.parameters)}
                  icon={Cpu}
                />
                <Metric
                  label="Weight storage"
                  value={bytes(model.bytes)}
                  icon={HardDrive}
                />
                <Metric
                  label="Tensors"
                  value={fmt(model.tensors?.length)}
                  icon={Layers3}
                />
                <Metric
                  label="Layers"
                  value={fmt(arch?.layer_count)}
                  icon={Workflow}
                />
              </div>
              {counts.length > 0 && (
                <div className="dtype-summary">
                  <div className="small-heading">PARAMETER PRECISION</div>
                  <div className="dtype-bar">
                    {counts.map(([k, v], i) => (
                      <i
                        key={k}
                        style={{
                          width: (v / (model.parameters || 1)) * 100 + "%",
                          background: [
                            "#a7e9c5",
                            "#77a9ea",
                            "#a7a1e4",
                            "#e9bc77",
                            "#c7c9d3",
                          ][i % 5],
                        }}
                        title={k + " " + compact(v)}
                      />
                    ))}
                  </div>
                  <div className="legend">
                    {counts.map(([k, v], i) => (
                      <span key={k}>
                        <i
                          style={{
                            background: [
                              "#a7e9c5",
                              "#77a9ea",
                              "#a7a1e4",
                              "#e9bc77",
                              "#c7c9d3",
                            ][i % 5],
                          }}
                        />
                        {k} <span className="muted">{compact(v)}</span>
                      </span>
                    ))}
                  </div>
                </div>
              )}
              <div className="button-row">
                <button
                  className="button secondary"
                  onClick={() => onNavigate("architecture")}
                >
                  <Workflow size={15} /> Architecture
                </button>
                <button
                  className="button secondary"
                  onClick={() => onNavigate("tensors")}
                >
                  <Layers3 size={15} /> Inspect tensors
                </button>
                <a
                  className="button ghost"
                  href={endpoint(model.id, "/download")}
                >
                  <Download size={15} /> Export
                </a>
              </div>
            </>
          ) : (
            <Empty
              title="Select an imported model"
              detail="Metadata and tensor counts will appear here. No model data is fabricated."
            />
          )}
        </section>
      </div>
      <div className="quick-grid">
        {[
          {
            icon: Workflow,
            name: "Architecture explorer",
            desc: "Navigate structures and inferred layer topology.",
            target: "architecture",
          },
          {
            icon: Layers3,
            name: "Tensor laboratory",
            desc: "Inspect slices, histograms and numerical health.",
            target: "tensors",
          },
          {
            icon: SlidersHorizontal,
            name: "Surgery engine",
            desc: "Plan and apply transformations to a new checkpoint.",
            target: "surgery",
          },
        ].map((x) => (
          <button
            key={x.target}
            className="quick-card"
            onClick={() => onNavigate(x.target as Page)}
          >
            <span className="quick-icon">
              <x.icon size={22} />
            </span>
            <div>
              <strong>{x.name}</strong>
              <p>{x.desc}</p>
            </div>
            <ArrowUpRight size={17} />
          </button>
        ))}
      </div>
    </>
  );
}
function ImportModal({
  close,
  onImported,
}: {
  close: () => void;
  onImported: (m: Model) => Promise<void>;
}) {
  const [mode, setMode] = useState<"path" | "files" | "hf" | "demo">("path");
  const [onnxAvailable, setOnnxAvailable] = useState(false);
  useEffect(()=>{void request("/api/capabilities").then(c=>setOnnxAvailable(arrayOf(c.formats).some(f=>f.format==="ONNX"&&f.inspection===true))).catch(()=>{});},[]);
  const [path, setPath] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [repoId, setRepoId] = useState("");
  const [revision, setRevision] = useState("");
  const [allowDownload, setAllowDownload] = useState(false);
  const [job, setJob] = useState<Dict | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  useEffect(() => {
    const listener = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) close();
    };
    document.addEventListener("keydown", listener);
    return () => document.removeEventListener("keydown", listener);
  }, [busy, close]);
  async function go(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if(!onnxAvailable && ((mode==="files"&&files.some(f=>/\.onnx$/i.test(f.name)))||(mode==="path"&&/\.onnx$/i.test(path.trim())))) throw new Error("ONNX parser is not available. Install the optional ONNX dependency.");
      let result;
      if (mode === "path")
        result = await request("/api/models/import", "POST", {
          path: path.trim(),
        });
      else if (mode === "demo")
        result = await request("/api/models/demo", "POST", {});
      else if (mode === "hf") {
        result = await request("/api/models/hf-import", "POST", {
          repo_id: repoId.trim(),
          revision: revision.trim(),
          download: allowDownload,
          background: true,
        });
        if (result.job_id) {
          setJob(result);
          for (;;) {
            await new Promise((r) => setTimeout(r, 800));
            const next = await request(
              "/api/jobs/" + encodeURIComponent(result.job_id),
            );
            setJob(next);
            if (next.status === "complete") {
              result = next.result;
              break;
            }
            if (["failed", "cancelled"].includes(next.status))
              throw new Error(next.error ?? "Import " + next.status);
          }
        }
      } else {
        const form = new FormData();
        files.forEach((f) => form.append("files", f, f.name));
        result = await request("/api/models/upload", "POST", form);
      }
      await onImported(modelFrom(result));
    } catch (e) {
      setError(textError(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="modal-backdrop" onClick={() => !busy && close()}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="import-title"
        className="modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <div className="eyebrow">
              <span className="eyebrow-line" /> CHECKPOINT SOURCE
            </div>
            <h2 id="import-title">Import a model</h2>
            <p>Choose a local checkpoint or files to inspect.</p>
          </div>
          <button
            className="icon-button"
            onClick={close}
            disabled={busy}
            aria-label="Close import"
          >
            <X size={20} />
          </button>
        </div>
        <div className="segmented">
          {[
            { v: "path", icon: FolderOpen, l: "Local path" },
            { v: "files", icon: FileUp, l: "Files" },
            { v: "hf", icon: Database, l: "Hub" },
            { v: "demo", icon: Sparkles, l: "Demo" },
          ].map((item) => (
            <button
              className={mode === item.v ? "active" : ""}
              key={item.v}
              onClick={() => setMode(item.v as any)}
              disabled={busy}
            >
              <item.icon size={16} />
              {item.l}
            </button>
          ))}
        </div>
        <form ref={formRef} onSubmit={go}>
          <div className="modal-body">
            {mode === "path" ? (
              <label className="field">
                <span>Model file or checkpoint folder</span>
                <input
                  autoFocus
                  value={path}
                  onChange={(e) => setPath(e.target.value)}
                  placeholder="/path/to/checkpoint or C:\\models\\model.safetensors"
                  required
                />
                <small>
                  Paths resolve on the machine running the local API. Supports
                  Safetensors, supported sharded checkpoints, and GGUF metadata.
                </small>
              </label>
            ) : mode === "hf" ? (
              <>
                <label className="field">
                  <span>Hugging Face repository ID</span>
                  <input
                    value={repoId}
                    onChange={(e) => setRepoId(e.target.value)}
                    placeholder="Qwen/Qwen3.5-0.8B"
                    required
                  />
                </label>
                <label className="field">
                  <span>Exact 40-character commit SHA</span>
                  <input
                    className="mono"
                    value={revision}
                    onChange={(e) => setRevision(e.target.value)}
                    placeholder="Pinned revision"
                    pattern="[0-9a-fA-F]{40}"
                    required
                  />
                  <small>
                    Exact revisions only. The API never executes untrusted
                    remote code.
                  </small>
                </label>
                <label className="check-field">
                  <input
                    type="checkbox"
                    checked={allowDownload}
                    onChange={(e) => setAllowDownload(e.target.checked)}
                  />
                  <span>Allow downloading public model files</span>
                </label>
                <small>
                  Unchecked: use only already-cached files. Downloads can be
                  large.
                </small>
                {job && (
                  <div className="job-card">
                    <div>
                      <strong>{job.phase ?? job.status}</strong>
                      <span>{fmt((job.progress ?? 0) * 100, 0)}%</span>
                    </div>
                    <div className="progress-track">
                      <i style={{ width: FmtProgress(job.progress) }} />
                    </div>
                    {busy && job.id && (
                      <button
                        type="button"
                        className="button ghost small"
                        onClick={async () => {
                          try {
                            setJob(
                              await request(
                                "/api/jobs/" + job.id + "/cancel",
                                "POST",
                                {},
                              ),
                            );
                          } catch (e) {
                            setError(textError(e));
                          }
                        }}
                      >
                        Cancel after current safe operation
                      </button>
                    )}
                  </div>
                )}
              </>
            ) : mode === "files" ? (
              <>
                <div
                  role="button"
                  tabIndex={0}
                  aria-label="Choose model files"
                  onClick={() => inputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ")
                      inputRef.current?.click();
                  }}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    setFiles(Array.from(e.dataTransfer.files));
                  }}
                  className="dropzone"
                >
                  <UploadCloud size={32} />
                  <strong>Drop checkpoint files here</strong>
                  <span>or click to browse · .safetensors, .gguf, .json{onnxAvailable?", .onnx":""}</span>
                </div>
                <input
                  type="file"
                  className="sr-only"
                  multiple
                  ref={inputRef}
                  accept={".safetensors,.gguf,.json"+(onnxAvailable?",.onnx":"")}
                  onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
                />
                {files.length > 0 && (
                  <div className="file-list">
                    {files.map((f, i) => (
                      <div key={f.name + i}>
                        <FileCode2 size={15} />
                        <span>{f.name}</span>
                        <small>{bytes(f.size)}</small>
                        <button
                          className="icon-button"
                          type="button"
                          aria-label={"Remove " + f.name}
                          onClick={() =>
                            setFiles(files.filter((_, j) => j !== i))
                          }
                        >
                          <X size={14} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div className="demo-info">
                <Sparkles size={24} />
                <div>
                  <strong>Deterministic tiny checkpoint</strong>
                  <p>
                    Creates genuine small tensors for inspecting shapes,
                    metadata and testing reversible transformations without a
                    model download.
                  </p>
                </div>
              </div>
            )}
            <InlineError message={error} />
          </div>
          <div className="modal-footer">
            <span className="muted">
              <Check size={15} /> Originals remain unchanged
            </span>
            <button
              className="button primary"
              disabled={
                busy ||
                (mode === "path" && !path.trim()) ||
                (mode === "files" && !files.length) ||
                (mode === "hf" &&
                  (!repoId.trim() ||
                    !/^[0-9a-fA-F]{40}$/.test(revision.trim())))
              }
              type="submit"
            >
              {busy ? (
                <LoaderCircle size={16} className="spin" />
              ) : (
                <ArrowRight size={16} />
              )}{" "}
              {busy
                ? "Importing…"
                : mode === "demo"
                  ? "Create demo"
                  : "Import model"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
function SerializedGraph({model,openTensor}:{model:Model;openTensor:(name:string)=>void}) {
  const a=model.architecture??{};
  const nodes=arrayOf(a.nodes), edges=arrayOf(a.edges);
  const [query,setQuery]=useState("");
  const [selected,setSelected]=useState("");
  const [page,setPage]=useState(0);
  const map=useMemo(()=>new Map(nodes.map(n=>[n.id,n])),[a.nodes]);
  const matches=useMemo(()=>nodes.filter(n=>[n.label,n.type,n.id,n.domain].some(v=>String(v??"").toLowerCase().includes(query.toLowerCase()))),[a.nodes,query]);
  const current=map.get(selected)??matches[0];
  const incoming=useMemo(()=>edges.filter(e=>e.target===current?.id),[a.edges,current?.id]);
  const outgoing=useMemo(()=>edges.filter(e=>e.source===current?.id),[a.edges,current?.id]);
  const [edgeLimit,setEdgeLimit]=useState(30);
  useEffect(()=>{setEdgeLimit(30);},[current?.id]);
  const nodeButton=(id:string)=><button className="text-button" onClick={()=>{setSelected(id);setQuery("");setPage(Math.max(0,Math.floor(nodes.findIndex(n=>n.id===id)/40)));}}>{map.get(id)?.label??id}</button>;
  return <>
    <SectionTitle eyebrow="SERIALIZED VALUE FLOW" title="ONNX architecture" desc="Inspect actual top-level operators and named value connections in the checkpoint." actions={<Chip tone="amber">Read-only · not runtime verified</Chip>}/>
    <div className="metrics"><Metric label="Serialized operators" value={fmt(a.operator_count)} icon={Workflow}/><Metric label="Graph nodes" value={fmt(nodes.length)} icon={Layers3}/><Metric label="Value edges" value={fmt(edges.length)} icon={GitBranch}/><Metric label="Nested graphs uninspected" value={fmt(a.nested_graph_count)} icon={Box}/></div>
    <div className="callout warning"><CircleAlert size={18}/><div><strong>Static serialized graph, no execution</strong><p>{a.note??"Only the serialized graph is inspected."} External initializers remain unread; no operator execution or shape inference has been performed.</p></div></div>
    <div className="content-grid architecture-grid">
      <section className="panel"><div className="panel-head"><div><h3>Serialized operators and values</h3><p>{matches.length} matching nodes · 40 per page</p></div></div>
      <div className="panel-body"><label className="field"><span>Search graph nodes</span><input value={query} onChange={e=>{setQuery(e.target.value);setPage(0);setSelected("");}} placeholder="Operator, value, domain..."/></label>
      <div className="layer-stack onnx-node-list">{matches.slice(page*40,page*40+40).map(n=><button key={n.id} className={"layer-tile "+(current?.id===n.id?"selected-layer":"")} aria-pressed={current?.id===n.id} onClick={()=>setSelected(n.id)}><Workflow size={17}/><span><strong>{n.label}</strong><small>{n.type}</small></span><ChevronRight size={14}/></button>)}</div>
      <div className="button-row spaced"><button className="button secondary small" disabled={page===0} onClick={()=>setPage(page-1)}>Previous</button><span className="muted">Page {page+1} of {Math.max(1,Math.ceil(matches.length/40))}</span><button className="button secondary small" disabled={(page+1)*40>=matches.length} onClick={()=>setPage(page+1)}>Next</button></div></div></section>
      <section className="panel"><div className="panel-head"><div><h3>Selected operator value flow</h3><p>Actual serialized edges · no inferred linear chain</p></div></div><div className="panel-body">{current?<><Chip tone="blue">{current.type}</Chip><h2 className="block-title">{current.label}</h2>{current.domain&&<p className="muted mono">{current.domain}</p>}
      {current.type==="initializer"&&<button className="button secondary" onClick={()=>openTensor(current.label)}>Inspect initializer</button>}
      <div className="small-heading">INPUT EDGES · {incoming.length}</div><div className="onnx-edges">{incoming.slice(0,edgeLimit).map((e,i)=><div key={i}><span>{nodeButton(e.source)}</span><ArrowRight size={15}/><span><strong>{e.value}</strong><small>Input {e.input_index}</small></span></div>)}</div>
      <div className="small-heading">OUTPUT EDGES · {outgoing.length}</div><div className="onnx-edges">{outgoing.slice(0,edgeLimit).map((e,i)=><div key={i}><span><strong>{e.value}</strong><small>Serialized value</small></span><ArrowRight size={15}/><span>{nodeButton(e.target)}</span></div>)}</div>
      {Math.max(incoming.length,outgoing.length)>edgeLimit && <button className="button secondary small" onClick={()=>setEdgeLimit(edgeLimit+30)}>Show more edges</button>}</>:<Empty icon={Workflow} title="No matching nodes" detail="Search for an operator or initializer."/>}</div></section>
    </div>
  </>;
}
function ActivationInspector({model,available}:{model:Model;available:boolean}){
  const [catalog,setCatalog]=useState<Dict|null>(null);
  const [selected,setSelected]=useState<string[]>([]);
  const [search,setSearch]=useState("");
  const [page,setPage]=useState(0);
  const [tokens,setTokens]=useState("");
  const [limit,setLimit]=useState("64");
  const [result,setResult]=useState<Dict|null>(null);
  const [busy,setBusy]=useState("");
  const [error,setError]=useState("");
  const [ablate,setAblate]=useState("");
  const [channelText,setChannelText]=useState("");
  const [job,setJob]=useState<Dict|null>(null);
  const generation=useRef(0);
  useEffect(()=>()=>{generation.current++;},[]);
  const moduleList=arrayOf(catalog?.modules).filter((n):n is string=>typeof n==="string");
  const filtered=moduleList.filter(n=>n.toLowerCase().includes(search.toLowerCase()));
  const runtimeBody={device:"cpu",dtype:"float32",attention_backend:"eager"};
  const eligible=available && !/onnx|gguf/i.test(model.format);
  const discover=async()=>{
    const seq=++generation.current;
    setBusy("discover");setError("");setCatalog(null);setSelected([]);setAblate("");setResult(null);
    try {
      const r=await request(endpoint(model.id,"/activation-modules"),"POST",runtimeBody);
      if(seq===generation.current){setCatalog(r);setSearch("");setPage(0);}
    }catch(e){if(seq===generation.current)setError(textError(e));}
    finally{if(seq===generation.current)setBusy("");}
  };
  const parseInts=(text:string,limit:number,label:string)=>{
    const values=text.trim().startsWith("[")?JSON.parse(text):text.split(",").map(v=>{if(!/^\d+$/.test(v.trim()))throw new Error(label+" must be non-negative integer IDs.");return Number(v.trim());});
    if(!Array.isArray(values)||!values.length||values.length>limit||values.some(v=>!Number.isInteger(v)||v<0||v>2147483647))throw new Error(label+" must contain 1–"+limit+" non-negative integer IDs.");
    return values as number[];
  };
  const run=async(withAblation:boolean)=>{
    const seq=++generation.current;
    setBusy(withAblation?"ablation":"probe");setError("");setJob(null);setResult(null);
    try {
      if(!selected.length||selected.length>4)throw new Error("Select one to four discovered module paths.");
      const token_ids=parseInts(tokens,64,"Token IDs");
      const payload:Dict={...runtimeBody,modules:selected,token_ids,max_samples:Number(limit),background:true};
      if(withAblation){
        if(!ablate||!selected.includes(ablate))throw new Error("Choose one selected module for temporary ablation.");
        const channels=parseInts(channelText,32,"Channel indices");
        if(new Set(channels).size!==channels.length)throw new Error("Channel indices must be distinct.");
        payload.ablation={module:ablate,channels};
      }
      let value=await request(endpoint(model.id,"/activations"),"POST",payload);
      if(value.job_id){
        const id=value.job_id;
        if(seq===generation.current)setJob(value);
        for(;;){
          if(seq!==generation.current)return;
          await new Promise(r=>setTimeout(r,600));
          const progress=await request("/api/jobs/"+encodeURIComponent(id));
          if(seq!==generation.current)return;
          setJob(progress);
          if(progress.status==="complete"){value=progress.result;break;}
          if(["failed","cancelled"].includes(progress.status))throw new Error(progress.error??progress.status);
        }
      }
      if(seq===generation.current)setResult(value);
    }catch(e){if(seq===generation.current)setError(textError(e));}
    finally{if(seq===generation.current)setBusy("");}
  };
  const selectModule=(name:string)=>{
    setSelected(prev=>prev.includes(name)?prev.filter(n=>n!==name):prev.length<4?[...prev,name]:prev);
    if(ablate===name)setAblate("");
    setResult(null);
  };
  const report=arrayOf(result?.activations);
  const effect=result?.ablation;
  const diff=effect?.logit_difference??{};
  return <section className="panel activation-panel" aria-label="Native activation inspector" aria-busy={!!busy}>
    <div className="panel-head"><div><h3>Native activation inspector</h3><p>Actual forward-pass module outputs and transient intervention</p></div><Chip tone={eligible?"green":"amber"}>{eligible?"Runtime dependency available":"Native runtime required"}</Chip></div>
    <div className="panel-body activation-body">
      <div className="callout info"><Activity size={16}/><div><strong>Read-only checkpoint, bounded forward probe</strong><p>Loads a supported native model on CPU (FP32, eager attention). Hooks inspect the first observed floating output; temporary channel zeroing affects only one diagnostic forward pass. No weights are saved or modified.</p></div></div>
      {!eligible?<p className="muted small-text">Install the optional native runtime adapter and import a supported native checkpoint. GGUF and ONNX do not support native activation inspection here.</p>:<>
        <button className="button secondary full" disabled={!!busy} onClick={()=>void discover()}>{busy==="discover"?<LoaderCircle size={15} className="spin"/>:<Search size={15}/>} Discover native modules · CPU</button>
        <InlineError message={error}/>
        {busy&&<p className="muted small-text" role="status">{busy==="discover"?"Discovering supported module paths…":busy==="probe"?"Running forward activation probe…":"Running baseline and transient ablated forward passes…"}</p>}
        {catalog&&<>
          <div className="research-provenance"><strong>{catalog.model_class??"Native model"}</strong><p>{catalog.model_type??"Model family not supplied"} · {catalog.device??"cpu"} · {catalog.dtype??"float32"} · {catalog.attention_backend??"eager"}</p><p>{moduleList.length} allowlisted module paths · {catalog.derivative_kind??"native"} · {catalog.source_revision_status??""}</p></div>
          <label className="field"><span>Search native module paths</span><input value={search} disabled={!!busy} onChange={e=>{setSearch(e.target.value);setPage(0);}} placeholder="model.layers.0.mlp..."/></label>
          <div className="small-heading" role="status">SELECTED MODULES · {selected.length}/4</div>
          <div className="activation-selected">{selected.map(n=><button type="button" key={n} className="button secondary small" disabled={!!busy} onClick={()=>selectModule(n)} title={n} aria-label={"Remove selected module "+n}>{n}<X size={13}/></button>)}</div>
          <div className="activation-modules" role="group" aria-label="Native module paths">{!filtered.length&&<p className="muted small-text">No module paths match this search.</p>}{filtered.slice(page*25,page*25+25).map(n=><label className="activation-module" key={n}><input type="checkbox" checked={selected.includes(n)} disabled={!!busy||(!selected.includes(n)&&selected.length>=4)} onChange={()=>selectModule(n)}/><span>{n}</span></label>)}</div>
          <div className="button-row spaced"><button className="button secondary small" disabled={!!busy||page===0} onClick={()=>setPage(page-1)}>Previous</button><span className="muted small-text">{filtered.length} matches · page {page+1}</span><button className="button secondary small" disabled={!!busy||(page+1)*25>=filtered.length} onClick={()=>setPage(page+1)}>Next</button></div>
          <label className="field"><span>Token IDs (JSON array or comma separated)</span><textarea className="mono" value={tokens} onChange={e=>{setTokens(e.target.value);setResult(null);}} placeholder="[2, 4, 7]" disabled={!!busy}/><small>Required explicit 1–64 IDs within this model's vocabulary; no default prompt or generated text.</small></label>
          <label className="field"><span>Maximum sample values per module</span><select value={limit} disabled={!!busy} onChange={e=>{setLimit(e.target.value);setResult(null);}}>{["32","64","128","256","512","1024"].map(n=><option key={n}>{n}</option>)}</select></label>
          <button className="button primary full" disabled={!!busy||!selected.length||!tokens.trim()} onClick={()=>void run(false)}>{busy==="probe"?<LoaderCircle size={15} className="spin"/>:<Activity size={15}/>} Inspect activations</button>
          <div className="visual-card activation-ablation">
            <h4>Temporary channel ablation</h4><p className="muted small-text">Explicitly run a separate probe with selected output channels zeroed on the final feature axis. Baseline and altered last-token logits are compared; no permanent tensor changes.</p>
            <label className="field"><span>Ablation module</span><select value={ablate} disabled={!!busy||!selected.length} onChange={e=>setAblate(e.target.value)}><option value="">Choose selected module</option>{selected.map(n=><option key={n}>{n}</option>)}</select></label>
            <label className="field"><span>Channel indices (comma separated)</span><input value={channelText} disabled={!!busy} onChange={e=>setChannelText(e.target.value)} placeholder="0, 3"/><small>1–32 distinct non-negative channels. The runtime validates the actual output width and supported module type.</small></label>
            <button className="button secondary full" disabled={!!busy||!ablate||!tokens.trim()||!channelText.trim()} onClick={()=>void run(true)}>{busy==="ablation"?<LoaderCircle size={15} className="spin"/>:<GitBranch size={15}/>} Run temporary ablation</button>
          </div>
          {busy&&job&&<div className="job-card"><strong>{job.phase??job.status}</strong><div className="progress-track"><i style={{width:FmtProgress(job.progress)}}/></div><button className="button ghost small" onClick={()=>void request("/api/jobs/"+encodeURIComponent(job.job_id??job.id)+"/cancel","POST",{}).catch(e=>setError(textError(e)))}>Cancel after current safe operation</button></div>}
          {result&&<div className="activation-results" aria-label="Measured activation results" aria-live="polite">
            <div className="small-heading">MEASURED NATIVE ACTIVATIONS · {fmt(result.token_count)} TOKENS</div>
            {report.map((o,i)=><section className="visual-card" key={o.module??i}><h4 className="mono activation-path">{o.module}</h4>
              {o.executed?<><Chip tone="blue">{o.scope==="full"?"Complete observed output":o.scope==="sampled"?"Bounded output sample":"Executed"}</Chip><p className="muted small-text">{shapeText(o.shape)} · {o.dtype??"Unsupported output"} · {fmt(o.calls)} calls</p>
              {o.supported_tensor===false?<p className="muted small-text">{o.reason??"Unsupported output type"}</p>:<><div className="stats-grid activation-stats">{["total_elements","sample_count","finite_count","nonfinite_count","nan_count","inf_count","mean","rms","l2_norm","min","max"].map(k=><div key={k}><span>{k.replaceAll("_"," ")}</span><strong>{scientific(o[k])}</strong></div>)}</div>
                <details className="details"><summary>Observed sample values ({arrayOf(o.sample_values).length})</summary><div className="matrix-value-list">{arrayOf(o.sample_values).map((v,j)=><div key={j}><span>{o.sample_indices?.[j]??j}</span><strong>{scientific(v)}</strong></div>)}</div></details>
              </>}</>:<p className="muted small-text">Module did not execute for the submitted token IDs.</p>}
            </section>)}
            {effect&&<section className="visual-card activation-effect"><h4>Measured last-token logit difference</h4><Chip tone={effect.weights_modified===false?"green":"amber"}>{effect.weights_modified===false?"No weight edits":"Weight state not confirmed"}</Chip><p className="muted small-text activation-path">{effect.module} · channels {arrayOf(effect.channels).join(", ")} · {diff.scope??"Reported scope"}</p><div className="stats-grid activation-stats">{["logit_elements","common_finite_count","baseline_nonfinite","ablated_nonfinite","max_abs","mean_abs","rms","baseline_argmax","ablated_argmax","argmax_same"].map(k=><div key={k}><span>{k.replaceAll("_"," ")}</span><strong>{typeof diff[k]==="boolean"?(diff[k]?"Yes":"No"):scientific(diff[k])}</strong></div>)}</div><p className="muted small-text">Measured intervention on this one input only, not a quality or causal-generalization conclusion.</p></section>}
            {arrayOf(result.limitations).length>0&&<details className="details"><summary>Probe limitations</summary><ul>{arrayOf(result.limitations).map((l,i)=><li key={i}>{printValue(l)}</li>)}</ul></details>}
          </div>}
        </>}
      </>}
    </div>
  </section>;
}
function TextOnlyExport({model,onOpen}:{model:Model;onOpen:(m:Model)=>Promise<void>}){
  const [available,setAvailable]=useState<boolean|null>(null);
  const [plan,setPlan]=useState<Dict|null>(null);
  const [result,setResult]=useState<Model|null>(null);
  const [name,setName]=useState(model.name+"-text-only");
  const [busy,setBusy]=useState("");
  const [error,setError]=useState("");
  const [job,setJob]=useState<Dict|null>(null);
  const generation=useRef(0);
  useEffect(()=>{void request("/api/capabilities").then(c=>setAvailable(c?.text_only_export?.supported===true)).catch(()=>setAvailable(false));return()=>{generation.current++;};},[]);
  const preview=async()=>{
    const seq=++generation.current;
    setBusy("plan");setError("");setPlan(null);setResult(null);
    try{
      const data=await request(endpoint(model.id,"/text-only/plan"),"POST",{});
      if(seq===generation.current)setPlan(data);
    }catch(e){if(seq===generation.current)setError(textError(e));}
    finally{if(seq===generation.current)setBusy("");}
  };
  const exportModel=async()=>{
    if(!plan?.supported||!name.trim())return;
    const seq=++generation.current;
    setBusy("export");setError("");setResult(null);setJob(null);
    try{
      let data=await request(endpoint(model.id,"/text-only/export"),"POST",{name:name.trim(),background:true});
      if(data.job_id){
        const id=data.job_id;
        setJob(data);
        for(;;){
          if(seq!==generation.current)return;
          await new Promise(r=>setTimeout(r,600));
          const progress=await request("/api/jobs/"+encodeURIComponent(id));
          if(seq!==generation.current)return;
          setJob(progress);
          if(progress.status==="complete"){data=progress.result;break;}
          if(["failed","cancelled"].includes(progress.status))throw new Error(progress.error??progress.status);
        }
      }
      if(seq===generation.current)setResult(modelFrom(data));
    }catch(e){if(seq===generation.current)setError(textError(e));}
    finally{if(seq===generation.current)setBusy("");}
  };
  const report=result?.text_export??{};
  return <section className="panel text-projection" aria-label="Qwen text-only projection" aria-busy={!!busy}>
    <div className="panel-head"><div><h3>Qwen text-only projection</h3><p>Conditional checkpoint → standalone text decoder</p></div><Chip tone="amber">Architecture-specific</Chip></div>
    <div className="panel-body">
      <div className="callout warning"><CircleAlert size={17}/><div><strong>Vision and MTP intentionally excluded</strong><p>Available only for supported tied, unquantized Qwen3.5 conditional checkpoints. This exports retained text tensors byte-exactly to a separate model, without training. Native text parity must be measured separately; the projection is not equivalent for image or MTP workloads.</p></div></div>
      <InlineError message={error}/>
      {available===null?<Busy label="Checking projection capability"/>:available?<button className="button secondary full" disabled={!!busy} onClick={()=>void preview()}>{busy==="plan"?<LoaderCircle size={15} className="spin"/>:<ListTree size={15}/>} Preview text-only export</button>:<p className="muted small-text">Text-only export is not advertised by this local API.</p>}
      {plan&&<div className="text-projection-plan">
        <div className="small-heading">SERVER DRY PLAN · NO FILES CHANGED</div>
        <table className="research-metrics projection-counts"><thead><tr><th>Inventory</th><th>Source</th><th>Retained</th><th>Removed</th></tr></thead><tbody><tr><td>Parameters</td><td>{fmt(plan.source_parameters)}</td><td>{fmt(plan.text_parameters)}</td><td>{fmt(plan.removed_parameters)}</td></tr><tr><td>Tensors</td><td>{fmt(plan.source_tensors)}</td><td>{fmt(plan.text_tensors)}</td><td>{fmt(plan.removed_tensors)}</td></tr></tbody></table>
        <div className="stats-row"><div><span>Vision parameters removed</span><strong>{fmt(plan.removed_vision_parameters)}</strong></div><div><span>MTP parameters removed</span><strong>{fmt(plan.removed_mtp_parameters)}</strong></div></div>
        <p className="muted small-text">{printValue(plan.scope)}</p>
        {plan.new_config&&<details className="details"><summary>Proposed standalone text configuration</summary><JsonView value={plan.new_config}/></details>}
        {plan.supported&&<><label className="field"><span>Text-only derivative name</span><input value={name} onChange={e=>setName(e.target.value)} disabled={!!busy}/></label><button className="button primary full" disabled={!!busy||!name.trim()} onClick={()=>void exportModel()}>{busy==="export"?<LoaderCircle size={15} className="spin"/>:<GitBranch size={15}/>} Export separate text-only checkpoint</button></>}
        {busy==="export"&&job&&<div className="job-card"><strong>{job.phase??job.status}</strong><div className="progress-track"><i style={{width:FmtProgress(job.progress)}}/></div><button className="button ghost small" onClick={()=>void request("/api/jobs/"+encodeURIComponent(job.job_id??job.id)+"/cancel","POST",{}).catch(e=>setError(textError(e)))}>Cancel before safe commit</button></div>}
        {result&&<div className="callout info" role="status"><Check size={17}/><div><strong>Separate derivative registered</strong><p>{result.name??result.id} · {fmt(result.parameters)} parameters</p>{report.all_kept_payloads_byte_exact===true&&<p>All {fmt(report.verified_payloads)} retained tensor payloads byte-exact.</p>}{report.source_unchanged===true&&<p>Source unchanged.</p>}<p>Native parity: {String(report.native_parity??"not reported").replaceAll("_"," ")}. Run runtime validation separately.</p><button className="button secondary small" onClick={()=>void onOpen(result)}>Open derivative history</button></div></div>}
      </div>}
    </div>
  </section>;
}
function ArchitecturePage({
  model,
  openTensor,
  onEditGraph,
  onOpenDerivative,
}: {
  model: Model;
  openTensor: (name: string, query?: string) => void;
  onEditGraph: () => void;
  onOpenDerivative: (m:Model)=>Promise<void>;
}) {
  const architecture = model.architecture ?? {};
  const groups = arrayOf(architecture.groups);
  const nodes = arrayOf(architecture.nodes);
  const edges = arrayOf(architecture.edges);
  const [selected, setSelected] = useState("");
  const [view, setView] = useState<"graph" | "list">("graph");
  const [runtimeInfo, setRuntimeInfo] = useState<Dict | null>(null);
  const [runtimeError, setRuntimeError] = useState("");
  const [runtimeLoading, setRuntimeLoading] = useState(false);
  const [runtimeAvailable, setRuntimeAvailable] = useState(false);
  const group =
    groups.find((g, i) => String(g.id ?? i) === selected) ?? groups[0];
  const names = group ? arrayOf(group.tensors) : [];
  const tensorMap = useMemo(
    () => new Map((model.tensors ?? []).map((t) => [t.name, t])),
    [model],
  );
  useEffect(() => {
    setSelected("");
    setRuntimeInfo(null);
    setRuntimeError("");
    void request("/api/capabilities")
      .then((c) => setRuntimeAvailable(!!c?.runtime?.runtime_available))
      .catch(() => setRuntimeAvailable(false));
  }, [model.id]);
  const inspectRuntime = async () => {
    setRuntimeLoading(true);
    setRuntimeError("");
    try {
      setRuntimeInfo(
        await request(endpoint(model.id, "/runtime"), "POST", {
          device: "cpu",
          dtype: "float32",
        }),
      );
    } catch (e) {
      setRuntimeError(textError(e));
    } finally {
      setRuntimeLoading(false);
    }
  };
  if(architecture.serialized_graph === true) return <SerializedGraph model={model} openTensor={openTensor}/>;
  const graphNodes = nodes.length ? nodes : groups;
  const getNode = (node: any) =>
    String(node.id ?? node.name ?? node.label ?? "");
  const findGroup = (n: any) =>
    groups.find((g, i) => String(g.id ?? i) === getNode(n)) ??
    groups.find((g) => g.label === n.label);
  return (
    <>
      <SectionTitle
        eyebrow="ARCHITECTURE INTELLIGENCE"
        title="Architecture"
        desc="Explore checkpoint structure and its inferred computational topology."
        actions={
          <><button className="button secondary" onClick={onEditGraph}><GitBranch size={15} /> Edit decoder layers</button><Chip tone="amber">
            <ListTree size={14} />{" "}
            {String(architecture.source ?? "Inferred metadata").replaceAll(
              "_",
              " ",
            )}
          </Chip></>
        }
      />
      <div className="metrics">
        <Metric
          label="Model family"
          value={architecture.family || model.config?.model_type || "Unknown"}
          icon={Box}
        />
        <Metric
          label="Layers"
          value={fmt(architecture.layer_count)}
          icon={Layers3}
        />
        <Metric
          label="Hidden width"
          value={fmt(architecture.hidden_size)}
          icon={Cpu}
        />
        <Metric
          label="Tensor groups"
          value={fmt(groups.length)}
          icon={Workflow}
        />
      </div>
      <div className="content-grid architecture-grid">
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Computational structure</h3>
              <p>
                {nodes.length || groups.length} inferred nodes · {edges.length}{" "}
                reported edges
              </p>
            </div>
            <div className="segmented compact">
              <button
                className={view === "graph" ? "active" : ""}
                onClick={() => setView("graph")}
              >
                <Workflow size={15} /> Graph
              </button>
              <button
                className={view === "list" ? "active" : ""}
                onClick={() => setView("list")}
              >
                <ListTree size={15} /> List
              </button>
            </div>
          </div>
          {groups.length || nodes.length ? (
            view === "graph" ? (
              <div className="graph-board">
                <div className="graph-info">
                  <span className="tiny-dot" /> CHECKPOINT TOPOLOGY{" "}
                  <span className="muted">Config + tensor names</span>
                </div>
                <div className="graph-flow">
                  <div className="graph-node start-node">
                    <Cable size={21} />
                    <div>
                      <strong>Model input</strong>
                      <small>Logical entry</small>
                    </div>
                  </div>
                  {graphNodes.map((n, i) => {
                    const g = findGroup(n) ?? n;
                    const id = String(g.id ?? i);
                    const isSelected = group === g || selected === id;
                    const title = String(
                      g.label ?? g.name ?? g.id ?? "Node " + (i + 1),
                    );
                    const count = g.tensor_count ?? arrayOf(g.tensors).length;
                    return (
                      <React.Fragment key={getNode(n) || i}>
                        <div className="graph-edge">
                          <span />
                        </div>
                        <button
                          className={
                            "graph-node " + (isSelected ? "node-active" : "")
                          }
                          onClick={() => setSelected(id)}
                          aria-pressed={isSelected}
                        >
                          <Layers3 size={20} />
                          <div>
                            <strong>{title}</strong>
                            <small>
                              {count
                                ? count + " tensors"
                                : String(n.kind ?? n.type ?? "Inferred block")}
                              {g.parameters
                                ? " · " + compact(g.parameters) + " params"
                                : ""}
                            </small>
                          </div>
                          <ChevronRight size={16} />
                        </button>
                      </React.Fragment>
                    );
                  })}
                  <div className="graph-edge">
                    <span />
                  </div>
                  <div className="graph-node end-node">
                    <Activity size={21} />
                    <div>
                      <strong>Model output</strong>
                      <small>Logical exit</small>
                    </div>
                  </div>
                </div>
                <div className="graph-note">
                  <CircleAlert size={14} /> Diagram arranges metadata groups for
                  navigation. It is not a traced runtime graph.
                </div>
              </div>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Group</th>
                      <th>Tensors</th>
                      <th>Parameters</th>
                    </tr>
                  </thead>
                  <tbody>
                    {groups.map((g, i) => (
                      <tr
                        key={g.id ?? i}
                        onClick={() => setSelected(String(g.id ?? i))}
                        className={group === g ? "selected-row" : ""}
                      >
                        <td>
                          <button
                            className="text-button"
                            onClick={() => setSelected(String(g.id ?? i))}
                          >
                            {g.label ?? g.id ?? "Group " + (i + 1)}
                          </button>
                        </td>
                        <td>
                          {fmt(g.tensor_count ?? arrayOf(g.tensors).length)}
                        </td>
                        <td className="mono">{compact(g.parameters)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          ) : (
            <Empty
              icon={Workflow}
              title="Topology unavailable"
              detail="This model's format has not exposed architecture groups. Explore the raw tensors instead."
            />
          )}
        </section>
        <div className="stack">
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>Block inspector</h3>
                <p>Expand a group to examine its parameters</p>
              </div>
              <Microscope size={18} className="muted-icon" />
            </div>
            {group ? (
              <div className="panel-body">
                <Chip tone="blue">
                  {String(group.kind ?? group.type ?? "Tensor group")}
                </Chip>
                <h2 className="block-title">{group.label ?? group.id}</h2>
                <div className="stats-row">
                  <div>
                    <span>Params</span>
                    <strong>{fmt(group.parameters)}</strong>
                  </div>
                  <div>
                    <span>Tensors</span>
                    <strong>{fmt(group.tensor_count ?? names.length)}</strong>
                  </div>
                </div>
                <div className="small-heading">TENSORS IN THIS GROUP</div>
                <div className="tensor-links">
                  {names.length ? (
                    names.map((n: any, i) => {
                      const name =
                        typeof n === "string"
                          ? n
                          : String(n.name ?? n.id ?? "");
                      const t = tensorMap.get(name);
                      return (
                        <button key={name + i} onClick={() => openTensor(name)}>
                          <div>
                            <strong title={name}>{name}</strong>
                            <small>
                              {t
                                ? shapeText(t.shape) + " · " + t.dtype
                                : "Tensor metadata"}
                            </small>
                          </div>
                          <ArrowUpRight size={15} />
                        </button>
                      );
                    })
                  ) : (
                    <p className="muted">
                      No individual tensor links found for this group.
                    </p>
                  )}
                </div>
              </div>
            ) : (
              <Empty
                icon={Layers3}
                title="Choose a layer"
                detail="The corresponding tensor metadata will appear here."
              />
            )}
          </section>
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>Configuration</h3>
                <p>Source model properties</p>
              </div>
              <Braces size={18} className="muted-icon" />
            </div>
            <div className="panel-body">
              {model.config && Object.keys(model.config).length ? (
                <JsonView value={model.config} caption="Checkpoint config" />
              ) : (
                <p className="muted">No source configuration was found.</p>
              )}
              {edges.length > 0 && (
                <details className="details">
                  <summary>Reported graph edges ({edges.length})</summary>
                  <JsonView value={edges} />
                </details>
              )}
            </div>
          </section>
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>Runtime inspection</h3>
                <p>Optional native adapter</p>
              </div>
              <Chip tone={runtimeAvailable ? "green" : "amber"}>
                {runtimeAvailable
                  ? "Runtime available"
                  : "Runtime deps missing"}
              </Chip>
            </div>
            <div className="panel-body">
              <p className="muted small-text">
                An explicit model-load probe can confirm the class, parameter
                count and available backend. It does not trace an operator
                graph.
              </p>
              <button
                className="button secondary full"
                disabled={!runtimeAvailable || runtimeLoading}
                onClick={inspectRuntime}
              >
                {runtimeLoading ? (
                  <LoaderCircle size={15} className="spin" />
                ) : (
                  <Cpu size={15} />
                )}{" "}
                Inspect loaded model · CPU
              </button>
              <InlineError message={runtimeError} />
              {runtimeInfo && (
                <JsonView value={runtimeInfo} caption="Runtime inspection" />
              )}
            </div>
          </section>
          {model.config?.model_type==="qwen3_5" && <TextOnlyExport key={model.id} model={model} onOpen={onOpenDerivative}/>}
          <ActivationInspector key={model.id} model={model} available={runtimeAvailable}/>
        </div>
      </div>
    </>
  );
}
function Heatmap({ heatmap }: { heatmap: Dict }) {
  const rows = Number(heatmap?.rows ?? 0),
    cols = Number(heatmap?.cols ?? 0);
  let values = arrayOf(heatmap?.values)
    .flat(Infinity)
    .map((v) => (typeof v === "number" ? v : v === null ? NaN : Number(v)));
  if (!rows || !cols || !values.length)
    return <div className="visual-empty">No numeric heatmap available.</div>;
  const total = Math.min(rows * cols, values.length, 4096);
  values = values.slice(0, total);
  const max = Math.max(
    ...values.filter(Number.isFinite).map((v) => Math.abs(v)),
    1e-9,
  );
  return (
    <div>
      <div
        className="heatmap"
        style={{
          gridTemplateColumns:
            "repeat(" + Math.min(cols, 4096) + ",minmax(1px,1fr))",
        }}
      >
        {values.map((v, i) => {
          const amount = Number.isFinite(v)
            ? Math.min(1, Math.abs(v) / max)
            : 0;
          return (
            <span
              key={i}
              title={`Index ${i}: ${scientific(v)}`}
              style={{
                background: !Number.isFinite(v)
                  ? "#b65f75"
                  : v >= 0
                    ? `rgba(136, 232, 187, ${0.12 + amount * 0.86})`
                    : `rgba(115, 149, 232, ${0.12 + amount * 0.86})`,
              }}
            />
          );
        })}
      </div>
      <div className="heatmap-scale">
        <span>−{scientific(max)}</span>
        <div />
        <span>+{scientific(max)}</span>
      </div>
      <small className="muted">
        {rows} × {cols} sampled values · zero-centered color scale
      </small>
    </div>
  );
}
function Histogram({ histogram }: { histogram: Dict }) {
  const counts = arrayOf(histogram?.counts).map(Number);
  const edges = arrayOf(histogram?.edges);
  if (!counts.length || counts.every((v) => !Number.isFinite(v) || v === 0))
    return <div className="visual-empty">No histogram data available.</div>;
  const max = Math.max(...counts.filter(Number.isFinite), 1);
  return (
    <div>
      <div className="histogram">
        <div className="hist-yaxis">
          <span>{fmt(max)}</span>
          <span>0</span>
        </div>
        <div className="hist-bars">
          {counts.map((v, i) => (
            <div
              key={i}
              className="hist-col"
              style={{ height: Math.max(0, (v / max) * 100) + "%" }}
              title={`${scientific(edges[i])} → ${scientific(edges[i + 1])}: ${fmt(v)} values`}
            />
          ))}
        </div>
      </div>
      <div className="hist-axis">
        <span>{scientific(edges[0])}</span>
        <span>{edges.length ? scientific(edges[edges.length - 1]) : "—"}</span>
      </div>
    </div>
  );
}
function MatrixBars({values,indices,label}:{values:any[];indices:any[];label:string}){
  const finite=values.filter(v=>typeof v==="number"&&Number.isFinite(v)&&v>=0);
  if(!values.length||!finite.length)return <div className="visual-empty">No finite {label.toLowerCase()} values reported.</div>;
  const max=Math.max(...finite,0);
  return <div role="group" aria-label={label}>
    <div className="matrix-chart" aria-hidden="true">
      {values.map((v,i)=><div key={i} title={String(indices[i]??i)+": "+scientific(v)} className={typeof v==="number"&&Number.isFinite(v)?"":"missing"} style={{height:(typeof v==="number"&&Number.isFinite(v)&&max>0?Math.max(0,v/max*100):0)+"%"}}/>)}
    </div>
    <div className="matrix-chart-labels"><span>{indices[0]??0}</span><span>max {scientific(max)}</span><span>{indices[indices.length-1]??values.length-1}</span></div>
    <details className="details"><summary>{label} values ({values.length})</summary><div className="matrix-value-list">{values.map((v,i)=><div key={i}><span>{indices[i]??i}</span><strong>{scientific(v)}</strong></div>)}</div></details>
  </div>;
}
function MatrixDiagnostics({model,tensor}:{model:Model;tensor:Tensor}){
  const [data,setData]=useState<Dict|null>(null);
  const [loading,setLoading]=useState(false);
  const [error,setError]=useState("");
  const [size,setSize]=useState("32");
  const generation=useRef(0);
  useEffect(()=>()=>{generation.current++;},[]);
  const run=async()=>{
    const token=++generation.current;
    setLoading(true);setError("");setData(null);
    try{
      const params=new URLSearchParams({name:tensor.name,max_rows:size,max_cols:size});
      const result=await request(endpoint(model.id,"/tensor/diagnostics?"+params.toString()));
      if(token===generation.current)setData(result);
    }catch(e){if(token===generation.current)setError(textError(e));}
    finally{if(token===generation.current)setLoading(false);}
  };
  const enabled=tensor.readable!==false && !/onnx/i.test(model.format) && tensor.shape.every(n=>n>0) && /^(BOOL|F32|F16|BF16|F64|[IU](8|16|32)|Q4_0|Q4_1|Q8_0)$/.test(tensor.dtype);
  const sampleShape=data?.sampled_shape??data?.sample_shape;
  const rowRms=arrayOf(data?.row_rms),colRms=arrayOf(data?.col_rms??data?.column_rms);
  const rowIndices=arrayOf(data?.row_indices),colIndices=arrayOf(data?.col_indices??data?.column_indices);
  const singular=arrayOf(data?.singular_values);
  return <section className="visual-card matrix-diagnostics">
    <div className="matrix-diagnostics-heading"><div><h4>Matrix diagnostics</h4><p className="muted small-text">Deterministic bounded row/column sample · {shapeText(tensor.shape)}</p></div><Chip tone="amber">{tensor.quantized?"Decoded approximation":"Sample scope"}</Chip></div>
    {enabled?<><div className="matrix-controls"><label className="field"><span>Maximum sampled side</span><select value={size} disabled={loading} onChange={e=>{setSize(e.target.value);setData(null);setError("");}}>{["8","16","32","64"].map(n=><option value={n} key={n}>{n}</option>)}</select></label><button className="button secondary" disabled={loading} onClick={()=>void run()}>{loading?<LoaderCircle size={15} className="spin"/>:<Activity size={15}/>} Analyze matrix</button></div>
    <p className="muted small-text">RMS and singular spectrum describe the selected submatrix only (or the complete matrix when explicitly reported as full). They are not inference-quality or training conclusions.</p>
    <InlineError message={error}/>
    {loading&&<Busy label="Analyzing bounded matrix"/>}
    {data&&<div className="matrix-result">
      <div className="sample-status"><span className="tiny-dot"/> Analyzed {shapeText(sampleShape)} · {data.scope==="full"?"complete small matrix":"bounded submatrix"}{data.approximate?" · dequantized":""} <span className="muted">{data.sample_count!==undefined?fmt(data.sample_count)+" values":""}</span></div>
      {typeof data.bytes_read==="number"&&<p className="muted small-text">{bytes(data.bytes_read)} actual payload read{typeof data.blocks_read==="number"?" · "+fmt(data.blocks_read)+" compressed blocks":""}</p>}
      <div className="stats-grid matrix-stats">
        <div><span>Sample effective rank</span><strong>{scientific(data.effective_rank)}</strong></div>
        <div><span>Sample sparsity</span><strong>{typeof data.sparsity==="number"?fmt(data.sparsity*100,2)+"%":"—"}</strong></div>
        <div><span>Non-finite values</span><strong>{fmt(data.nonfinite_count)}</strong></div>
        <div><span>Finite values</span><strong>{fmt(data.finite_count)}</strong></div>
        <div><span>Zero values</span><strong>{fmt(data.zero_count)}</strong></div>
        <div><span>Singular values</span><strong>{data.singular_values===null?"Unavailable":fmt(singular.length)}</strong></div>
      </div>
      <div className="visual-card"><h4>Sample row RMS</h4><MatrixBars values={rowRms} indices={rowIndices} label="Sample row RMS"/></div>
      <div className="visual-card"><h4>Sample column RMS</h4><MatrixBars values={colRms} indices={colIndices} label="Sample column RMS"/></div>
      <div className="visual-card"><h4>Sample singular spectrum</h4>{data.singular_values===null?<p className="muted small-text">Spectrum and effective rank unavailable when the sample contains nonfinite values; no imputation is performed.</p>:<MatrixBars values={singular} indices={singular.map((_,i)=>i+1)} label="Singular values"/>}</div>
      {arrayOf(data.limitations).length>0&&<div className="callout info"><CircleAlert size={16}/><div>{arrayOf(data.limitations).map((l,i)=><p key={i}>{printValue(l)}</p>)}</div></div>}
      <details className="details"><summary>Diagnostic response and sample indices</summary><JsonView value={data}/></details>
    </div>}
    </>:<p className="muted small-text">Matrix diagnostics supports selected readable numeric encodings including Q4_0/Q4_1/Q8_0. ONNX, complex/float8 and 64-bit integers are unsupported here; metadata or ordinary sampling may remain available.</p>}
  </section>;
}
function TensorPage({
  model,
  selected,
  initialSearch,
  onSelect,
  onSurgery,
}: {
  model: Model;
  selected: string;
  initialSearch: string;
  onSelect: (s: string) => void;
  onSurgery: (s: string) => void;
}) {
  const [search, setSearch] = useState(initialSearch);
  const [dtype, setDtype] = useState("");
  const [pageNum, setPageNum] = useState(0);
  const [offset, setOffset] = useState(0);
  const [offsetInput, setOffsetInput] = useState("0");
  const [limit, setLimit] = useState(256);
  const [sample, setSample] = useState<Dict | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const reqId = useRef(0);
  const tensors = model.tensors ?? [];
  const picked = tensors.find((t) => t.name === selected) ?? tensors[0];
  const filtered = useMemo(
    () =>
      tensors.filter(
        (t) =>
          (!dtype || t.dtype === dtype) &&
          t.name.toLowerCase().includes(search.toLowerCase()),
      ),
    [tensors, search, dtype],
  );
  const distinct = useMemo(
    () => Array.from(new Set(tensors.map((t) => t.dtype))).sort(),
    [tensors],
  );
  const paged = filtered.slice(pageNum * 35, (pageNum + 1) * 35);
  useEffect(() => {
    setPageNum(0);
  }, [search, dtype]);
  useEffect(() => {
    setOffset(0);
    setOffsetInput("0");
  }, [picked?.name, model.id]);
  useEffect(() => {
    const seq = ++reqId.current;
    setSample(null);
    setError("");
    if (!picked || picked.readable===false) {setLoading(false);return;}
    setLoading(true);
    const params = new URLSearchParams({
      name: picked.name,
      offset: String(offset),
      limit: String(limit),
    });
    void request(endpoint(model.id, "/tensor?" + params.toString()))
      .then((r) => {
        if (seq === reqId.current) setSample(r);
      })
      .catch((e) => {
        if (seq === reqId.current) setError(textError(e));
      })
      .finally(() => {
        if (seq === reqId.current) setLoading(false);
      });
  }, [model.id, picked?.name, offset, limit]);
  const jump = (n: number) => {
    const val = Math.max(
      0,
      Math.min(
        Math.max(0, (picked?.params ?? 0) - 1),
        Math.floor(Number.isFinite(n) ? n : 0),
      ),
    );
    setOffset(val);
    setOffsetInput(String(val));
  };
  const quantized=!!picked?.quantized;
  const readable=picked?.readable!==false;
  const approximate=quantized || sample?.approximate===true;
  const stats = sample?.stats ?? {};
  const values = arrayOf(sample?.exact_values ?? sample?.values).flat(Infinity);
  return (
    <>
      <SectionTitle
        eyebrow="WEIGHT INTROSPECTION"
        title="Tensor explorer"
        desc="Inspect actual values, precision and sampled distributions without materializing entire checkpoints."
        actions={
          <Chip tone="green">
            <Layers3 size={14} />
            {fmt(tensors.length)} tensors
          </Chip>
        }
      />
      <div className="content-grid tensor-grid">
        <section className="panel tensor-browser">
          <div className="panel-head">
            <div>
              <h3>Tensor inventory</h3>
              <p>
                {filtered.length} of {tensors.length} tensors
              </p>
            </div>
            <Search size={17} className="muted-icon" />
          </div>
          <div className="filter-bar">
            <div className="search-field">
              <Search size={16} />
              <input
                aria-label="Search tensors"
                placeholder="Search tensor name…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search && (
                <button
                  className="icon-button"
                  onClick={() => setSearch("")}
                  aria-label="Clear search"
                >
                  <X size={14} />
                </button>
              )}
            </div>
            <div className="select-filter">
              <select
                aria-label="Filter tensor dtype"
                value={dtype}
                onChange={(e) => setDtype(e.target.value)}
              >
                <option value="">All dtypes</option>
                {distinct.map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
            </div>
          </div>
          <div className="table-scroll">
            <table className="tensor-table">
              <thead>
                <tr>
                  <th>Name / shape</th>
                  <th>Dtype</th>
                  <th>Params</th>
                </tr>
              </thead>
              <tbody>
                {paged.map((t) => (
                  <tr
                    key={t.name}
                    className={picked?.name === t.name ? "selected-row" : ""}
                    onClick={() => onSelect(t.name)}
                  >
                    <td>
                      <button
                        className="tensor-name"
                        title={t.name}
                        onClick={() => onSelect(t.name)}
                      >
                        {t.name}
                      </button>
                      <small>{shapeText(t.shape)}</small>
                    </td>
                    <td>
                      <Chip>{t.dtype}</Chip>
                    </td>
                    <td className="mono">{compact(t.params)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!paged.length && (
              <Empty
                icon={Search}
                title="No matching tensors"
                detail="Try a different name or dtype."
              />
            )}
          </div>
          <div className="pagination">
            <span>
              {filtered.length
                ? `${pageNum * 35 + 1}–${Math.min((pageNum + 1) * 35, filtered.length)} of ${filtered.length}`
                : "0 tensors"}
            </span>
            <div>
              <button
                className="icon-button"
                aria-label="Previous tensor page"
                disabled={!pageNum}
                onClick={() => setPageNum((p) => p - 1)}
              >
                <ChevronLeft size={16} />
              </button>
              <button
                className="icon-button"
                aria-label="Next tensor page"
                disabled={(pageNum + 1) * 35 >= filtered.length}
                onClick={() => setPageNum((p) => p + 1)}
              >
                <ChevronRight size={16} />
              </button>
            </div>
          </div>
        </section>
        <section className="panel tensor-inspector">
          <div className="panel-head">
            <div>
              <h3>Tensor inspector</h3>
              <p>{!readable?"Metadata only · no numerical decoding":approximate?"Dequantized approximations · bounded sample":"Stored values · bounded sample"}</p>
            </div>
            {picked && (
              <button
                className="button secondary small"
                disabled={/onnx|gguf/i.test(model.format)}
                title={/onnx|gguf/i.test(model.format)?"Read-only format":undefined}
                onClick={() => onSurgery(picked.name)}
              >
                <SlidersHorizontal size={15} /> Modify
              </button>
            )}
          </div>
          {picked ? (
            <div className="panel-body">
              <div className="tensor-heading">
                <div className="button-row"><Chip tone="blue">{picked.dtype}</Chip>{quantized&&<Chip tone="amber">{readable?"Quantized · approximate":"Quantized · metadata only"}</Chip>}</div>
                <h2 title={picked.name}>{picked.name}</h2>
                <p className="mono">
                  {shapeText(picked.shape)} · {fmt(picked.params)} parameters ·{" "}
                  {bytes(picked.nbytes)}
                </p>
                {quantized && picked.block_elements && <p className="mono">{picked.block_elements} values / {picked.block_bytes} encoded bytes per block</p>}
              </div>
              {quantized && readable && <div className="callout info"><CircleAlert size={16}/><div><strong>Dequantized value preview</strong><p>Numeric values, heatmaps and statistics decode stored quantized blocks. They approximate original pre-quantization weights; raw encoding, shape and storage bytes remain checkpoint metadata.</p></div></div>}
              {!readable && <div className="callout warning"><CircleAlert size={16}/><div><strong>Metadata only</strong><p>{/gguf/i.test(model.format)&&quantized?"This quantized encoding is not decoded by the current backend. Q4_0, Q4_1 and Q8_0 may support bounded previews; K/IQ and other unsupported encodings remain metadata-only.":"The backend does not expose numeric values for this tensor. Shape, dtype and size can still be inspected."}</p></div></div>}
              <div className="sampling" aria-label="Bounded tensor sample controls">
                <label className="field compact-field">
                  <span>Flat offset</span>
                  <input
                    type="number"
                    value={offsetInput}
                    disabled={!readable}
                    min={0}
                    onChange={(e) => setOffsetInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") jump(Number(offsetInput));
                    }}
                  />
                </label>
                <button
                  className="button secondary"
                  disabled={!readable}
                  onClick={() => jump(Number(offsetInput))}
                >
                  Go
                </button>
                <label className="field compact-field">
                  <span>Sample size</span>
                  <select
                    value={limit}
                    disabled={!readable}
                    onChange={(e) => setLimit(Number(e.target.value))}
                  >
                    {[64, 128, 256, 512, 1024].map((n) => (
                      <option key={n}>{n}</option>
                    ))}
                  </select>
                </label>
                <button
                  className="icon-button sample-step"
                  title="Previous sample"
                  aria-label="Previous tensor sample"
                  disabled={!readable||!offset}
                  onClick={() => jump(offset - limit)}
                >
                  <ChevronLeft size={18} />
                </button>
                <button
                  className="icon-button sample-step"
                  title="Next sample"
                  aria-label="Next tensor sample"
                  disabled={!readable||offset + limit >= (picked.params ?? 0)}
                  onClick={() => jump(offset + limit)}
                >
                  <ChevronRight size={18} />
                </button>
              </div>
              {loading ? (
                <Busy label="Reading bounded tensor slice" />
              ) : (
                <>
                  <InlineError message={error} />
                  {sample && (
                    <>
                      <div className="sample-status">
                        <span className="tiny-dot" /> Sample{" "}
                        {fmt(sample.offset ?? offset)}–
                        {fmt(
                          (sample.offset ?? offset) +
                            Math.max(0, values.length - 1),
                        )}
                        <span className="muted">
                          {sample.sampled === false
                            ? (approximate?"Full decoded-tensor statistics":"Full tensor statistics")
                            : (approximate?"Decoded sample statistics only":"Sample statistics only")}
                        </span>
                      </div>
                      {sample.numeric_view==="dequantized_sample"&&<p className="muted small-text">Storage {sample.storage_dtype} → decoded {sample.value_dtype} · {fmt(sample.blocks_read)} blocks · {bytes(sample.compressed_bytes_read)} compressed bytes read</p>}
                      <div className="stats-grid">
                        {Object.entries(stats)
                          .filter(([_, v]) => typeof v !== "object")
                          .map(([k, v]) => (
                            <div key={k}>
                              <span>{k.replaceAll("_", " ")}</span>
                              <strong title={printValue(v)}>
                                {printValue(v)}
                              </strong>
                            </div>
                          ))}
                      </div>
                      <div className="visual-card">
                        <h4>{approximate?"Approximate weight distribution":"Weight distribution"}</h4>
                        <Histogram histogram={sample.histogram ?? {}} />
                      </div>
                      <div className="visual-card">
                        <h4>{approximate?"Approximate weight heatmap":"Weight heatmap"}</h4>
                        <Heatmap heatmap={sample.heatmap ?? {}} />
                      </div>
                      <details className="details" open>
                        <summary>{approximate?"Dequantized sample values":"Sample values"} ({values.length})</summary>
                        <div className="value-table">
                          {values.length ? (
                            values.map((v, i) => (
                              <div key={i}>
                                <small>
                                  {fmt((sample.offset ?? offset) + i)}
                                </small>
                                <span>{scientific(v)}</span>
                              </div>
                            ))
                          ) : (
                            <p className="muted">No sampled values returned.</p>
                          )}
                        </div>
                      </details>
                    </>
                  )}
                </>
              )}
              {picked.shape?.length===2 && <MatrixDiagnostics key={model.id+":"+picked.name} model={model} tensor={picked}/>}
            </div>
          ) : (
            <Empty
              title="No tensor data"
              detail="This checkpoint did not expose individual tensors."
            />
          )}
        </section>
      </div>
    </>
  );
}
const OPS = [
  {id:"cast_dtype",label:"Convert precision",desc:"Cast a floating-point tensor between F32, F16 and BF16 with rounding; source protected."},
  {
    id: "scale",
    label: "Scale tensor",
    desc: "Multiply all values by a scalar.",
  },
  {
    id: "add_scalar",
    label: "Add scalar",
    desc: "Offset every element by a fixed amount.",
  },
  { id: "zero", label: "Zero tensor", desc: "Set all values to zero." },
  {
    id: "set_slice",
    label: "Set slice",
    desc: "Set a bounded flat range of values.",
  },
  {
    id: "clone",
    label: "Clone tensor",
    desc: "Copy a tensor under a new name.",
  },
  {
    id: "rename",
    label: "Rename tensor",
    desc: "Change its identifier without modifying weights.",
  },
  {
    id: "split",
    label: "Split tensor",
    desc: "Partition along a chosen axis.",
  },
  {
    id: "merge",
    label: "Merge tensors",
    desc: "Concatenate compatible tensors along an axis.",
  },
  {
    id: "compact_ffn",
    label: "Compact dense FFN",
    desc: "Select intermediate channels and compact matching projections.",
  },
  {
    id: "grouped_moe",
    label: "Grouped MoE",
    desc: "Split dense SwiGLU channels into grouped expert copies.",
  },
  {
    id: "transpose",
    label: "Transpose",
    desc: "Transpose a rank-2 weight or specify axes.",
  },
  { id: "permute", label: "Permute axes", desc: "Permute every tensor axis." },
  {
    id: "reshape",
    label: "Reshape",
    desc: "Reinterpret shape preserving element count.",
  },
  {
    id: "replace",
    label: "Replace tensor",
    desc: "Replace from an existing tensor or explicit values.",
  },
  {
    id: "layer_swap",
    label: "Swap decoder layers",
    desc: "Remap complete decoder layers; requires a runtime adapter.",
  },
  {
    id: "layer_drop",
    label: "Drop decoder layer",
    desc: "Remove a layer and renumber others; does not preserve behavior.",
  },
  {
    id: "layer_clone",
    label: "Clone decoder layer",
    desc: "Duplicate a complete layer at an insertion index.",
  },
  {
    id: "layer_reorder",
    label: "Reorder decoder layers",
    desc: "Specify a complete permutation of layer indices.",
  },
] as const;
function OpBadge({ op }: { op: Dict }) {
  return (
    <div className="operation-label">
      <GitBranch size={16} />
      <div>
        <strong>{op.op.replaceAll("_", " ")}</strong>
        <small>
          {op.tensor ?? op.prefix ?? arrayOf(op.tensors).join(", ")}
        </small>
      </div>
    </div>
  );
}
function decoderGroups(model: Model) {
  const groups = new Map<string, Map<number, {count:number;params:number;kind:string}>>();
  for (const t of model.tensors ?? []) {
    const m = /^(.*(?:\.|^)layers)\.(0|[1-9]\d*)\.(.+)$/.exec(t.name);
    if (!m || m[1].split(".").some(p => /^(vision|visual|audio|encoder|mtp)/i.test(p))) continue;
    if (!groups.has(m[1])) groups.set(m[1], new Map());
    const layers = groups.get(m[1])!;
    const index = Number(m[2]);
    const layer = layers.get(index) || {count:0,params:0,kind:"unknown"};
    layer.count++; layer.params += t.params;
    if (/^(linear_attn|linear_attention)\./.test(m[3])) layer.kind = "linear_attention";
    else if (/^(self_attn|attention|attn)\./.test(m[3])) layer.kind = "full_attention";
    layers.set(index,layer);
  }
  return [...groups].flatMap(([prefix, map]) => {
    const indices = [...map.keys()].sort((a,b)=>a-b);
    if (!indices.every((n,i)=>n===i)) return [];
    return [{prefix, layers: indices.map(i => ({...map.get(i)!, index:i}))}];
  });
}
function LayerEditor({model,locked,onQueue}:{model:Model;locked:boolean;onQueue:(op:Dict)=>void}) {
  const groups = useMemo(()=>decoderGroups(model),[model]);
  const [prefix,setPrefix] = useState(groups[0]?.prefix ?? "");
  const group = groups.find(g=>g.prefix===prefix);
  const layers = group?.layers ?? [];
  const [selected,setSelected] = useState(0);
  const [destination,setDestination] = useState(0);
  const [kind,setKind] = useState("layer_swap");
  const [draft,setDraft] = useState<Dict|null>(null);
  const cfg = model.config?.text_config ?? model.config;
  const layerTypes = Array.isArray(cfg?.layer_types) && cfg.layer_types.length===layers.length ? cfg.layer_types : null;
  const stage = () => {
    const op:Dict = {op:kind,prefix};
    if (kind==="layer_swap") Object.assign(op,{a:selected,b:destination});
    if (kind==="layer_drop") op.index=selected;
    if (kind==="layer_clone") Object.assign(op,{index:selected,insert_at:destination});
    if (kind==="layer_reorder") {
      const order=layers.map(l=>l.index); order.splice(selected,1); order.splice(destination,0,selected); op.order=order;
    }
    setDraft(op);
  };
  const preview = layers.map(l=>l.index);
  if (draft?.op==="layer_swap") [preview[draft.a],preview[draft.b]]=[preview[draft.b],preview[draft.a]];
  if (draft?.op==="layer_drop") preview.splice(draft.index,1);
  if (draft?.op==="layer_clone") preview.splice(draft.insert_at,0,draft.index);
  if (draft?.op==="layer_reorder") preview.splice(0,preview.length,...draft.order);
  const invalid=locked || !layers.length || (kind==="layer_drop" && layers.length<=1) || (["layer_reorder","layer_swap"].includes(kind) && selected===destination);
  return <div className="panel-body layer-editor">
    {!layers.length ? <Empty icon={Layers3} title="No contiguous decoder blocks" detail="Visual editing only supports canonical numbered decoder layers. Use tensor operations for other structures."/> : <>
      <div className="callout warning"><CircleAlert size={18}/><div><strong>Metadata-derived editor</strong><p>Layer families are {layerTypes?"from checkpoint configuration":"inferred from tensor names"}. Reordering or removing blocks may invalidate the model; a native runtime adapter and parity tests are still required.</p></div></div>
      <label className="field"><span>Decoder layer prefix</span><select value={prefix} onChange={e=>{setPrefix(e.target.value);setSelected(0);setDestination(0);setDraft(null);}}>{groups.map(g=><option key={g.prefix}>{g.prefix}</option>)}</select></label>
      <div className="layer-editor-grid">
        <div><div className="small-heading">SOURCE STACK · SELECT A LAYER</div><div className="layer-stack" role="group" aria-label="Source decoder layers">
          {layers.map(l=><button key={l.index} className={"layer-tile "+(selected===l.index?"selected-layer":"")} aria-pressed={selected===l.index} onClick={()=>{setSelected(l.index);setDraft(null);}}><span className="layer-number">{String(l.index).padStart(2,"0")}</span><span><strong>Layer {l.index}</strong><small>{layerTypes?.[l.index] ?? l.kind} · {l.count} tensors</small></span><span className="mono">{compact(l.params)}</span></button>)}
        </div></div>
        <div className="layer-controls">
          <div className="small-heading">STAGE TRANSFORMATION</div>
          <label className="field"><span>Layer action</span><select value={kind} onChange={e=>{setKind(e.target.value);setDestination(v=>Math.min(v,layers.length-1));setDraft(null);}}><option value="layer_swap">Swap two layers</option><option value="layer_reorder">Move layer</option><option value="layer_clone">Clone layer</option><option value="layer_drop">Drop layer</option></select></label>
          {kind!=="layer_drop" && <label className="field"><span>{kind==="layer_clone"?"Insert at position":"Destination index"}</span><select value={destination} onChange={e=>{setDestination(Number(e.target.value));setDraft(null);}}>{Array.from({length:layers.length+(kind==="layer_clone"?1:0)},(_,i)=><option key={i} value={i}>{i}{i===layers.length?" (end)":""}</option>)}</select></label>}
          <p className="muted small-text">Source layer <strong>{selected}</strong> · {kind==="layer_drop"?"Remove this layer and renumber following blocks.":"Destination refers to final decoder index."}</p>
          <button className="button secondary full" onClick={stage} disabled={invalid}>Preview layer change</button>
          {locked && <p className="muted small-text">Clear the existing transaction to stage another visual layer edit. Advanced JSON supports chained edits with explicit indices.</p>}
        </div>
        <div><div className="small-heading">PROPOSED STACK · {preview.length} LAYERS</div><div className="layer-stack" aria-live="polite">
          {preview.map((origin,index)=><div className={"layer-tile layer-preview "+(index!==origin?"moved-layer":"")} key={index}><span className="layer-number">{String(index).padStart(2,"0")}</span><span><strong>Layer {index}</strong><small>Source layer {origin}</small></span><span className="mono">{index!==origin?<ArrowRight size={15}/>:"•"}</span></div>)}
        </div></div>
      </div>
      <div className="button-row spaced"><span className="muted small-text">{draft?"Local draft only. Queue to request server dry-run.":"Select a source, choose an action, and preview."}</span><button className="button primary" disabled={locked || !draft} onClick={()=>{if(draft){onQueue(draft);setDraft(null);}}}><Plus size={15}/> Queue layer change</button></div>
    </>}
  </div>;
}
function GraphPlanPreview({plan}:{plan:Dict}) {
  const edits=arrayOf(plan.graph_edits);
  if (!edits.length) return null;
  return <section className="graph-plan"><div className="small-heading">SERVER-VALIDATED GRAPH PLAN</div>
    {edits.map((g,i)=><div className="graph-plan-card" key={i}><div className="button-row spaced"><strong>{g.prefix}</strong><Chip tone="amber">Runtime adapter required</Chip></div><p>{g.original_count} → {g.final_count} layers · {String(g.layer_types_provenance??"unknown").replaceAll("_"," ")}</p><div className="graph-plan-flow">{arrayOf(g.final_to_original_layer).map((orig,index)=><span key={index} className={orig!==index?"remapped":""} title={"Final "+index+" ← source "+orig}><strong>{index}</strong><small>← {orig}</small></span>)}</div><details className="details"><summary>Proposed config and graph changes</summary><JsonView value={g}/></details></div>)}
    <p className="muted small-text">The server validated tensor metadata and remapping only. This is not proof of runnable graph or equivalent behavior.</p>
  </section>;
}
function SurgeryPage({
  model,
  initialTensor,
  showGraph,
  onApplied,
}: {
  model: Model;
  initialTensor: string;
  showGraph: boolean;
  onApplied: (m: Model) => Promise<void>;
}) {
  const [kind, setKind] = useState("scale");
  const [graphOpen, setGraphOpen] = useState(showGraph);
  const [availableOps,setAvailableOps]=useState<string[]|null>(null);
  const [castDtype,setCastDtype]=useState("F16");
  useEffect(()=>{void request("/api/capabilities").then(c=>setAvailableOps(arrayOf(c.operations))).catch(()=>setAvailableOps(null));},[]);
  const [tensor, setTensor] = useState(
    initialTensor || (model.tensors?.[0]?.name ?? ""),
  );
  const [value, setValue] = useState("1");
  const [start, setStart] = useState("0");
  const [stop, setStop] = useState("1");
  const [newName, setNewName] = useState("");
  const [splitNames, setSplitNames] = useState("");
  const [mergeNames, setMergeNames] = useState("");
  const [axis, setAxis] = useState("0");
  const [prefix, setPrefix] = useState("");
  const [groups, setGroups] = useState("4");
  const [copies, setCopies] = useState("2");
  const [advanced, setAdvanced] = useState("");
  const [sourceTensor, setSourceTensor] = useState("");
  const [allowShape, setAllowShape] = useState(false);
  const [layerA, setLayerA] = useState("0");
  const [layerB, setLayerB] = useState("1");
  const [operations, setOperations] = useState<Dict[]>([]);
  const [plan, setPlan] = useState<Dict | null>(null);
  const [name, setName] = useState(`${model.name || "checkpoint"}-derived`);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [raw, setRaw] = useState(false);
  const [json, setJson] = useState("[]");
  const [exportJob, setExportJob] = useState<Dict | null>(null);
  const [jobId, setJobId] = useState("");
  const jobGeneration = useRef(0);
  const allTensors = model.tensors ?? [];
  useEffect(() => {
    setOperations([]);
    setJson("[]");
    setPlan(null);
    setName(`${model.name || "checkpoint"}-derived`);
    setTensor(initialTensor || model.tensors?.[0]?.name || "");
    setExportJob(null);
    setJobId("");
    setBusy("");
  }, [model.id]);
  useEffect(() => {
    if (initialTensor) setTensor(initialTensor);
  }, [initialTensor]);
  function setQueued(next: Dict[]) {
    setOperations(next);
    setJson(JSON.stringify(next, null, 2));
    setPlan(null);
    setError("");
  }
  function addOp(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    try {
      let op: Dict = { op: kind };
      if (
        kind !== "grouped_moe" &&
        kind !== "merge" &&
        kind !== "compact_ffn" &&
        !kind.startsWith("layer_")
      ) {
        if (!tensor) throw new Error("Choose a tensor");
        op.tensor = tensor;
      }
      if(kind==="cast_dtype"){if(!availableOps?.includes(kind))throw new Error("Precision conversion not advertised by this backend.");op.dtype=castDtype;}
      if (kind === "scale") op.factor = Number(value);
      if (kind === "add_scalar" || kind === "set_slice")
        op.value = Number(value);
      if (kind === "set_slice") {
        op.start = Number(start);
        op.stop = Number(stop);
        if (
          !Number.isInteger(op.start) ||
          !Number.isInteger(op.stop) ||
          op.stop <= op.start ||
          op.start < 0
        )
          throw new Error(
            "Slice bounds must be increasing non-negative integers.",
          );
      }
      if (kind === "clone" || kind === "rename") {
        op.new_name = newName.trim();
        if (!op.new_name) throw new Error("Enter the new tensor name");
      }
      if (kind === "split") {
        op.names = splitNames
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        op.axis = Number(axis);
        if (op.names.length < 2)
          throw new Error("Provide at least two output names");
      }
      if (kind === "merge") {
        op.tensors = mergeNames
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        op.axis = Number(axis);
        op.new_name = newName.trim();
        if (op.tensors.length < 2 || !op.new_name)
          throw new Error(
            "Enter at least two source tensors and an output name",
          );
      }
      if (kind === "grouped_moe") {
        op.prefix = prefix.trim();
        op.groups = Number(groups);
        op.copies = Number(copies);
        if (
          !op.prefix ||
          !Number.isInteger(op.groups) ||
          op.groups < 2 ||
          !Number.isInteger(op.copies) ||
          op.copies < 2 ||
          op.groups * op.copies > 64
        )
          throw new Error(
            "Enter a valid FFN prefix, group count ≥ 2, and copies ≥ 2 (maximum 64 experts)",
          );
      }
      if (kind === "compact_ffn") {
        op.prefix = prefix.trim();
        if (!op.prefix) throw new Error("A dense FFN prefix is required");
        const list = advanced
          .split(",")
          .map((x) => x.trim())
          .filter(Boolean)
          .map(Number);
        if (list.some((n) => !Number.isInteger(n) || n < 0) || !list.length)
          throw new Error("Supply a positive width or non-negative channels");
        if (list.length === 1) op.width = list[0];
        else op.indices = list;
      }
      if (kind === "permute" || kind === "transpose" || kind === "reshape") {
        if (advanced.trim() || kind !== "transpose") {
          const ints = advanced
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean)
            .map(Number);
          if (ints.some((n) => !Number.isInteger(n) || n < 0))
            throw new Error("Enter non-negative integer coordinates");
          op[kind === "reshape" ? "shape" : "axes"] = ints;
        }
      }
      if (kind === "replace") {
        if (sourceTensor.trim()) {
          op.from_tensor = sourceTensor.trim();
          op.allow_shape_change = allowShape;
        } else {
          const values = JSON.parse(advanced);
          if (
            !Array.isArray(values) ||
            values.some((n) => typeof n !== "number" || !Number.isFinite(n))
          )
            throw new Error(
              "Explicit tensor values must be a finite numeric JSON array",
            );
          op.values = values;
        }
      }
      if (kind.startsWith("layer_")) {
        if (prefix.trim()) op.prefix = prefix.trim();
        const a = Number(layerA),
          b = Number(layerB);
        if (kind === "layer_reorder") {
          op.order = advanced
            .split(",")
            .map((x) => x.trim())
            .filter(Boolean)
            .map(Number);
          if (
            !op.order.length ||
            op.order.some((x: number) => !Number.isInteger(x) || x < 0)
          )
            throw new Error(
              "Enter all decoder indices as a comma-separated permutation",
            );
        } else {
          if (
            !Number.isInteger(a) ||
            a < 0 ||
            ((kind === "layer_clone" || kind === "layer_swap") &&
              (!Number.isInteger(b) || b < 0))
          )
            throw new Error("Layer indices must be non-negative integers");
          if (kind === "layer_swap") {
            op.a = a;
            op.b = b;
          } else {
            op.index = a;
            if (kind === "layer_clone") op.insert_at = b;
          }
        }
      }
      if ("value" in op && (!Number.isFinite(op.value) || value.trim() === ""))
        throw new Error("Enter a finite numeric value");
      if (
        "factor" in op &&
        (!Number.isFinite(op.factor) || value.trim() === "")
      )
        throw new Error("Enter a finite numeric factor");
      setQueued([...operations, op]);
    } catch (e) {
      setError(textError(e));
    }
  }
  function commitJson() {
    try {
      const r = JSON.parse(json);
      if (
        !Array.isArray(r) ||
        r.some(
          (x) =>
            typeof x !== "object" || x === null || typeof x.op !== "string",
        )
      )
        throw new Error(
          "Operations must be an array of objects with an op field.",
        );
      setQueued(r);
      setRaw(false);
    } catch (e) {
      setError(textError(e));
    }
  }
  const dryRun = async () => {
    setBusy("plan");
    setError("");
    try {
      const p = await request(endpoint(model.id, "/plan"), "POST", {
        operations,
      });
      setPlan(p);
      if (p?.ok === false)
        setError(
          "Plan failed validation. Review warnings and structured response.",
        );
    } catch (e) {
      setError(textError(e));
      setPlan(null);
    } finally {
      setBusy("");
    }
  };
  const apply = async () => {
    if (!plan || plan.ok === false) return;
    setBusy("apply");
    setError("");
    try {
      const r = await request(endpoint(model.id, "/apply"), "POST", {
        operations,
        name: name.trim(),
        background: true,
      });
      if (r.job_id && !r.id) {
        setExportJob(r);
        setJobId(String(r.job_id));
      } else if (
        r.job_id &&
        r.status !== "complete" &&
        r.status !== "completed"
      ) {
        setExportJob(r);
        setJobId(String(r.job_id));
      } else {
        const m = modelFrom(r);
        await onApplied(m);
        setBusy("");
      }
    } catch (e) {
      setError(textError(e));
      setBusy("");
    }
  };
  useEffect(() => {
    if (!jobId) return;
    const generation = ++jobGeneration.current;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const job = await request("/api/jobs/" + encodeURIComponent(jobId));
        if (generation !== jobGeneration.current) return;
        setExportJob(job);
        if (["complete", "completed", "succeeded"].includes(job.status)) {
          setBusy("");
          setJobId("");
          const m = modelFrom(job.result ?? job.model ?? job);
          if (m?.id) await onApplied(m);
          else
            setError("Job finished without a model ID. Refresh the library.");
          return;
        }
        if (["failed", "cancelled", "canceled", "error"].includes(job.status)) {
          setError(String(job.error ?? job.message ?? "Job " + job.status));
          setBusy("");
          setJobId("");
          return;
        }
        timer = window.setTimeout(poll, 700);
      } catch (e) {
        if (generation === jobGeneration.current) {
          setError(textError(e));
          setBusy("");
          setJobId("");
        }
      }
    };
    void poll();
    return () => {
      jobGeneration.current++;
      if (timer) clearTimeout(timer);
    };
  }, [jobId]);
  const cancel = async () => {
    try {
      const r = await request(
        "/api/jobs/" + encodeURIComponent(jobId) + "/cancel",
        "POST",
        {},
      );
      setExportJob(r);
    } catch (e) {
      setError(textError(e));
    }
  };
  const currentOp = OPS.find((x) => x.id === kind);
  let total = Number(plan?.parameters ?? plan?.new_parameters ?? 0),
    delta = Number(plan?.parameter_delta ?? 0);
  const candidates = allTensors
    .filter((t) => /\.gate_proj\.weight$/.test(t.name))
    .map((t) => t.name.replace(/\.gate_proj\.weight$/, ""));
  if(/onnx|gguf/i.test(model.format)) return <><SectionTitle eyebrow="READ-ONLY FORMAT" title="Model surgery" desc="This checkpoint format supports inspection, not weight surgery."/><section className="panel"><Empty icon={GitBranch} title="Editing unavailable" detail="ONNX and GGUF are read-only here; import an editable Safetensors checkpoint to stage changes."/></section></>;
  return (
    <>
      <SectionTitle
        eyebrow="REVERSIBLE MODEL ENGINEERING"
        title="Model surgery"
        desc="Assemble a transaction, dry-run its shape and parameter changes, and export a derivative checkpoint."
        actions={
          <Chip tone="amber">
            <GitBranch size={14} /> Original protected
          </Chip>
        }
      />
      <InlineError message={error} onClose={() => setError("")} />
      <section className="panel graph-editor-panel">
        <div className="panel-head">
          <div><h3>Visual decoder surgery</h3><p>Stage layer topology changes without modifying the source.</p></div>
          <button className="button secondary" aria-expanded={graphOpen} onClick={() => setGraphOpen(!graphOpen)}>{graphOpen ? "Hide layer editor" : "Open layer editor"}</button>
        </div>
        {graphOpen && <LayerEditor key={model.id} model={model} locked={!!busy || raw || operations.length > 0} onQueue={(op) => setQueued([...operations, op])} />}
      </section>
      <div className="content-grid surgery-grid">
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Construct an operation</h3>
              <p>Choose a transformation and its inputs</p>
            </div>
            <Settings2 size={18} className="muted-icon" />
          </div>
          <form onSubmit={addOp} className="panel-body operation-form">
            <label className="field">
              <span>Operation</span>
              <select
                value={kind}
                onChange={(e) => {
                  setKind(e.target.value);
                  setValue("1");
                }}
              >
                {OPS.filter(o=>o.id!=="cast_dtype"||availableOps?.includes(o.id)).map((o) => (
                  <option key={o.id} value={o.id}>
                    {o.label}
                  </option>
                ))}
              </select>
              <small>{currentOp?.desc}</small>
            </label>
            {kind !== "merge" &&
              kind !== "grouped_moe" &&
              kind !== "compact_ffn" &&
              !kind.startsWith("layer_") && (
                <label className="field">
                  <span>Source tensor</span>
                  <input
                    list="tensor-candidates"
                    value={tensor}
                    onChange={(e) => setTensor(e.target.value)}
                    placeholder="Choose or enter tensor"
                    required
                  />
                  <datalist id="tensor-candidates">
                    {allTensors.map((t) => (
                      <option key={t.name}>{t.name}</option>
                    ))}
                  </datalist>
                </label>
              )}
            {kind==="cast_dtype" && <label className="field"><span>Target precision</span><select value={castDtype} onChange={e=>setCastDtype(e.target.value)}>{["F32","F16","BF16"].map(v=><option key={v}>{v}</option>)}</select><small>Precision loss and underflow are possible. Apply rejects non-finite values and overflow.</small></label>}
            {(kind === "scale" ||
              kind === "add_scalar" ||
              kind === "set_slice") && (
              <label className="field">
                <span>{kind === "scale" ? "Scale factor" : "Value"}</span>
                <input
                  type="number"
                  step="any"
                  value={value}
                  onChange={(e) => setValue(e.target.value)}
                  required
                />
              </label>
            )}
            {kind === "set_slice" && (
              <div className="field-grid">
                <label className="field">
                  <span>Flat start (inclusive)</span>
                  <input
                    type="number"
                    min={0}
                    value={start}
                    onChange={(e) => setStart(e.target.value)}
                    required
                  />
                </label>
                <label className="field">
                  <span>Flat stop (exclusive)</span>
                  <input
                    type="number"
                    min={1}
                    value={stop}
                    onChange={(e) => setStop(e.target.value)}
                    required
                  />
                </label>
              </div>
            )}
            {["clone", "rename", "merge"].includes(kind) && (
              <label className="field">
                <span>Destination tensor name</span>
                <input
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="model.new_tensor.weight"
                  required
                />
              </label>
            )}
            {kind === "split" && (
              <label className="field">
                <span>Output names (comma separated)</span>
                <textarea
                  value={splitNames}
                  onChange={(e) => setSplitNames(e.target.value)}
                  placeholder="expert_0.weight, expert_1.weight"
                  required
                />
              </label>
            )}
            {kind === "merge" && (
              <label className="field">
                <span>Source tensor names (comma separated)</span>
                <textarea
                  value={mergeNames}
                  onChange={(e) => setMergeNames(e.target.value)}
                  placeholder="tensor.a, tensor.b"
                  required
                />
              </label>
            )}
            {["split", "merge"].includes(kind) && (
              <label className="field">
                <span>Axis</span>
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={axis}
                  onChange={(e) => setAxis(e.target.value)}
                  required
                />
              </label>
            )}
            {kind === "grouped_moe" && (
              <>
                <label className="field">
                  <span>Dense SwiGLU module prefix</span>
                  <input
                    value={prefix}
                    onChange={(e) => setPrefix(e.target.value)}
                    list="moe-prefixes"
                    placeholder="model.layers.3.mlp"
                    required
                  />
                  <datalist id="moe-prefixes">
                    {candidates.map((p) => (
                      <option key={p}>{p}</option>
                    ))}
                  </datalist>
                  <small>
                    Requires compatible gate_proj, up_proj and down_proj
                    tensors.
                  </small>
                </label>
                <div className="field-grid">
                  <label className="field">
                    <span>Groups</span>
                    <input
                      type="number"
                      min={1}
                      max={128}
                      value={groups}
                      onChange={(e) => setGroups(e.target.value)}
                      required
                    />
                  </label>
                  <label className="field">
                    <span>Copies per group</span>
                    <input
                      type="number"
                      min={2}
                      max={32}
                      value={copies}
                      onChange={(e) => setCopies(e.target.value)}
                      required
                    />
                  </label>
                </div>
                <div className="callout warning">
                  <CircleAlert size={16} />
                  <span>
                    Grouped MoE may require a custom runtime. Exported tensor
                    topology is not automatically compatible with standard
                    Transformers.
                  </span>
                </div>
              </>
            )}
            {kind === "compact_ffn" && (
              <>
                <label className="field">
                  <span>Dense SwiGLU module prefix</span>
                  <input
                    value={prefix}
                    onChange={(e) => setPrefix(e.target.value)}
                    placeholder="model.layers.3.mlp"
                    required
                  />
                </label>
                <label className="field">
                  <span>Target width or comma-separated channel indices</span>
                  <input
                    value={advanced}
                    onChange={(e) => setAdvanced(e.target.value)}
                    placeholder="896 or 0,1,2,3"
                    required
                  />
                  <small>
                    One number means contiguous width. Several numbers select
                    explicit channels.
                  </small>
                </label>
                <div className="callout warning">
                  <CircleAlert size={16} />
                  <span>
                    Compaction changes the function. Validate and distill the
                    derivative before use.
                  </span>
                </div>
              </>
            )}
            {["permute", "transpose", "reshape"].includes(kind) && (
              <label className="field">
                <span>
                  {kind === "reshape"
                    ? "New shape (comma-separated dimensions)"
                    : "Axis order (comma-separated)"}
                </span>
                <input
                  value={advanced}
                  onChange={(e) => setAdvanced(e.target.value)}
                  placeholder={kind === "reshape" ? "16, 32" : "1, 0"}
                  required={kind !== "transpose"}
                />
                <small>
                  {kind === "transpose"
                    ? "Empty order uses rank-2 transpose."
                    : "The engine checks tensor rank and shape validity."}
                </small>
              </label>
            )}
            {kind === "replace" && (
              <>
                <label className="field">
                  <span>Replacement source tensor (optional)</span>
                  <input
                    list="tensor-candidates"
                    value={sourceTensor}
                    onChange={(e) => setSourceTensor(e.target.value)}
                    placeholder="model.other.weight"
                  />
                </label>
                {sourceTensor.trim() ? (
                  <label className="check-field">
                    <input
                      type="checkbox"
                      checked={allowShape}
                      onChange={(e) => setAllowShape(e.target.checked)}
                    />
                    <span>
                      Allow dtype/shape changes (runtime validation required)
                    </span>
                  </label>
                ) : (
                  <label className="field">
                    <span>Explicit flat numeric values (JSON)</span>
                    <textarea
                      value={advanced}
                      onChange={(e) => setAdvanced(e.target.value)}
                      placeholder="[0.1, 0.2, 0.3]"
                      required
                    />
                  </label>
                )}
              </>
            )}
            {kind.startsWith("layer_") && (
              <>
                <label className="field">
                  <span>Decoder layer prefix (optional)</span>
                  <input
                    value={prefix}
                    onChange={(e) => setPrefix(e.target.value)}
                    placeholder="model.layers"
                  />
                  <small>
                    Leave empty to infer an unambiguous decoder namespace.
                  </small>
                </label>
                {kind === "layer_reorder" ? (
                  <label className="field">
                    <span>Full sequence of original layer indices</span>
                    <input
                      value={advanced}
                      onChange={(e) => setAdvanced(e.target.value)}
                      placeholder="0, 2, 1, 3"
                      required
                    />
                  </label>
                ) : (
                  <div className="field-grid">
                    <label className="field">
                      <span>Source layer index</span>
                      <input
                        type="number"
                        min="0"
                        value={layerA}
                        onChange={(e) => setLayerA(e.target.value)}
                      />
                    </label>
                    {kind !== "layer_drop" && (
                      <label className="field">
                        <span>
                          {kind === "layer_swap"
                            ? "Second index"
                            : "Insert at index"}
                        </span>
                        <input
                          type="number"
                          min="0"
                          value={layerB}
                          onChange={(e) => setLayerB(e.target.value)}
                        />
                      </label>
                    )}
                  </div>
                )}
                <div className="callout warning">
                  <CircleAlert size={16} />
                  <span>
                    Layer surgery remaps matching tensors and proposes
                    architecture changes. It cannot guarantee an executable
                    model or preserved outputs; a dedicated runtime adapter and
                    cache tests are required.
                  </span>
                </div>
              </>
            )}
            <button type="submit" className="button primary" disabled={!!busy}>
              <Plus size={16} /> Add to transaction
            </button>
          </form>
        </section>
        <div className="stack">
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>
                  Transaction{" "}
                  <span className="muted-count">{operations.length}</span>
                </h3>
                <p>Runs in order, against the original checkpoint</p>
              </div>
              <button
                className="button ghost small"
                onClick={() => setRaw((x) => !x)}
              >
                <Code2 size={15} /> {raw ? "Form" : "Edit JSON"}
              </button>
            </div>
            <div className="panel-body">
              {raw ? (
                <>
                  <textarea
                    aria-label="Operation JSON"
                    className="json-editor"
                    value={json}
                    onChange={(e) => {
                      setJson(e.target.value);
                      setPlan(null);
                    }}
                  />
                  <button className="button secondary" onClick={commitJson}>
                    Load transaction JSON
                  </button>
                </>
              ) : operations.length ? (
                <div className="operation-list">
                  {operations.map((op, i) => (
                    <div className="operation-row" key={i}>
                      <span className="op-index mono">
                        {String(i + 1).padStart(2, "0")}
                      </span>
                      <OpBadge op={op} />
                      <div className="op-controls">
                        <button
                          className="icon-button"
                          title="Move up"
                          aria-label={`Move operation ${i + 1} up`}
                          disabled={i === 0 || !!busy}
                          onClick={() => {
                            const list = [...operations];
                            [list[i - 1], list[i]] = [list[i], list[i - 1]];
                            setQueued(list);
                          }}
                        >
                          <ArrowUpRight size={14} />
                        </button>
                        <button
                          className="icon-button"
                          title="Move down"
                          aria-label={`Move operation ${i + 1} down`}
                          disabled={i === operations.length - 1 || !!busy}
                          onClick={() => {
                            const list = [...operations];
                            [list[i + 1], list[i]] = [list[i], list[i + 1]];
                            setQueued(list);
                          }}
                        >
                          <ArrowDown size={14} />
                        </button>
                        <button
                          className="icon-button danger"
                          title="Remove"
                          aria-label={`Remove operation ${i + 1}`}
                          disabled={!!busy}
                          onClick={() =>
                            setQueued(operations.filter((_, j) => j !== i))
                          }
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <Empty
                  icon={GitBranch}
                  title="No operations queued"
                  detail="Add an operation to begin a reproducible transformation."
                />
              )}
              {operations.length > 0 && !raw && (
                <div className="button-row spaced">
                  <button
                    className="button ghost"
                    disabled={!!busy}
                    onClick={() => setQueued([])}
                  >
                    <Trash2 size={15} /> Clear all
                  </button>
                  <button
                    className="button secondary"
                    onClick={dryRun}
                    disabled={!!busy}
                  >
                    {busy === "plan" ? (
                      <LoaderCircle size={15} className="spin" />
                    ) : (
                      <Check size={16} />
                    )}{" "}
                    Dry run
                  </button>
                </div>
              )}
            </div>
          </section>
          <section className="panel">
            <div className="panel-head">
              <div>
                <h3>Transformation preview</h3>
                <p>Plan must pass before export</p>
              </div>
              {plan && (
                <Chip tone={plan.ok === false ? "amber" : "green"}>
                  {plan.ok === false ? "Validation failed" : "Plan received"}
                </Chip>
              )}
            </div>
            <div className="panel-body">
              {plan ? (
                <>
                  <div className="stats-row">
                    <div>
                      <span>Projected parameters</span>
                      <strong>{fmt(total)}</strong>
                    </div>
                    <div>
                      <span>Parameter delta</span>
                      <strong className={delta >= 0 ? "positive" : ""}>
                        {delta >= 0 ? "+" : ""}
                        {fmt(delta)}
                      </strong>
                    </div>
                  </div>
                  {typeof plan.byte_delta==="number" && <div className="stats-row"><div><span>Projected weight storage</span><strong>{bytes(plan.bytes)}</strong></div><div><span>Storage delta</span><strong>{plan.byte_delta>=0?"+":"−"}{bytes(Math.abs(plan.byte_delta))}</strong></div></div>}
                  <GraphPlanPreview plan={plan} />
                  {arrayOf(plan.warnings).length > 0 && (
                    <div className="callout warning">
                      <CircleAlert size={16} />
                      <div>
                        {arrayOf(plan.warnings).map((w, i) => (
                          <p key={i}>{printValue(w)}</p>
                        ))}
                      </div>
                    </div>
                  )}
                  <details className="details">
                    <summary>Dry-run edit manifest</summary>
                    <JsonView value={plan} caption="Transaction plan" />
                  </details>
                  <label className="field">
                    <span>Derivative checkpoint name</span>
                    <input
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="checkpoint-variant"
                    />
                  </label>
                  <button
                    className="button primary full"
                    onClick={apply}
                    disabled={!!busy || plan.ok === false || !name.trim()}
                  >
                    {busy === "apply" ? (
                      <LoaderCircle size={16} className="spin" />
                    ) : (
                      <GitBranch size={16} />
                    )}{" "}
                    {busy === "apply" ? "Applying…" : "Apply to new checkpoint"}
                  </button>
                  {exportJob && (
                    <div className="job-card">
                      <div>
                        <strong>
                          {exportJob.phase ?? exportJob.status ?? "Working"}
                        </strong>
                        <span>
                          {typeof exportJob.progress === "number"
                            ? fmt(
                                exportJob.progress > 1
                                  ? exportJob.progress
                                  : exportJob.progress * 100,
                                0,
                              ) + "%"
                            : exportJob.status}
                        </span>
                      </div>
                      <div className="progress-track">
                        <i
                          style={{
                            width:
                              typeof exportJob.progress === "number"
                                ? Math.max(
                                    0,
                                    Math.min(
                                      100,
                                      exportJob.progress > 1
                                        ? exportJob.progress
                                        : exportJob.progress * 100,
                                    ),
                                  ) + "%"
                                : "10%",
                          }}
                        />
                      </div>
                      {jobId && (
                        <button className="button ghost small" onClick={cancel}>
                          <X size={14} /> Cancel job
                        </button>
                      )}
                    </div>
                  )}
                </>
              ) : (
                <Empty
                  icon={Microscope}
                  title="Run a dry-run first"
                  detail="No weights will change. The server will validate shapes, names and parameter counts before exporting."
                />
              )}
            </div>
          </section>
        </div>
      </div>
    </>
  );
}
function CompareForm({
  models,
  activeId,
  onResult,
  currentPair,
  buttonLabel = "Compare checkpoints",
}: {
  models: Model[];
  activeId: string;
  onResult: (r: Dict, pair: { baseId: string; otherId: string }) => void;
  currentPair?: { baseId: string; otherId: string } | null;
  buttonLabel?: string;
}) {
  const [baseId, setBaseId] = useState(currentPair?.baseId ?? activeId ?? "");
  const [otherId, setOtherId] = useState(currentPair?.otherId ?? "");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const compare = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const r = await request("/api/compare", "POST", {
        base_id: baseId,
        other_id: otherId,
      });
      onResult(r, { baseId, otherId });
    } catch (e) {
      setError(textError(e));
    } finally {
      setLoading(false);
    }
  };
  return (
    <section className="panel">
      <form className="panel-body compare-form" onSubmit={compare}>
        <ModelSelect
          models={models}
          id={baseId}
          onChange={setBaseId}
          label="Baseline checkpoint"
        />
        <span className="compare-arrow">
          <GitCompareArrows size={22} />
        </span>
        <ModelSelect
          models={models}
          id={otherId}
          onChange={setOtherId}
          label="Candidate checkpoint"
        />
        <button
          className="button primary"
          disabled={loading || !baseId || !otherId || baseId === otherId}
        >
          {loading ? (
            <LoaderCircle size={16} className="spin" />
          ) : (
            <GitCompareArrows size={16} />
          )}{" "}
          {buttonLabel}
        </button>
      </form>
      <div className="form-message">
        <InlineError message={error} />
        {baseId === otherId && baseId && (
          <p className="muted">Choose a different candidate to compare.</p>
        )}
      </div>
    </section>
  );
}
function TensorDeltaInspector({pair,names}:{pair:{baseId:string;otherId:string};names:string[]}) {
  const listId=React.useId();
  const [name,setName]=useState(names[0]??"");
  const [offset,setOffset]=useState("0");
  const [rows,setRows]=useState<{left:Dict;right:Dict}|null>(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  const generation=useRef(0);
  useEffect(()=>()=>{generation.current++;},[]);
  const load=async(e:React.FormEvent)=>{
    e.preventDefault();
    const n=Number(offset);
    if(!name || !Number.isSafeInteger(n) || n<0){setError("Choose a common tensor and a non-negative integer offset.");return;}
    const token=++generation.current;
    setRows(null);setError("");setBusy(true);
    try{
      const q="/tensor?"+new URLSearchParams({name,offset:String(n),limit:"64"});
      const [left,right]=await Promise.all([request(endpoint(pair.baseId,q)),request(endpoint(pair.otherId,q))]);
      if(token!==generation.current) return;
      if(JSON.stringify(left.shape)!==JSON.stringify(right.shape)||left.dtype!==right.dtype) throw new Error("Shapes or dtypes differ. Aligned numerical deltas would be misleading.");
      setRows({left,right});
    }catch(e){if(token===generation.current)setError(textError(e));}
    finally{if(token===generation.current)setBusy(false);}
  };
  const delta=(a:any,b:any,dtype:string):string=>{
    if(a===null||b===null||a===undefined||b===undefined)return "—";
    if(/^[IU]/.test(dtype)||dtype==="BOOL"){
      try{
        if((typeof a==="number"&&!Number.isSafeInteger(a))||(typeof b==="number"&&!Number.isSafeInteger(b)))return "Precision unavailable";
        return (BigInt(b)-BigInt(a)).toString();
      }catch{return "—";}
    }
    const res=Number(b)-Number(a);return Number.isFinite(res)?scientific(res):"—";
  };
  return <section className="panel">
    <div className="panel-head"><div><h3>Tensor delta inspector</h3><p>Read the same bounded flat range from both checkpoints.</p></div><Chip tone="blue">64 values / request</Chip></div>
    <form className="panel-body tensor-delta-form" onSubmit={load}>
      <label className="field"><span>Common tensor</span><input list={listId} value={name} onChange={e=>setName(e.target.value)} required disabled={busy}/><datalist id={listId}>{names.slice(0,5000).map(n=><option key={n} value={n}/>)}</datalist></label>
      <label className="field"><span>Flat offset</span><input type="number" min="0" step="1" value={offset} onChange={e=>setOffset(e.target.value)} disabled={busy}/></label>
      <button type="submit" disabled={busy||!name} className="button secondary">{busy?<LoaderCircle size={15} className="spin"/>:<GitCompareArrows size={15}/>} Read tensor delta</button>
    </form>
    <InlineError message={error}/>
    {rows && <div className="table-scroll delta-table"><div className="panel-body"><strong>{rows.left.name}</strong><p className="muted small-text">{shapeText(rows.left.shape)} · {rows.left.dtype} · offset {rows.left.offset} · sampled checkpoint values, not inference outputs</p></div><table><thead><tr><th>Flat index</th><th>Baseline</th><th>Candidate</th><th>Candidate − baseline</th></tr></thead><tbody>{arrayOf(rows.left.exact_values ?? rows.left.values).map((a,i)=>{
      const b=(rows.right.exact_values ?? rows.right.values)?.[i];const d=delta(a,b,rows.left.dtype);
      return <tr key={i}><td>{Number(rows.left.offset??0)+i}</td><td className="mono">{printValue(a)}</td><td className="mono">{printValue(b)}</td><td className={"mono "+(d!=="0"&&d!=="—"?"warning-text":"")}>{d}</td></tr>;
    })}</tbody></table>{!arrayOf(rows.left.values).length && <p className="muted small-text">No values at this offset.</p>}</div>}
  </section>;
}
function ComparisonResults({
  r,
  models,
  pair,
}: {
  r: Dict;
  models: Model[];
  pair: { baseId: string; otherId: string } | null;
}) {
  const common = Array.isArray(r.common) ? r.common.length : r.common;
  const commonNames = new Set<string>(arrayOf(r.common));
  const added = arrayOf(r.added);
  const removed = arrayOf(r.removed);
  const changed = arrayOf(r.changed);
  const numeric = arrayOf(r.numeric);
  const baseline = models.find((m) => m.id === pair?.baseId);
  const candidate = models.find((m) => m.id === pair?.otherId);
  const original = r.original_parameters ?? baseline?.parameters;
  const params = r.parameters ?? candidate?.parameters;
  return (
    <>
      <div className="metrics">
        <Metric
          label="Baseline parameters"
          value={compact(original)}
          icon={Database}
          small={baseline?.name}
        />
        <Metric
          label="Candidate parameters"
          value={compact(params)}
          icon={Database}
          small={candidate?.name}
        />
        <Metric
          label="Parameter delta"
          value={
            typeof r.parameter_delta === "number"
              ? (r.parameter_delta >= 0 ? "+" : "") + compact(r.parameter_delta)
              : "—"
          }
          icon={GitCompareArrows}
        />
        <Metric label="Common tensors" value={fmt(common)} icon={Layers3} />
      </div>
      <section className="panel">
        <div className="panel-head">
          <div>
            <h3>Architecture differences</h3>
            <p>Actual names and metadata returned by the comparison engine</p>
          </div>
          <Chip tone={r.same_shapes === false ? "amber" : "green"}>
            {r.same_shapes === false
              ? "Shapes differ"
              : r.same_shapes === true
                ? "Shapes match"
                : "Metadata compared"}
          </Chip>
        </div>
        <div className="panel-body">
          <div className="diff-grid">
            {[
              {
                key: "added",
                title: "Added",
                arr: added,
                raw: r.added,
                tone: "positive",
              },
              {
                key: "removed",
                title: "Removed",
                arr: removed,
                raw: r.removed,
                tone: "negative",
              },
              {
                key: "changed",
                title: "Changed",
                arr: changed,
                raw: r.changed,
                tone: "warning-text",
              },
            ].map((x) => (
              <div key={x.key} className="diff-col">
                <h4>
                  {x.title}{" "}
                  <span className={x.tone}>
                    {fmt(Array.isArray(x.raw) ? x.arr.length : x.raw)}
                  </span>
                </h4>
                <div>
                  {x.arr.length ? (
                    x.arr.map((item, i) => (
                      <p key={i} className="mono" title={printValue(item)}>
                        {typeof item === "string"
                          ? item
                          : (item.name ?? printValue(item))}
                      </p>
                    ))
                  ) : (
                    <p className="muted">
                      {typeof x.raw === "number" && x.raw > 0
                        ? "Names not supplied"
                        : "No entries"}
                    </p>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
      {numeric.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Sampled numerical differences</h3>
              <p>Not a model accuracy or latency benchmark</p>
            </div>
            <Activity size={18} className="muted-icon" />
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Tensor</th>
                  <th>Shape</th>
                  <th>Max |Δ|</th>
                  <th>Mean |Δ|</th>
                  <th>Samples</th>
                </tr>
              </thead>
              <tbody>
                {numeric.map((n, i) => (
                  <tr key={n.name ?? i}>
                    <td className="mono" title={n.name}>
                      {n.name ?? "—"}
                    </td>
                    <td>{shapeText(n.shape)}</td>
                    <td className="mono">{scientific(n.max_abs)}</td>
                    <td className="mono">{scientific(n.mean_abs)}</td>
                    <td>{fmt(n.samples)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {pair && Array.isArray(r.common) && !!r.common.length && <TensorDeltaInspector key={pair.baseId+":"+pair.otherId} pair={pair} names={[...new Set<string>([...changed.filter(n=>typeof n==="string" && commonNames.has(n)),...r.common])]} />}
      {arrayOf(r.warnings).length > 0 && (
        <div className="callout warning">
          <CircleAlert size={17} />
          <div>
            {arrayOf(r.warnings).map((w, i) => (
              <p key={i}>{printValue(w)}</p>
            ))}
          </div>
        </div>
      )}
      <details className="details standalone">
        <summary>Full comparison JSON</summary>
        <JsonView value={r} caption="Comparison response" />
      </details>
    </>
  );
}
function ComparePage({
  models,
  activeId,
  onResult,
}: {
  models: Model[];
  activeId: string;
  onResult: (r: Dict, p: { baseId: string; otherId: string }) => void;
}) {
  const [result, setResult] = useState<Dict | null>(null);
  const [pair, setPair] = useState<{ baseId: string; otherId: string } | null>(
    null,
  );
  return (
    <>
      <SectionTitle
        eyebrow="CHECKPOINT DIFFERENCE ENGINE"
        title="Compare checkpoints"
        desc="Quantify what changed across source and derivative models, including parameter counts and sampled numerical differences."
      />
      <CompareForm
        models={models}
        activeId={activeId}
        onResult={(r, p) => {
          setResult(r);
          setPair(p);
          onResult(r, p);
        }}
      />
      {result ? (
        <ComparisonResults r={result} models={models} pair={pair} />
      ) : (
        <section className="panel">
          <Empty
            icon={GitCompareArrows}
            title="Compare two actual models"
            detail="Select checkpoints to retrieve real metadata and numerical differences. No comparison metrics are estimated or fabricated."
          />
        </section>
      )}
    </>
  );
}
function ValidationPage({
  models,
  activeId,
  result,
  pair,
  onResult,
}: {
  models: Model[];
  activeId: string;
  result: Dict | null;
  pair: { baseId: string; otherId: string } | null;
  onResult: (r: Dict, p: { baseId: string; otherId: string }) => void;
}) {
  const [caps, setCaps] = useState<Dict | null>(null);
  const [error, setError] = useState("");
  const [runtime, setRuntime] = useState<Dict | null>(null);
  const [runtimeBase, setRuntimeBase] = useState(activeId);
  const [runtimeOther, setRuntimeOther] = useState("");
  const [runtimeMode,setRuntimeMode]=useState<"auto"|"graph">("auto");
  const [tokenInput, setTokenInput] = useState("");
  const [runtimeBusy, setRuntimeBusy] = useState(false);
  useEffect(() => {
    void request("/api/capabilities")
      .then(setCaps)
      .catch((e) => setError(textError(e)));
  }, []);
  const graphRuntimeAvailable=!!caps?.graph_runtime?.runtime_available;
  const runtimeEndpoint = runtimeMode==="graph" ? (graphRuntimeAvailable && runtimeOther ? endpoint(runtimeOther,"/validate-graph") : null) : caps?.runtime?.runtime_available ? "/api/validate" : null;
  const runRuntime = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!runtimeEndpoint) return;
    setRuntimeBusy(true);
    setRuntime(null);
    setError("");
    try {
      const token_ids = tokenInput.trim() ? JSON.parse(tokenInput) : undefined;
      let value = await request(runtimeEndpoint, "POST", {
        ...(runtimeMode==="auto"?{base_id:runtimeBase,other_id:runtimeOther}:{}),
        token_ids,
        dtype: "float32",
        device: "cpu",
        background: true,
      });
      if (value.job_id) {
        const jobId = value.job_id;
        setRuntime(value);
        for (;;) {
          await new Promise((r) => setTimeout(r, 800));
          const progress = await request("/api/jobs/" + jobId);
          setRuntime(progress);
          if (progress.status === "complete") {
            value = progress.result;
            break;
          }
          if (["failed", "cancelled"].includes(progress.status))
            throw new Error(progress.error ?? progress.status);
        }
      }
      setRuntime(value);
    } catch (e) {
      setError(textError(e));
    } finally {
      setRuntimeBusy(false);
    }
  };
  return (
    <>
      <SectionTitle
        eyebrow="MEASURED · NOT ESTIMATED"
        title="Validation lab"
        desc="Test checkpoint-level consistency before claiming a modified model is ready for inference."
      />
      <div className="callout info">
        <Microscope size={18} />
        <div>
          <strong>Validation scope</strong>
          <p>
            Tensor comparison is not a full forward pass. Results below describe
            actual sampled tensor differences; logits, generation, latency and
            task quality require a verified executable model runtime.
          </p>
        </div>
      </div>
      <InlineError message={error} />
      <CompareForm
        models={models}
        activeId={activeId}
        currentPair={pair}
        onResult={onResult}
        buttonLabel="Validate checkpoints"
      />
      {result ? (
        <>
          <div className="validation-status">
            <div className="validation-icon">
              <Check size={20} />
            </div>
            <div>
              <h3>Checkpoint comparison completed</h3>
              <p>Non-inference validation · numerical/structural report</p>
            </div>
            <Chip tone="green">Measured result</Chip>
          </div>
          <ComparisonResults r={result} models={models} pair={pair} />
        </>
      ) : (
        <section className="panel">
          <Empty
            icon={Activity}
            title="No validation run yet"
            detail="Choose two checkpoints and execute a comparison. The reported deltas come directly from the local backend."
          />
        </section>
      )}
      <section className="panel">
        <div className="panel-head">
          <div>
            <h3>Native runtime validation</h3>
            <p>Baseline parity or derivative graph execution and cache consistency</p>
          </div>
          <Chip tone={caps?.runtime?.runtime_available || graphRuntimeAvailable ? "green" : "amber"}>
            {caps?.runtime?.runtime_available || graphRuntimeAvailable ? "Runtime dependencies available" : "Requires runtime adapter"}
          </Chip>
        </div>
        <div className="panel-body">
          <div className="segmented compact runtime-mode" role="group" aria-label="Runtime validation mode">
            <button type="button" aria-pressed={runtimeMode==="auto"} className={runtimeMode==="auto"?"active":""} disabled={runtimeBusy} onClick={()=>{setRuntimeMode("auto");setRuntime(null);}}>Automatic / baseline pair</button>
            <button type="button" aria-pressed={runtimeMode==="graph"} className={runtimeMode==="graph"?"active":""} disabled={runtimeBusy} onClick={()=>{setRuntimeMode("graph");setRuntime(null);}}>Derivative graph execution</button>
          </div>
          {runtimeMode==="graph" && <div className="callout info"><GitBranch size={17}/><div><strong>Graph execution and cache consistency</strong><p>Tests fresh-prefix decoding against cached decoding within a registered structural derivative. Original-logit parity is not expected. Supported families: {arrayOf(caps?.graph_runtime?.supported_model_types).join(", ")||"not reported"}.</p></div></div>}
          {(runtimeMode==="auto" ? caps?.runtime?.runtime_available : graphRuntimeAvailable) ? (
            <form onSubmit={runRuntime}>
              <div className="field-grid">
                {runtimeMode==="auto" && <ModelSelect
                  models={models}
                  id={runtimeBase}
                  onChange={setRuntimeBase}
                  label="Baseline model"
                />}
                <ModelSelect
                  models={runtimeMode==="graph"?models.filter(m=>m.parent_id):models}
                  id={runtimeOther}
                  onChange={setRuntimeOther}
                  label={runtimeMode==="graph"?"Registered derivative":"Candidate model"}
                />
              </div>
              <label className="field">
                <span>Optional token ID batches (JSON)</span>
                <textarea
                  className="mono"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                  placeholder="[[1, 4, 8, 2]]"
                />
                <small>
                  Leave empty for built-in deterministic probes. This executes
                  on CPU with FP32.
                </small>
              </label>
              <button
                className="button primary"
                disabled={
                  !runtimeEndpoint || !runtimeOther || runtimeBusy ||
                  (runtimeMode==="auto" && (!runtimeBase || runtimeBase === runtimeOther)) ||
                  (runtimeMode==="graph" && !models.some(m=>m.id===runtimeOther&&m.parent_id))
                }
              >
                {runtimeBusy ? (
                  <LoaderCircle size={15} className="spin" />
                ) : (
                  <Zap size={15} />
                )}{" "}
                {runtimeMode==="graph"?"Validate derivative graph":"Execute runtime validation"}
              </button>
            </form>
          ) : (
            <p className="muted">
              Runtime validation requires an explicit model adapter and
              supported inference backend. No logits or benchmark values have
              been measured in this interface.
            </p>
          )}
          {runtime && (
            <>
              {runtimeBusy && runtime.id && runtime.status && (
                <div className="job-card">
                  <div>
                    <strong>{runtime.phase ?? runtime.status}</strong>
                    <span>{FmtProgress(runtime.progress)}</span>
                  </div>
                  <div className="progress-track">
                    <i style={{ width: FmtProgress(runtime.progress) }} />
                  </div>
                  <button
                    className="button ghost small"
                    onClick={() =>
                      request(
                        "/api/jobs/" + runtime.id + "/cancel",
                        "POST",
                        {},
                      ).catch((e) => setError(textError(e)))
                    }
                  >
                    Cancel after current safe operation
                  </button>
                </div>
              )}
              {runtime.validation_kind && <div className="callout info"><Activity size={18}/><div><strong>{runtime.validation_kind==="graph_execution_cache_consistency"?"Derivative graph execution/cache consistency":"Baseline logit parity"}</strong><p>{runtime.parity_with_original==="not_expected"?"Original-logit parity is not expected. Checks apply to the derivative's own decoding.":runtime.validation_kind==="baseline_logit_parity"?"Measured comparison with baseline output under selected probes.":""}</p>{typeof runtime.passed==="boolean"&&<Chip tone={runtime.passed?"green":"amber"}>{runtime.passed?"Probe passed":"Probe failed"}</Chip>}{typeof runtime.check_count==="number"&&<p>{runtime.check_count} checks · max |Δ| {scientific(runtime.max_abs)}</p>}</div></div>}
              <JsonView value={runtime} caption="Runtime validation response" />
            </>
          )}
        </div>
      </section>
    </>
  );
}
function HistoryPage({
  model,
  onNavigate,
}: {
  model: Model;
  onNavigate: (p: Page) => void;
}) {
  const [data, setData] = useState<Dict | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let live = true;
    setLoading(true);
    setData(null);
    setError("");
    void request(endpoint(model.id, "/history"))
      .then((r) => {
        if (live) setData(r);
      })
      .catch((e) => {
        if (live) setError(textError(e));
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [model.id]);
  const history = arrayOf(data?.history);
  const manifest = data?.manifest;
  return (
    <>
      <SectionTitle
        eyebrow="REPRODUCIBLE TRANSFORMATIONS"
        title="Version history"
        desc="Inspect the saved manifest and lineage of each checkpoint."
        actions={
          <a className="button primary" href={endpoint(model.id, "/download")}>
            <Download size={16} /> Download checkpoint
          </a>
        }
      />
      <section className="panel">
        <div className="panel-head">
          <div>
            <h3>{modelName(model)}</h3>
            <p>Current checkpoint · {compact(model.parameters)} parameters</p>
          </div>
          <Chip tone="blue">{model.format}</Chip>
        </div>
        <div className="panel-body">
          <InlineError message={error} />
          {loading ? (
            <Busy label="Loading model history" />
          ) : data ? (
            <>
              {history.length ? (
                <div className="history-list">
                  {history.map((entry, i) => (
                    <div key={entry.id ?? i} className="history-entry">
                      <span className="history-marker">
                        <GitBranch size={17} />
                      </span>
                      <div>
                        <h4>
                          {entry.name ??
                            entry.operation ??
                            entry.action ??
                            entry.id ??
                            "Checkpoint"}
                        </h4>
                        <p className="muted">
                          {entry.created_at ??
                            entry.timestamp ??
                            entry.format ??
                            "Revision record"}{" "}
                          {entry.parameters != null
                            ? " · " + compact(entry.parameters) + " params"
                            : ""}
                        </p>
                        {entry.id && (
                          <span className="mono muted small-text">
                            {entry.id}
                          </span>
                        )}
                      </div>
                      <Chip>{entry.status ?? "Saved"}</Chip>
                    </div>
                  ))}
                </div>
              ) : (
                <Empty
                  icon={History}
                  title="No derived history"
                  detail="The original model has no recorded transformation lineage. Create a derivative in Model Surgery."
                >
                  <button
                    className="button secondary"
                    onClick={() => onNavigate("surgery")}
                  >
                    <GitBranch size={15} /> Open surgery
                  </button>
                </Empty>
              )}
              {data.text_export && <section className="visual-card"><h4>Verified text-only projection report</h4><p className="muted small-text">Serialized retained-weight verification; vision and MTP removed. Native parity is separate.</p><JsonView value={data.text_export} caption="Text-only export report"/></section>}
              {manifest && (
                <JsonView
                  value={manifest}
                  caption="Reproducible operation manifest"
                />
              )}
            </>
          ) : null}
        </div>
      </section>
    </>
  );
}
const API_ROUTES = [
  ["GET", "/api/health", "Check the local backend."],
  ["GET", "/api/models", "List imported models."],
  ["POST", "/api/models/import", "Import a local checkpoint path."],
  ["POST", "/api/models/upload", "Upload model files (multipart files)."],
  ["POST", "/api/models/demo", "Generate a deterministic tiny demo."],
  ["GET", "/api/models/{id}", "Read actual model metadata and architecture."],
  [
    "GET",
    "/api/models/{id}/tensor?name=…&offset=0&limit=256",
    "Read a bounded actual tensor sample.",
  ],
  ["POST", "/api/models/{id}/plan", "Validate a transformation transaction."],
  [
    "POST",
    "/api/models/{id}/apply",
    "Export a new checkpoint, never replacing original.",
  ],
  ["POST", "/api/compare", "Compare two imported checkpoints."],
  ["GET", "/api/models/{id}/history", "Read checkpoint lineage."],
  ["GET", "/api/models/{id}/download", "Download model derivative."],
  ["GET", "/api/capabilities", "Discover real supported features."],
  ["GET", "/api/research", "Read whitelisted repository aggregate research reports."],
  ["POST", "/api/models/{id}/activation-modules", "Discover native module paths through a supported runtime."],
  ["POST", "/api/models/{id}/activations", "Probe bounded activations and optional transient channel ablation."],
  ["POST", "/api/models/{id}/text-only/plan", "Preview supported Qwen3.5 conditional to text-only projection."],
  ["POST", "/api/models/{id}/text-only/export", "Export an explicit separate standalone text-only derivative."],
  ["GET", "/api/models/{id}/tensor/diagnostics", "Bounded deterministic rank-2 matrix sample diagnostics."],
  [
    "POST",
    "/api/models/hf-import",
    "Import an exact pinned Hugging Face revision.",
  ],
  ["POST", "/api/validate", "Native baseline parity or graph execution/cache probe."],
  ["POST", "/api/models/{id}/validate-graph", "Validate a supported structural derivative against its own fresh-prefix decoding."],
  [
    "POST",
    "/api/models/{id}/runtime",
    "Load supported model on explicit request.",
  ],
  ["GET", "/api/jobs/{id}", "Inspect cancellable background jobs."],
  ["POST", "/api/jobs/{id}/cancel", "Request cancellation before commit."],
];
type EvidenceSeries={label:string;metric?:Dict;count?:Dict;total?:Dict;description?:string};
function EvidenceBarPair({title,series,percent=false}:{title:string;series:EvidenceSeries[];percent?:boolean}){
  const valid=series.map(s=>s.metric?.value).filter((v):v is number=>typeof v==="number"&&Number.isFinite(v)&&v>=0);
  const max=percent?100:Math.max(0,...valid);
  return <div className="evidence-pair"><h4>{title}</h4>{series.map((s,i)=>{
    const v=s.metric?.value;
    const present=typeof v==="number"&&Number.isFinite(v)&&v>=0;
    const count=typeof s.count?.value==="number"?fmt(s.count.value):null;
    const denominator=typeof s.total?.value==="number"?fmt(s.total.value):null;
    const value=present?fmt(v,percent?2:s.metric?.unit==="ms"?2:0)+(s.metric?.unit?" "+s.metric.unit:""):"Not measured";
    return <div className="evidence-row" key={s.label}><div className="evidence-row-label"><span>{s.label}</span><strong>{value}{count!==null&&<small> ({count}{denominator!==null?" / "+denominator:""})</small>}</strong></div><div className="evidence-track" aria-hidden="true">{present&&<i className={i?"evidence-secondary":""} style={{width:(max>0?Math.min(100,100*v/max):0)+"%"}}/>}</div>{s.description&&<small className="muted">{s.description}</small>}</div>;
  })}</div>;
}
function DecisionEvidence({reports}:{reports:Dict[]}){
  const find=(id:string)=>reports.find(r=>r.id===id && r.status!=="target_unmeasured");
  const paired=find("paired_reflex"), v2=find("reflex_v2"), int8=find("native_int8"), textOnly=find("text_only_export");
  const metric=(report:Dict|undefined,label:string):Dict|undefined=>arrayOf(report?.metrics).find(m=>m.label===label);
  const s=(report:Dict|undefined,label:string,key:string,count?:string,total?:string):EvidenceSeries=>({label,metric:metric(report,key),count:count?metric(report,count):undefined,total:total?metric(report,total):undefined});
  const gate=metric(int8,"INT8 cache gate passed")??metric(int8,"Cache consistency passed")??metric(int8,"Cache gate");
  const cacheDense=metric(int8,"Dense own cache vs fresh mean relative L2");
  const cacheInt8=metric(int8,"INT8 own cache vs fresh mean relative L2");
  const falseProposals=(label:string,prefix:string):EvidenceSeries=>{
    const total=metric(paired,"Non-tool cases"),avoided=metric(paired,prefix+" avoided false TOOL count");
    const denominator=total?.value,count=avoided?.value;
    if(typeof denominator==="number"&&denominator>0&&typeof count==="number"&&count>=0&&count<=denominator){
      const observed=denominator-count;
      return {label,metric:{value:observed/denominator*100,unit:"%"},count:{value:observed},total};
    }
    return s(paired,label,prefix+" false TOOL proposal rate",prefix+" false TOOL proposals","Non-tool cases");
  };
  return <section className="panel decision-evidence" aria-label="Decision evidence comparison">
    <div className="panel-head"><div><h3>Decision evidence</h3><p>Curated actual report values · separate evaluations</p></div><Chip tone="blue">Stored measurements</Chip></div>
    <div className="panel-body evidence-grid">
      <article className="evidence-card">
        <header><h3>Dense vs Reflex</h3><p>{paired?.provenance??"Paired decision test not measured."}</p></header>
        <EvidenceBarPair title="Decision accuracy · higher is better" percent series={[s(paired,"Dense generation","Dense decision accuracy","Dense decision correct","Decision cases"),s(paired,"Reflex prefix head","Reflex decision accuracy","Reflex decision correct","Decision cases")]}/>
        <EvidenceBarPair title="Non-tool false proposals · lower is better" percent series={[falseProposals("Dense generation","Dense"),falseProposals("Reflex prefix head","Reflex")]}/>
        <p className="muted small-text">False proposals = reported non-tool cases minus reported avoided proposals.</p>
        <p className="evidence-note">Same paired synthetic test; Reflex measures decision intent only, not exact tool arguments or authorization. No real actions executed.</p>
      </article>
      <article className="evidence-card">
        <header><h3>Independent V2 · original vs expanded</h3><p>{v2?.provenance??"Independent V2 study not measured."}</p></header>
        <EvidenceBarPair title="Gold TOOL recall · higher is better" percent series={[s(v2,"Original training","Original training TOOL recall","Original training correct TOOL decisions","Independent gold TOOL"),s(v2,"Expanded training","Expanded training TOOL recall","Expanded training correct TOOL decisions","Independent gold TOOL")]}/>
        <EvidenceBarPair title="Non-tool false proposals · lower is better" percent series={[s(v2,"Original training","Original training false positive TOOL rate","Original training non-tool false positives","Independent non-TOOL"),s(v2,"Expanded training","Expanded training false positive TOOL rate","Expanded training non-tool false positives","Independent non-TOOL")]}/>
        <p className="evidence-note">Independent synthetic holdout, not the paired 98 test. Recall and false proposals must be weighed together; raw decision proposals are not authorized actions.</p>
      </article>
      {int8&&arrayOf(int8.metrics).some(m=>/prefill|decode/.test(String(m.label))&&typeof m.value==="number")&&<article className="evidence-card">
        <header><h3>Native CPU INT8 vs dense</h3><p>{int8.provenance}</p></header>
        {gate&&typeof gate.value==="boolean"?<div className={"evidence-gate "+(gate.value?"passed":"failed")} role="status">{gate.value?<Check size={15}/>:<CircleAlert size={15}/>} {gate.value?"Cache consistency gate passed":"Cache consistency gate FAILED — not validated for deployment"}</div>:<div className="evidence-gate" role="status">Cache consistency not validated; no successful gate reported.</div>}
        <EvidenceBarPair title="Prefill p50 · lower latency is better" series={[s(int8,"Dense","Dense prefill p50"),s(int8,"INT8","INT8 prefill p50")]}/>
        <EvidenceBarPair title="Cached decode p50 · lower latency is better" series={[s(int8,"Dense","Dense decode p50"),s(int8,"INT8","INT8 decode p50")]}/>
        {(cacheDense||cacheInt8)&&<p className="evidence-note">Measured cache-vs-fresh relative L2: dense {scientific(cacheDense?.value)}; INT8 {scientific(cacheInt8?.value)}. Lower latency is not proof of cache consistency, generation quality, GPU speed or deployable quantized weights.</p>}
        {!cacheDense&&!cacheInt8&&<p className="evidence-note">CPU diagnostic workload only; lower latency is not proof of cache consistency, generation quality, GPU speed or deployable quantized weights.</p>}
      </article>}
      <article className="evidence-card">
        <header><h3>Text-only checkpoint · stored counts</h3><p>{textOnly?.provenance??"Text-only export measurements not available."}</p></header>
        <EvidenceBarPair title="Stored parameters · not active parameters" series={[s(textOnly,"Original","Source stored parameters"),s(textOnly,"Text-only derivative","Text-only stored parameters")]}/>
        <EvidenceBarPair title="Serialized tensor inventory" series={[s(textOnly,"Original","Source tensors"),s(textOnly,"Text-only derivative","Text-only tensors")]}/>
        <p className="evidence-note">Vision and MTP intentionally removed. Serialized payload identity and native parity are separate measurements.</p>
      </article>
    </div>
  </section>;
}
function ResearchPage(){
  const [data,setData]=useState<Dict[]>([]);
  const [busy,setBusy]=useState(true);
  const [error,setError]=useState("");
  const [query,setQuery]=useState("");
  const [filter,setFilter]=useState("all");
  const [stamp,setStamp]=useState("");
  const refresh=async()=>{
    setBusy(true);setError("");
    try {
      const response=await request("/api/research");
      if(!Array.isArray(response?.reports))throw new Error("Research report manifest is unavailable.");
      setData(response.reports);setStamp(new Date().toLocaleTimeString());
    }catch(e){setError(textError(e));setData([]);}
    finally{setBusy(false);}
  };
  useEffect(()=>{void refresh();},[]);
  const matches=data.filter(r=>(filter==="all"||r.status===filter)&&[r.title,r.scope,r.provenance,r.source,...arrayOf(r.metrics).map(m=>m.label)].some(v=>printValue(v).toLowerCase().includes(query.toLowerCase())));
  const statusLabel=(s:string)=>s==="measured"?"Measured":s==="synthetic"?"Synthetic / simulated":s==="target_unmeasured"?"Target · not measured":"Status not reported";
  const statusTone=(s:string):"amber"|"green"|"blue"=>s==="measured"?"green":s==="synthetic"?"blue":"amber";
  const metricValue=(m:Dict)=>typeof m.value==="number"?(m.value!==0&&Math.abs(m.value)<.001?scientific(m.value):fmt(m.value,4)):typeof m.value==="boolean"?(m.value?"Yes":"No"):m.value===null?"Not reported":String(m.value??"Not reported");
  return <>
    <SectionTitle eyebrow="EVIDENCE LAB" title="Research & benchmarks" desc="Compare measured engineering evidence, synthetic experiments and unmeasured targets from whitelisted repository reports." actions={<button className="button secondary" onClick={()=>void refresh()} disabled={busy}>{busy?<LoaderCircle size={16} className="spin"/>:<Activity size={16}/>} Refresh reports</button>}/>
    <div className="metrics">
      <Metric label="Repository reports" value={busy?"—":fmt(data.length)} icon={Database}/>
      <Metric label="Measured" value={busy?"—":fmt(data.filter(r=>r.status==="measured").length)} icon={Activity}/>
      <Metric label="Synthetic / simulated" value={busy?"—":fmt(data.filter(r=>r.status==="synthetic").length)} icon={Microscope}/>
      <Metric label="Unmeasured targets" value={busy?"—":fmt(data.filter(r=>r.status==="target_unmeasured").length)} icon={Settings2}/>
    </div>
    <div className="callout info"><CircleAlert size={17}/><div><strong>Evidence boundaries</strong><p>These results are stored aggregate experiment reports, not a new benchmark run. Compare only like-for-like metrics within the stated scope, hardware and workload. A synthetic experiment or unmeasured target is not evidence of production performance.</p></div></div>
    <InlineError message={error}/>
    {!busy && data.length>0 && <DecisionEvidence reports={data}/>}
    <section className="panel"><div className="panel-body research-filter">
      <label className="field"><span>Find a research report</span><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="V2, compact, quantization, voice..."/></label>
      <label className="field"><span>Evidence status</span><select value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All reports</option><option value="measured">Measured</option><option value="synthetic">Synthetic / simulated</option><option value="target_unmeasured">Target · not measured</option></select></label>
      <p className="muted small-text" role="status">{stamp?"Last retrieved "+stamp:"No reports loaded"} · {matches.length} shown</p>
    </div></section>
    {busy?<Busy label="Reading research reports"/>:matches.length? <div className="research-grid">{matches.map((r,i)=><section className="panel research-card" key={r.id??i}>
      <div className="panel-head"><div><h3>{printValue(r.title)}</h3><p>{printValue(r.scope)}</p></div><Chip tone={statusTone(r.status)}>{statusLabel(r.status)}</Chip></div>
      <div className="panel-body">
        <div className="research-provenance"><span className="small-heading">PROVENANCE</span><p>{printValue(r.provenance)}</p><code>{printValue(r.source)}</code>{r.sha256&&<code>SHA-256: {r.sha256}</code>}</div>
        {arrayOf(r.metrics).length ? <table className="research-metrics"><thead><tr><th scope="col">Metric / variant</th><th scope="col">Reported value</th></tr></thead><tbody>{arrayOf(r.metrics).map((m,j)=><tr key={j}><td>{printValue(m.label)}</td><td className="mono">{metricValue(m)}{m.value!==null && m.unit?<small> {m.unit}</small>:null}</td></tr>)}</tbody></table>:<div className="visual-empty">{r.status==="target_unmeasured"?"Not measured; no results claimed.":"No aggregate measurements available."}</div>}
        {!!arrayOf(r.limitations).length&&<details className="details"><summary>Limitations</summary><ul>{arrayOf(r.limitations).map((l,k)=><li key={k}>{printValue(l)}</li>)}</ul></details>}
      </div>
    </section>)}</div>:<section className="panel"><Empty icon={Microscope} title={error?"Research reports unavailable":"No matching reports"} detail={error?"The local API did not return a report manifest. No results are shown.":"Change the search or evidence filter."}/></section>}
  </>;
}
function ApiPage() {
  const [data, setData] = useState<Dict | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [example, setExample] = useState<"curl" | "python">("curl");
  const refresh = async () => {
    setLoading(true);
    setError("");
    try {
      setData(await request("/api/capabilities"));
    } catch (e) {
      setError(textError(e));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => {
    void refresh();
  }, []);
  const commands =
    example === "curl"
      ? `# Check the local API\ncurl http://127.0.0.1:8765/api/health\n\n# Create a real tiny checkpoint\ncurl -X POST http://127.0.0.1:8765/api/models/demo \\\n  -H 'Content-Type: application/json' -d '{}'\n\n# Inspect the imported model using its returned id\ncurl http://127.0.0.1:8765/api/models/MODEL_ID`
      : `import requests\n\nbase = 'http://127.0.0.1:8765'\nmodel = requests.post(base + '/api/models/demo', json={}).json()\nmodel_id = model['id']\nmetadata = requests.get(f'{base}/api/models/{model_id}').json()\nprint(metadata['parameters'])`;
  return (
    <>
      <SectionTitle
        eyebrow="PROGRAMMATIC CONTROL"
        title="Agent API"
        desc="Connect an AI agent or CLI to the same local model-engineering service."
        actions={
          <a
            className="button secondary"
            href="/docs"
            target="_blank"
            rel="noreferrer"
          >
            <FileCode2 size={15} /> OpenAPI docs <ArrowUpRight size={13} />
          </a>
        }
      />
      <div className="callout info">
        <Terminal size={17} />
        <div>
          <strong>Local-first controls</strong>
          <p>
            The service reads checkpoint files only through explicit imports and
            outputs separate derivatives. Do not expose the local API to
            untrusted networks.
          </p>
        </div>
      </div>
      <div className="content-grid api-grid">
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Quick integration</h3>
              <p>Execute a genuine API request</p>
            </div>
            <div className="segmented compact">
              <button
                className={example === "curl" ? "active" : ""}
                onClick={() => setExample("curl")}
              >
                curl
              </button>
              <button
                className={example === "python" ? "active" : ""}
                onClick={() => setExample("python")}
              >
                Python
              </button>
            </div>
          </div>
          <div className="panel-body">
            <JsonView value={commands} caption="Example requests" />
            <p className="muted small-text">
              Adjust the host/port if you launch the API with a custom port.
              Inspect the live OpenAPI definition for full request and response
              schemas.
            </p>
          </div>
        </section>
        <section className="panel">
          <div className="panel-head">
            <div>
              <h3>Live API capabilities</h3>
              <p>Reported directly by your backend</p>
            </div>
            <button
              className="button secondary small"
              onClick={refresh}
              disabled={loading}
            >
              {loading ? (
                <LoaderCircle className="spin" size={15} />
              ) : (
                <Zap size={15} />
              )}{" "}
              Refresh
            </button>
          </div>
          <div className="panel-body">
            <InlineError message={error} />
            {loading ? (
              <Busy label="Querying capabilities" />
            ) : data ? (
              <JsonView value={data} caption="Capability manifest" />
            ) : (
              <p className="muted">
                Backend capability manifest not available.
              </p>
            )}
          </div>
        </section>
      </div>
      <section className="panel">
        <div className="panel-head">
          <div>
            <h3>Endpoint reference</h3>
            <p>Core local agent operations</p>
          </div>
          <Braces size={17} className="muted-icon" />
        </div>
        <div className="table-scroll">
          <table className="api-table">
            <thead>
              <tr>
                <th>Method</th>
                <th>Endpoint</th>
                <th>Purpose</th>
              </tr>
            </thead>
            <tbody>
              {API_ROUTES.map(([m, p, d]) => (
                <tr key={p}>
                  <td>
                    <Chip tone={m === "GET" ? "green" : "blue"}>{m}</Chip>
                  </td>
                  <td className="mono">{p}</td>
                  <td>{d}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
