import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, Bell, Box, Database, FileText, Gauge, LayoutDashboard, RefreshCw, Settings, Wand2 } from "lucide-react";
import { Bar, BarChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend } from "recharts";
import "./index.css";

const BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:5000/api";
async function api(path: string, body?: any, method?: string) {
  const form = body instanceof FormData;
  const r = await fetch(BASE + path, {
    method: method || (body ? "POST" : "GET"),
    headers: { Authorization: `Bearer ${localStorage.token || ""}`, ...(body && !form && { "Content-Type": "application/json" }) },
    body: form ? body : body && JSON.stringify(body),
  });
  if (r.status === 401 && !path.startsWith("/auth")) { localStorage.removeItem("token"); location.reload(); }
  const json = r.headers.get("content-type")?.includes("application/json");
  if (!r.ok) throw new Error(json ? (await r.json()).error : r.statusText);
  return json ? r.json() : r.blob();
}
function save(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
}
const fields = (e: any) => { e.preventDefault(); return Object.fromEntries(new FormData(e.target)) as any; };
const num = (v: any) => (typeof v === "number" ? v.toFixed(3) : v ?? "–");

const Table = ({ head, rows }) => rows.length ? (
  <div className="panel"><table className="text-sm w-full"><thead className="text-slate-400"><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i} className="border-t border-slate-800">{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody></table></div>
) : <p className="text-slate-400">Nothing here yet.</p>;
const Pick = ({ name, items, label }) => (
  <select name={name} required aria-label={label}><option value="">{label}</option>{items.map((x) => <option key={x.id} value={x.id}>{x.name} (#{x.id})</option>)}</select>
);

const PAGES = { Dashboard: LayoutDashboard, Datasets: Database, Models: Box, Drift: Activity, Performance: Gauge, Predict: Wand2, Alerts: Bell, Retraining: RefreshCw, Reports: FileText, Settings };

function App() {
  const [authed, setAuthed] = useState(!!localStorage.token);
  const [page, setPage] = useState(location.hash.slice(1) || "Dashboard");
  const [d, setD] = useState<any>(null);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const [out, setOut] = useState<any>(null);
  const [mid, setMid] = useState(0);
  const [filter, setFilter] = useState("false");

  async function load() {
    const [dash, models, datasets, alerts, settings] = await Promise.all(
      ["/dashboard", "/models", "/datasets", "/alerts", "/settings"].map((p) => api(p)));
    setD({ dash, models, datasets, alerts, settings });
  }
  async function act(fn: () => Promise<any>) {
    setBusy(true); setMsg("");
    try { await fn(); await load(); } catch (e: any) { setMsg(e.message); }
    setBusy(false);
  }
  useEffect(() => { if (authed) act(async () => {}); }, [authed]);

  if (!authed) return (
    <form className="panel max-w-sm mx-auto mt-24 grid gap-3" onSubmit={async (e) => {
      const mode = (e.nativeEvent as any).submitter.value; const f = fields(e);
      try { localStorage.token = (await api(`/auth/${mode}`, f)).token; setMsg(""); setAuthed(true); } catch (x: any) { setMsg(x.message); }
    }}>
      <h1 className="text-2xl font-semibold">DriftWatch</h1>
      <input name="email" type="email" placeholder="Email" required />
      <input name="password" type="password" placeholder="Password (8+ characters)" required />
      <button className="btn" value="login">Log in</button>
      <button value="register" className="text-blue-300">Create account</button>
      <p role="alert" className="text-red-300">{msg}</p>
    </form>
  );
  if (!d) return <p className="p-8">{msg || "Loading…"}</p>;

  const { dash, models, datasets, alerts, settings } = d;
  const model = models.find((m) => m.id === mid) || models[0];
  const version = model?.versions.find((v) => v.id === model.active_version_id);
  const runs = dash.runs, last = runs.at(-1);
  const Button = ({ children }) => <button className="btn" disabled={busy}>{children}</button>;
  const modelSelect = <select value={model?.id || ""} aria-label="Model" onChange={(e) => { setMid(+e.target.value); setOut(null); }}>{models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select>;

  const drift = last && (
    <div className="panel"><h3 className="mb-2">Feature drift (PSI), run #{last.id}. Dashed line is 0.1.</h3>
      <ResponsiveContainer height={240}><BarChart data={last.drift}><XAxis dataKey="feature" stroke="#8ea0c4" /><YAxis stroke="#8ea0c4" /><Tooltip contentStyle={{ background: "#0a1224" }} /><ReferenceLine y={0.1} stroke="#ffb454" strokeDasharray="4" /><Bar dataKey="psi" fill="#4c7dff" /></BarChart></ResponsiveContainer>
      <p className="text-sm text-slate-400">Drift means inputs changed. It does not by itself mean accuracy fell.</p></div>);
  const trend = (
    <div className="panel"><h3 className="mb-2">Performance by run (labelled data only)</h3>
      <ResponsiveContainer height={240}><LineChart data={runs.map((r) => ({ run: r.id, drift_share: r.drift_share, ...r.performance }))}><XAxis dataKey="run" stroke="#8ea0c4" /><YAxis domain={[0, 1]} stroke="#8ea0c4" /><Tooltip contentStyle={{ background: "#0a1224" }} /><Legend />
        {[["accuracy", "#4c7dff"], ["f1", "#39d0b4"], ["roc_auc", "#c792ff"], ["drift_share", "#ffb454"]].map(([k, c]) => <Line key={k} dataKey={k} stroke={c} />)}</LineChart></ResponsiveContainer></div>);

  const views: Record<string, () => any> = {
    Dashboard: () => <>
      <div className="grid grid-cols-3 gap-3">{[["Models", dash.models], ["Datasets", dash.datasets], ["Open alerts", dash.open_alerts]].map(([k, v]) => <div key={k} className="panel"><div className="text-3xl">{v}</div>{k}</div>)}</div>
      {drift}{trend}
      <Table head={["Recent activity", "Time"]} rows={dash.activity.map((a) => [a.action, new Date(a.created_at).toLocaleString()])} /></>,
    Datasets: () => <>
      <form className="flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.target as any); act(() => api("/datasets", f)); }}>
        <input type="file" name="file" accept=".csv" required /><select name="kind"><option>reference</option><option>current</option></select><Button>Upload CSV</Button></form>
      <div className="flex gap-2 flex-wrap">{["reference", "current"].map((k) => <button key={k} className="btn" disabled={busy} onClick={() => { const f = new FormData(); f.set("demo", k); f.set("kind", k); act(() => api("/datasets", f)); }}>Add synthetic {k} data</button>)}</div>
      <Table head={["ID", "Name", "Kind", "Rows"]} rows={datasets.map((x) => [x.id, x.name, x.kind, x.rows])} /></>,
    Models: () => <>
      <form className="flex flex-wrap gap-2" onSubmit={(e) => { const f = fields(e); act(() => api("/models", { ...f, dataset_id: +f.dataset_id })); }}>
        <input name="name" placeholder="Model name" required /><input name="target" defaultValue="approved" aria-label="Target column" /><Pick name="dataset_id" items={datasets} label="Training data" /><Button>Train model</Button></form>
      <Table head={["Model", "Version", "Accuracy", "F1", "", ""]} rows={models.flatMap((m) => m.versions.map((v) => [m.name, v.version, num(v.metrics.accuracy), num(v.metrics.f1),
        v.id === m.active_version_id ? "Active" : <button className="text-blue-300" onClick={() => act(() => api(`/models/${m.id}/activate/${v.id}`, {}))}>Activate</button>,
        <button className="text-red-300" onClick={() => confirm(`Delete ${m.name} and all its history?`) && act(() => api(`/models/${m.id}`, null, "DELETE"))}>Delete model</button>]))} /></>,
    Drift: () => <>
      <form className="flex flex-wrap gap-2" onSubmit={(e) => { const f = fields(e); act(() => api(`/models/${model.id}/monitor`, { reference_id: +f.ref, current_id: +f.cur })); }}>
        {modelSelect}<Pick name="ref" items={datasets} label="Reference data" /><Pick name="cur" items={datasets} label="Current data" /><Button>Run monitoring</Button></form>
      {drift}{last && <Table head={["Feature", "Test", "p-value", "PSI", "Drifted"]} rows={last.drift.map((x) => [x.feature, x.test, x.p_value.toExponential(2), num(x.psi), x.drifted ? "Yes" : "No"])} />}</>,
    Performance: () => <>{trend}<Table head={["Run", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]} rows={runs.map((r) => [r.id, ...["accuracy", "precision", "recall", "f1", "roc_auc"].map((k) => num(r.performance[k]))])} /></>,
    Predict: () => !model ? <p>Train a model first.</p> : <>
      {modelSelect}
      <form key={model.id} className="flex flex-wrap gap-2" onSubmit={(e) => { const f = fields(e); for (const k in f) if (!isNaN(+f[k])) f[k] = +f[k]; act(async () => setOut(await api(`/models/${model.id}/predict`, f))); }}>
        {version.features.map((n) => <input key={n} name={n} placeholder={n} required />)}<Button>Predict</Button></form>
      {out?.probability != null && <p className="panel">Prediction: {out.prediction}. Probability of class 1: {num(out.probability)}</p>}
      <form className="flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.target as any); act(async () => save(await api(`/models/${model.id}/predict`, f), "predictions.csv")); }}>
        <input type="file" name="file" accept=".csv" required /><Button>Predict from CSV</Button></form>
      <button className="text-blue-300 justify-self-start" onClick={() => act(async () => setOut({ history: await api(`/models/${model.id}/predictions`) }))}>Show history</button>
      {out?.history && <Table head={["Inputs", "Prediction", "Probability"]} rows={out.history.map((p) => [JSON.stringify(p.inputs), p.output.prediction, num(p.output.probability)])} />}</>,
    Alerts: () => <>
      <select value={filter} aria-label="Filter" onChange={(e) => setFilter(e.target.value)}><option value="false">Open</option><option value="true">Resolved</option></select>
      <Table head={["Severity", "Message", ""]} rows={alerts.filter((a) => String(a.resolved) === filter).map((a) => [a.severity, a.message, !a.resolved && <button className="text-blue-300" onClick={() => act(() => api(`/alerts/${a.id}/resolve`, {}))}>Resolve</button>])} /></>,
    Retraining: () => !model ? <p>Train a model first.</p> : <>
      <form className="flex flex-wrap gap-2" onSubmit={(e) => { const f = fields(e); act(async () => setOut(await api(`/models/${model.id}/retrain`, { dataset_id: +f.id }))); }}>
        {modelSelect}<Pick name="id" items={datasets} label="Labelled data" /><Button>Retrain and compare</Button></form>
      {out?.comparison && <><Table head={["Metric", "Current version", "New version"]} rows={Object.keys(out.comparison.new).map((k) => [k, num(out.comparison.old[k]), num(out.comparison.new[k])])} /><p>To use the new version, activate it on the Models page.</p></>}</>,
    Reports: () => <Table head={["Run", "Drift share", "Download"]} rows={runs.map((r) => [r.id, num(r.drift_share), <div className="flex gap-3">{["pdf", "csv", "html"].map((f) => <button key={f} className="text-blue-300" onClick={() => act(async () => save(await api(`/runs/${r.id}/report.${f}`), `run-${r.id}.${f}`))}>{f === "html" ? "Evidently" : f.toUpperCase()}</button>)}</div>])} />,
    Settings: () => <>
      <p>Signed in as {settings.email}</p>
      <form className="flex flex-wrap gap-2 items-center" onSubmit={(e) => { const f = fields(e); act(() => api("/settings", { alert_share: +f.share }, "PUT")); }}>
        <label>Alert when this share of features drifts <input name="share" type="number" step="0.05" min="0.05" max="1" defaultValue={settings.alert_share} /></label><Button>Save changes</Button></form>
      <button className="btn justify-self-start" onClick={async () => { await api("/logout", {}); localStorage.removeItem("token"); location.reload(); }}>Log out</button></>,
  };

  return (
    <div className="min-h-screen md:flex">
      <nav className="md:w-52 shrink-0 border-r border-slate-800 p-3 flex md:flex-col gap-1 overflow-x-auto">
        <strong className="text-lg px-2 py-1">DriftWatch</strong>
        {Object.entries(PAGES).map(([name, Icon]) => <button key={name} onClick={() => { location.hash = name; setPage(name); setOut(null); setMsg(""); }} className={`flex items-center gap-2 px-2 py-2 rounded ${page === name ? "bg-blue-500/20 text-white" : "text-slate-400"}`}><Icon size={16} />{name}</button>)}
      </nav>
      <main className="flex-1 p-4 md:p-8 grid gap-4 content-start min-w-0">
        <h1 className="text-2xl font-semibold">{page}</h1>
        {busy && <p role="status">Working…</p>}{msg && <p role="alert" className="text-red-300">{msg}</p>}
        {(views[page] || views.Dashboard)()}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
