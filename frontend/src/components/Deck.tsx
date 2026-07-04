import { useState } from "react";
import { useDropzone } from "react-dropzone";
import { useQuery } from "@tanstack/react-query";
import { toast } from "sonner";
import { api } from "../api/client";
import type { ModelInfo } from "../api/types";
import { useStore } from "../store";
import { Panel } from "./ui/Panel";
import { Badge } from "./ui/Badge";
import { AmberButton, GhostButton } from "./ui/AmberButton";
import { bytes } from "../lib/format";

const LANGS = ["auto", "en", "fr", "de", "es", "it", "pt", "nl", "ja", "zh", "ar", "ru", "hi"];

export function Deck() {
  const { settings, setSettings, setJob, setView } = useStore();
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);

  const health = useQuery({ queryKey: ["health"], queryFn: api.health }).data;
  const models = useQuery({ queryKey: ["models"], queryFn: api.models }).data;

  const onDrop = (fs: File[]) => setFile(fs[0] ?? null);
  const { getRootProps, getInputProps, isDragActive } = useDropzone({ onDrop, multiple: false });

  const diarizeAllowed = !!health?.diarization_available;
  const canGo = !!file && !busy;

  async function go() {
    if (!file) return;
    setBusy(true);
    try {
      const eff = { ...settings, diarize: settings.diarize && diarizeAllowed };
      const id = await api.createJob(file, eff);
      setJob(id);
      setView("running");
    } catch (e) {
      toast.error(`Couldn't start: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="max-w-3xl mx-auto py-10 px-5 space-y-5">
      <header className="text-center space-y-1">
        <h1 className="font-serif text-5xl text-amber">WhisperX Studio</h1>
        <p className="text-cream-muted mono-num text-xs uppercase tracking-[0.3em]">tape in · transcribe · read out</p>
        <div className="flex justify-center gap-2 pt-1">
          <Badge tone={health?.cuda_available ? "ok" : "bad"}>{health?.device ?? "…"}</Badge>
          <Badge tone={diarizeAllowed ? "ok" : "warn"}>{diarizeAllowed ? "diarize ready" : "no HF token"}</Badge>
        </div>
      </header>

      <div {...getRootProps()} className={`panel p-10 text-center cursor-pointer border-dashed ${isDragActive ? "border-amber" : "border-rim"}`}>
        <input {...getInputProps()} />
        {file ? (
          <div>
            <div className="font-serif text-2xl text-cream">{file.name}</div>
            <div className="mono-num text-cream-muted text-sm">{bytes(file.size)}</div>
            <GhostButton className="mt-3" onClick={(e) => { e.stopPropagation(); setFile(null); }}>remove</GhostButton>
          </div>
        ) : (
          <div className="text-cream-muted">drop audio / video here, or click to browse</div>
        )}
      </div>

      <Panel title="Console">
        <div className="grid grid-cols-2 gap-4 text-sm">
          <label className="space-y-1">
            <span className="mono-num text-cream-muted text-xs uppercase tracking-wider">Model</span>
            <select className="w-full bg-raised border border-rim rounded px-2 py-2 text-cream" value={settings.model}
              onChange={(e) => setSettings({ model: e.target.value })}>
              {models?.models.map((m: ModelInfo) => (
                <option key={m.key} value={m.key}>{m.display} — {m.description}{m.downloaded ? "" : " (download)"}</option>
              ))}
            </select>
          </label>
          <label className="space-y-1">
            <span className="mono-num text-cream-muted text-xs uppercase tracking-wider">Language</span>
            <select className="w-full bg-raised border border-rim rounded px-2 py-2 text-cream" value={settings.language}
              onChange={(e) => setSettings({ language: e.target.value })}>
              {LANGS.map((l) => <option key={l} value={l}>{l === "auto" ? "auto-detect" : l}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-2 col-span-2">
            <input type="checkbox" checked={settings.diarize && diarizeAllowed} disabled={!diarizeAllowed}
              onChange={(e) => setSettings({ diarize: e.target.checked })} />
            <span className="text-cream">Speaker diarization</span>
            {!diarizeAllowed && <span className="text-cream-muted text-xs ml-2">set hf_token_read_only in backend/.env</span>}
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={settings.align} onChange={(e) => setSettings({ align: e.target.checked })} />
            <span className="text-cream">Word alignment</span>
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={settings.romaji} onChange={(e) => setSettings({ romaji: e.target.checked })} />
            <span className="text-cream">Romaji (Japanese)</span>
          </label>
          <label className="flex items-center gap-2">
            <span className="mono-num text-cream-muted text-xs">max chars/line</span>
            <input type="number" className="w-20 bg-raised border border-rim rounded px-2 py-1 text-cream" value={settings.max_chars_per_line}
              onChange={(e) => setSettings({ max_chars_per_line: Number(e.target.value) })} />
          </label>
        </div>
      </Panel>

      <div className="flex justify-end">
        <AmberButton disabled={!canGo} onClick={go}>{busy ? "queueing…" : "run ▸"}</AmberButton>
      </div>
    </div>
  );
}
