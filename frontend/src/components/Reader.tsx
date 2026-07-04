import { useEffect, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { useStore } from "../store";
import { activeCueAt, speakerHue } from "../lib/cues";
import { languageName, fileStem } from "../lib/format";
import { Timecode } from "./ui/Timecode";
import { Badge } from "./ui/Badge";
import { AmberButton, GhostButton } from "./ui/AmberButton";
import { Copy, Download } from "lucide-react";
import {
  cleanCue,
  cleanTranscriptJSON,
  cuesToSrt,
  cuesToVtt,
  cuesToTxt,
  downloadBlob,
} from "../lib/clean";

const FMTS = ["srt", "vtt", "txt", "json"] as const;

export function Reader() {
  const { jobId, setView } = useStore();
  const containerRef = useRef<HTMLDivElement>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const cuesRef = useRef<HTMLDivElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [query, setQuery] = useState("");
  const [clean, setClean] = useState(false);
  const [romajiView, setRomajiView] = useState(false);

  const { data: t } = useQuery({ queryKey: ["transcript", jobId], queryFn: () => api.transcript(jobId!), enabled: !!jobId });

  const cues = useMemo(() => t?.cues ?? [], [t]);
  const romajiCues = useMemo(() => t?.romaji_cues ?? [], [t]);
  const showRomaji = romajiCues.length > 0;
  // displayed cue stream: romaji when toggled on and available, else the primary cues
  const baseCues = romajiView && showRomaji ? romajiCues : cues;
  // 1:1 with `baseCues` so active-index alignment holds; only line text is cleaned.
  const viewCues = useMemo(() => (clean ? baseCues.map(cleanCue) : baseCues), [baseCues, clean]);
  const activeIdx = useMemo(() => activeCueAt(baseCues, time), [baseCues, time]);
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const all = viewCues.map((c, i) => ({ c, i }));
    if (!q) return all;
    return all.filter(({ c }) => c.lines.join(" ").toLowerCase().includes(q));
  }, [viewCues, query]);

  // mount wavesurfer once the container + job exist
  useEffect(() => {
    if (!containerRef.current || !jobId) return;
    const ws = WaveSurfer.create({ container: containerRef.current, waveColor: "#b07b22", progressColor: "#f4a836", cursorColor: "#f2e8d2", height: 72, barWidth: 2, barGap: 2, barRadius: 2, normalize: true });
    ws.load(api.audioUrl(jobId));
    ws.on("audioprocess", (ttime) => setTime(ttime));
    ws.on("seeking", (ttime) => setTime(ttime));
    ws.on("play", () => setPlaying(true));
    ws.on("pause", () => setPlaying(false));
    wsRef.current = ws;
    return () => { ws.destroy(); wsRef.current = null; };
  }, [jobId]);

  // keep active cue scrolled into view
  useEffect(() => {
    const el = cuesRef.current?.querySelector(`[data-i="${activeIdx}"]`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [activeIdx]);

  function seekTo(s: number) {
    wsRef.current?.setTime(Math.max(0, s));
    setTime(s);
  }

  async function copyText() {
    const txt = clean
      ? cuesToTxt(viewCues)
      : await (await fetch(api.downloadUrl(jobId!, "txt", romajiView))).text();
    await navigator.clipboard.writeText(txt);
  }

  function downloadClean(f: (typeof FMTS)[number]) {
    if (!t) return;
    const base = fileStem(t.original_name);
    if (f === "srt") return downloadBlob(`${base}.srt`, cuesToSrt(viewCues));
    if (f === "vtt") return downloadBlob(`${base}.vtt`, cuesToVtt(viewCues), "text/vtt");
    if (f === "txt") return downloadBlob(`${base}.txt`, cuesToTxt(viewCues));
    downloadBlob(`${base}.json`, cleanTranscriptJSON(t), "application/json");
  }

  if (!t) return <div className="text-center py-20 text-cream-muted mono-num">loading transcript…</div>;

  return (
    <div className="max-w-3xl mx-auto py-6 px-5 space-y-4">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="font-serif text-3xl text-amber">{languageName(t.language)}</h1>
          <div className="mono-num text-cream-muted text-xs uppercase tracking-wider">
            <Timecode seconds={t.duration} /> · {baseCues.length} cues · {t.diarized ? `${t.speakers.length} speakers` : "no diarization"}
            {t.avg_confidence != null && ` · ${Math.round(t.avg_confidence * 100)}% conf`}
          </div>
        </div>
        <GhostButton onClick={() => setView("deck")}>new ▸</GhostButton>
      </header>

      {/* waveform / transport */}
      <div className="panel p-4 space-y-3">
        <div ref={containerRef} className="w-full" />
        <div className="flex items-center gap-3">
          <AmberButton onClick={() => wsRef.current?.playPause()}>{playing ? "❚❚" : "▸"}</AmberButton>
          <Timecode seconds={time} className="text-amber" /> <span className="text-cream-muted">/</span> <Timecode seconds={t.duration} className="text-cream-muted" />
        </div>
      </div>

      {/* exports */}
      <div className="flex flex-wrap gap-2 items-center">
        <GhostButton onClick={copyText}><Copy className="inline w-4 h-4 mr-1" />copy text</GhostButton>
        {FMTS.map((f) => (
          clean ? (
            <GhostButton key={f} onClick={() => downloadClean(f)}>
              <Download className="inline w-4 h-4 mr-1" />{f}
            </GhostButton>
          ) : (
            <a key={f} href={api.downloadUrl(jobId!, f, romajiView)} download>
              <GhostButton><Download className="inline w-4 h-4 mr-1" />{f}</GhostButton>
            </a>
          )
        ))}
        <label className="flex items-center gap-2 ml-1 cursor-pointer select-none text-cream-muted text-xs uppercase tracking-wider">
          <input type="checkbox" className="accent-amber w-4 h-4" checked={clean} onChange={(e) => setClean(e.target.checked)} />
          clean [speaker] tags
        </label>
        {showRomaji && (
          <label className="flex items-center gap-2 ml-1 cursor-pointer select-none text-amber text-xs uppercase tracking-wider">
            <input type="checkbox" className="accent-amber w-4 h-4" checked={romajiView} onChange={(e) => setRomajiView(e.target.checked)} />
            romaji
          </label>
        )}
      </div>

      {/* search */}
      <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="search cues…"
        className="w-full bg-raised border border-rim rounded px-3 py-2 text-cream placeholder:text-cream-muted" />

      {/* cue list */}
      <div ref={cuesRef} className="panel divide-y divide-rim max-h-[55vh] overflow-y-auto">
        {filtered.map(({ c, i }) => {
          const active = i === activeIdx;
          const hue = speakerHue(c.speaker);
          return (
            <button key={i} data-i={i} onClick={() => seekTo(c.start)}
              className={`w-full text-left flex gap-3 px-4 py-2 transition-colors ${active ? "bg-amber/10" : "hover:bg-raised"}`}>
              <span className="mono-num text-xs text-cream-muted pt-1 shrink-0 w-16"><Timecode seconds={c.start} /></span>
              <span className="flex-1">
                {c.speaker && <Badge tone="mute" >{c.speaker}</Badge>}
                <span className="block" style={hue != null ? { color: active ? `hsl(${hue} 80% 75%)` : undefined } : undefined}>
                  {c.lines.map((ln, k) => <span key={k} className={`block ${active ? "text-cream" : "text-cream/90"}`}>{ln}</span>)}
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
