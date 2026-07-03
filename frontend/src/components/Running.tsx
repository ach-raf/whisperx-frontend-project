import { useEffect, useRef, useState } from "react";
import { subscribeJob } from "../lib/sse";
import { api } from "../api/client";
import type { JobSnapshot, Stage } from "../api/types";
import { useStore } from "../store";
import { Panel } from "./ui/Panel";
import { Spool } from "./ui/Spool";
import { VUMeter } from "./ui/VUMeter";
import { Clock } from "./ui/Timecode";
import { AmberButton, GhostButton } from "./ui/AmberButton";

const STAGE_ORDER: Stage[] = ["queued", "loading_model", "transcribing", "aligning", "diarizing", "formatting", "done"];
const LABEL: Record<string, string> = {
  queued: "queued", loading_model: "loading model", transcribing: "transcribing",
  aligning: "aligning words", diarizing: "separating speakers", formatting: "formatting", done: "done",
};

export function Running() {
  const { jobId, setView } = useStore();
  const [snap, setSnap] = useState<JobSnapshot | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const startRef = useRef<number>(Date.now());

  useEffect(() => {
    if (!jobId) { setView("deck"); return; }
    startRef.current = Date.now();
    const es = subscribeJob(jobId, {
      onSnapshot: (s) => setSnap(s),
      onStage: () => api.jobStatus(jobId).then(setSnap).catch(() => {}),
      onDone: () => { setView("reader"); },
      onError: () => { /* snapshot may still say running; let status poll surface error */ },
    });
    const t = setInterval(() => setElapsed((Date.now() - startRef.current) / 1000), 250);
    return () => { es.close(); clearInterval(t); };
  }, [jobId, setView]);

  const stage = snap?.stage ?? "queued";
  const activeIdx = STAGE_ORDER.indexOf(stage);
  const failed = snap?.status === "error";

  return (
    <div className="max-w-2xl mx-auto py-16 px-5 space-y-6 text-center">
      <Spool size={72} />
      <div className="flex justify-center"><VUMeter active={!failed && stage !== "done"} /></div>
      <h2 className="font-serif text-3xl text-amber">{failed ? "derailed" : LABEL[stage] ?? stage}</h2>
      <div className="mono-num text-cream-muted"><Clock seconds={elapsed} /></div>

      <Panel title="signal chain" className="text-left">
        <ol className="space-y-2">
          {STAGE_ORDER.filter((s) => s !== "queued").map((s, i) => {
            const done = i < activeIdx || stage === "done";
            const current = i === activeIdx && stage !== "done";
            return (
              <li key={s} className={`mono-num text-sm flex items-center gap-3 ${done ? "text-phosphor" : current ? "text-amber" : "text-cream-muted"}`}>
                <span className="w-4">{done ? "✓" : current ? "▸" : "·"}</span>{LABEL[s]}
              </li>
            );
          })}
        </ol>
      </Panel>

      {failed && <div className="text-rust mono-num text-sm">{snap?.error}</div>}

      {stage === "done" ? (
        <div className="space-y-3">
          <AmberButton onClick={() => setView("reader")}>read transcript ▸</AmberButton>
          <div className="flex flex-wrap justify-center gap-2">
            {(["srt", "vtt", "txt", "json"] as const).map((f) => (
              <a key={f} href={api.downloadUrl(jobId!, f)} download>
                <GhostButton>{f}</GhostButton>
              </a>
            ))}
          </div>
        </div>
      ) : (
        <GhostButton onClick={() => setView("deck")}>{failed ? "back to deck" : "abandon"}</GhostButton>
      )}
    </div>
  );
}
