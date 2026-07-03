import type { JobSnapshot, Stage } from "../api/types";

export interface JobEvent { type: string; stage?: Stage; ts?: number }

/** Subscribe to a job's SSE stream.
 *
 *  The backend emits a `snapshot` event on connect and a `stage` event for each
 *  transition — including terminal ones (done | error | cancelled). It never
 *  emits events literally NAMED "done"/"error", so terminal handling MUST key
 *  off the stage/status payload, not the SSE event name. Keying off the name
 *  leaves the client stranded on a "done" screen (the bug this fixes).
 *
 *  Returns the EventSource so the caller can close(). */
export function subscribeJob(
  jobId: string,
  handlers: { onSnapshot: (s: JobSnapshot) => void; onStage: (e: JobEvent) => void; onDone: () => void; onError: () => void }
) {
  const es = new EventSource(`http://localhost:8000/api/jobs/${jobId}/events`);
  let terminated = false;

  const terminate = (stage: string) => {
    if (terminated) return;
    terminated = true;
    if (stage === "error" || stage === "cancelled") handlers.onError();
    else handlers.onDone();
    es.close();
  };

  es.addEventListener("snapshot", (e) => {
    try {
      const s = JSON.parse((e as MessageEvent).data) as JobSnapshot;
      handlers.onSnapshot(s);
      if (s.status === "done" || s.status === "error" || s.status === "cancelled") terminate(s.status);
    } catch {}
  });
  es.addEventListener("stage", (e) => {
    try {
      const ev = JSON.parse((e as MessageEvent).data) as JobEvent;
      if (ev.stage === "done" || ev.stage === "error" || ev.stage === "cancelled") terminate(ev.stage!);
      else handlers.onStage(ev);
    } catch {}
  });
  // EventSource fires `error` on connection problems AND on permanent close.
  // Only treat it as a job error when the source is actually closed, so a
  // transient blip can rely on EventSource's built-in auto-reconnect instead.
  es.addEventListener("error", () => {
    if (es.readyState === EventSource.CLOSED) handlers.onError();
  });
  return es;
}
