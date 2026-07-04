import type { Health, JobSettings, JobSnapshot, ModelsResponse, Transcript } from "./types";

const BASE = "http://localhost:8000/api";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    let msg = `${res.status}`;
    try { const j = await res.json(); msg = j.detail ?? msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") ?? "";
  return (ct.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

export const api = {
  health: () => req<Health>("/health"),
  models: () => req<ModelsResponse>("/models"),
  jobStatus: (id: string) => req<JobSnapshot>(`/jobs/${id}`),
  transcript: (id: string) => req<Transcript>(`/jobs/${id}/transcript`),
  audioUrl: (id: string) => `${BASE}/jobs/${id}/audio`,
  downloadUrl: (id: string, fmt: "srt" | "vtt" | "txt" | "json", romaji = false) =>
    `${BASE}/jobs/${id}/download?fmt=${fmt}${romaji ? "&romaji=true" : ""}`,

  createJob: async (file: File, s: JobSettings) => {
    const fd = new FormData();
    fd.append("file", file);
    const add = (k: string, v: unknown) => fd.append(k, String(v));
    add("model", s.model);
    add("language", s.language);
    if (s.device) add("device", s.device);
    if (s.compute_type) add("compute_type", s.compute_type);
    add("diarize", s.diarize);
    add("align", s.align);
    add("romaji", s.romaji ? "auto" : "false");
    if (s.min_speakers) add("min_speakers", s.min_speakers);
    if (s.max_speakers) add("max_speakers", s.max_speakers);
    add("max_chars_per_line", s.max_chars_per_line);
    add("max_lines", s.max_lines);
    add("max_duration", s.max_duration);
    if (s.batch_size) add("batch_size", s.batch_size);
    const r = await req<{ jobId: string }>("/jobs", { method: "POST", body: fd });
    return r.jobId;
  },
};
