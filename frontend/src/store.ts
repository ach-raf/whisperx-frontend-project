import { create } from "zustand";
import type { JobSettings } from "./api/types";

export type View = "deck" | "running" | "reader";

const defaultSettings: JobSettings = {
  model: "large-v3",
  language: "auto",
  diarize: true,
  align: true,
  romaji: true,
  min_speakers: null,
  max_speakers: null,
  max_chars_per_line: 42,
  max_lines: 2,
  max_duration: 7.0,
};

interface AppState {
  view: View;
  jobId: string | null;
  settings: JobSettings;
  setView: (v: View) => void;
  setJob: (id: string | null) => void;
  setSettings: (patch: Partial<JobSettings>) => void;
}

export const useStore = create<AppState>((set) => ({
  view: "deck",
  jobId: null,
  settings: defaultSettings,
  setView: (view) => set({ view }),
  setJob: (jobId) => set({ jobId }),
  setSettings: (patch) => set((s) => ({ settings: { ...s.settings, ...patch } })),
}));
