export interface Health {
  device: string;
  cuda_available: boolean;
  diarization_available: boolean;
  default_model: string;
}

export interface ModelInfo {
  key: string;
  display: string;
  vram_gb: number;
  description: string;
  downloaded: boolean;
}
export interface ModelsResponse { default: string; models: ModelInfo[] }

export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";
export type Stage =
  | "queued" | "loading_model" | "transcribing"
  | "aligning" | "diarizing" | "formatting" | "done" | "error" | "cancelled";

export interface JobSnapshot {
  id: string;
  status: JobStatus;
  stage: Stage;
  error: string | null;
  original_name: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  has_result: boolean;
  language: string | null;
  duration: number | null;
  n_segments: number;
}

export interface Word { word: string; start: number | null; end: number | null; score: number | null; speaker: string | null }
export interface Segment { id: number; start: number | null; end: number | null; text: string; speaker: string | null; confidence: number | null; words: Word[] }
export interface Cue { start: number; end: number; lines: string[]; speaker: string | null }

export interface Transcript {
  id: string;
  original_name?: string;
  language: string;
  duration: number;
  diarized: boolean;
  model: string;
  speakers: string[];
  avg_confidence: number | null;
  segments: Segment[];
  cues: Cue[];
  romaji_cues: Cue[];      // [] when not Japanese / cutlet absent / disabled
}

export interface JobSettings {
  model: string;
  language: string;       // "auto" or ISO code
  device?: string | null;
  compute_type?: string | null;
  diarize: boolean;
  align: boolean;
  romaji: boolean;        // on (auto for Japanese) / off
  min_speakers?: number | null;
  max_speakers?: number | null;
  max_chars_per_line: number;
  max_lines: number;
  max_duration: number;
  batch_size?: number;
}
