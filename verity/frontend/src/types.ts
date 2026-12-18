export type Verdict = "ai" | "real" | "inconclusive" | "uncalibrated";

export interface Health {
  status: string; model_ready: boolean; model_error: string | null; model: string | null;
  device: string | null; calibrated: boolean; calibration_method: string | null;
  metrics_available: boolean; dev_stub: boolean;
}

export interface AnalyzeResult {
  calibrated: boolean; logit: number; p_raw_sigmoid: number; verdict: Verdict; reasons: string[];
  dev_stub: boolean; timing_ms: number; detector: { name: string; device: string };
  method?: string; p_cal?: number; p_cal_ci?: [number, number]; calib_prior?: number;
  prior?: number; posterior?: number; posterior_ci?: [number, number];
  flags?: { unstable: boolean; too_small: boolean };
  stability: null | {
    ran: boolean; deltas: Record<string, number>; max_abs_delta: number; tau: number | null;
    unstable: boolean; raw_logits?: Record<string, number>;
  };
  image: { width: number; height: number; megapixels: number; format: string | null; mode: string; size_bytes: number; sha256: string };
  metadata: {
    exif_present: boolean; exif: Record<string, string>; exif_tag_count: number; gps_present: boolean;
    text_fields: string[]; generation_fields: string[]; ai_software_mentions: string[]; c2pa_marker: boolean; notes: string[];
  };
}

export interface Block {
  auroc: number; auroc_ci: [number, number]; brier: number; brier_ci: [number, number]; ece: number;
  precision: number | null; recall: number | null; f1: number; fpr: number | null; accuracy: number;
  tp: number; fp: number; fn: number; tn: number;
}
export interface RelBin { conf: number; acc: number; n: number }
export interface Metrics {
  meta: {
    created: string; seed: number; scale: number; method: string; calib_prior: number;
    detector: { repo: string; revision: string }; dataset: { repo: string; revision: string };
    method_selection: Record<string, { brier: number; ece: number }>;
    n: Record<string, { real: number; fake: number }>;
    canonicalization: { max_side: number; jpeg_quality: number };
    thresholds: { t_real: number; t_ai: number; c_wrong: number; c_abs: number };
  };
  splits: Record<string, { n: { real: number; fake: number }; raw: Block; calibrated: Block }>;
  operating_point: Record<string, {
    abstain_rate: number; n_decided: number; accuracy_on_decided: number | null;
    fpr_on_decided: number | null; fnr_on_decided: number | null; accuracy_if_forced: number;
  }>;
  reliability: Record<string, { raw: RelBin[]; calibrated: RelBin[] }>;
  roc: Record<string, { fpr: number; tpr: number }[]>;
  hist: { bins: number[]; splits: Record<string, { real: number[]; fake: number[] }> };
  selective: Record<string, { coverage: number; error: number }[]>;
  per_source: Record<string, { name: string; label: string; n: number; rate_called_ai: number }[]>;
  shift: Record<string, Record<string, { ks: number; p_value: number; mean_calibration: number; mean_split: number; n_calibration: number; n_split: number }>>;
  robustness: null | {
    n: number; tau: number; tau_percentile: number; flagged_fraction: number;
    error_if_flagged: number | null; error_if_not_flagged: number | null;
    auroc: { original: number; jpeg75: number; resize075: number };
    mean_abs_delta: { jpeg75: number; resize075: number };
  };
}
