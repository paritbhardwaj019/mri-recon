// Mirrors apis/app/schemas.py. Change both together.

export type Contrast = "T1" | "T2" | "FLAIR";
export type Method = "zero_filled" | "compressed_sensing" | "unet" | "varnet";
export type Speed = 4 | 8 | 10;
export type View = "full" | "fast" | "error" | "kspace";

export type Scan = { id: string; contrast: Contrast; repetition: number };
export type ScanList = { items: Scan[]; total: number };
export type ScanDetail = Scan & {
  slices: number;
  coils: number;
  width: number;
  height: number;
  recorded_lines: number;
};

export type Metrics = { psnr: number; ssim: number; nmse: number };

export type Reconstruction = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  scan_id: string;
  speed: Speed;
  method: Method;
  lines_kept: number | null;
  metrics: Metrics | null;
  duration_ms: number | null;
  warnings: string[];
  trace: { engine_version: string; model_version: string | null; mask_seed: number } | null;
  error: string | null;
};

export const SPEEDS: Speed[] = [4, 8, 10];
export const METHODS: Method[] = ["zero_filled", "compressed_sensing", "unet", "varnet"];
export const METHOD_NAMES: Record<Method, string> = {
  zero_filled: "No AI (zero-filled)",
  compressed_sensing: "Compressed sensing",
  unet: "U-Net",
  varnet: "VarNet",
};
