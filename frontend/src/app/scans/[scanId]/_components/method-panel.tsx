"use client";

import { ApiError } from "@/lib/api-client";
import { METHOD_NAMES, type Method, type Speed } from "@/lib/api-types";
import { useReconstruction } from "@/lib/use-reconstruction";
import { Skeleton } from "@/app/_components/skeleton";
import { SliceImage } from "./slice-image";

type Props = { scanId: string; speed: Speed; method: Method; slice: number; view: "fast" | "error" };

export function MethodPanel({ scanId, speed, method, slice, view }: Props) {
  const { job, error } = useReconstruction(scanId, speed, method);
  const name = METHOD_NAMES[method];
  const done = job?.status === "completed";
  const problem =
    error instanceof ApiError && error.code === "MODEL_NOT_READY"
      ? "This model has not been trained yet."
      : (error?.message ?? (job?.status === "failed" ? job.error : null));

  return (
    <figure>
      <figcaption className="mb-2 text-sm font-medium">{name}</figcaption>
      {done ? (
        <SliceImage jobId={job.id} slice={slice} view={view} alt={`${name}, slice ${slice + 1}`} />
      ) : problem ? (
        <div className="flex aspect-square items-center justify-center rounded bg-neutral-900 p-4 text-center text-sm text-red-400">
          {problem}
        </div>
      ) : (
        <div className="relative" aria-busy>
          <Skeleton className="aspect-square" />
          <span className="absolute inset-x-0 bottom-3 text-center text-xs text-neutral-400">
            {job?.status === "running" ? "Rebuilding…" : "Waiting in line…"}
          </span>
        </div>
      )}
      {!done && !problem && (
        <div className="mt-2 grid grid-cols-3 gap-2">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-8" />
          ))}
        </div>
      )}
      {done && job.metrics && (
        <dl className="mt-2 grid grid-cols-3 gap-1 font-mono text-xs">
          <Stat label="PSNR" value={`${job.metrics.psnr.toFixed(1)} dB`} />
          <Stat label="SSIM" value={job.metrics.ssim.toFixed(3)} />
          <Stat label="Time" value={`${((job.duration_ms ?? 0) / 1000).toFixed(1)} s`} />
        </dl>
      )}
      {done && job.warnings.map((warning) => (
        <p key={warning} className="mt-1 text-xs text-amber-400">{warning}</p>
      ))}
    </figure>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-neutral-500">{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}
