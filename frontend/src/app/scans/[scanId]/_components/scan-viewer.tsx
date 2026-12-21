"use client";

import { useQuery } from "@tanstack/react-query";
import { useParams, usePathname, useRouter, useSearchParams } from "next/navigation";
import { api } from "@/lib/api-client";
import { METHODS, SPEEDS, type Speed } from "@/lib/api-types";
import { useReconstruction } from "@/lib/use-reconstruction";
import { Skeleton } from "@/app/_components/skeleton";
import { MethodPanel } from "./method-panel";
import { SliceImage } from "./slice-image";

export function ScanViewer() {
  const { scanId } = useParams<{ scanId: string }>();
  const scan = useQuery({ queryKey: ["scan", scanId], queryFn: () => api.getScan(scanId) });

  // Choices live in the URL, so a link reopens exactly this view.
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const choose = (key: string, value: string | number) => {
    const next = new URLSearchParams(params);
    next.set(key, String(value));
    router.replace(`${pathname}?${next}`, { scroll: false });
  };

  const speed = (SPEEDS.find((s) => String(s) === params.get("speed")) ?? 4) as Speed;
  const view = params.get("view") === "error" ? "error" : "fast";
  const slices = scan.data?.slices ?? 1;
  const asked = Number(params.get("slice") ?? NaN);
  const slice = Number.isInteger(asked) && asked >= 0 && asked < slices ? asked : Math.floor(slices / 2);

  // The zero-filled job is the quickest one, and it also serves the full scan and the k-space picture.
  const { job: reference } = useReconstruction(scanId, speed, "zero_filled");
  const referenceId = reference?.status === "completed" ? reference.id : undefined;

  if (scan.error) return <p className="text-red-400">{scan.error.message}</p>;
  if (!scan.data) return <ViewerSkeleton />;
  const { contrast, coils, recorded_lines } = scan.data;

  return (
    <>
      <h1 className="text-2xl font-semibold">
        <span className="font-mono">{scanId}</span>
      </h1>
      <p className="mt-1 text-neutral-400">
        {contrast} brain scan · {slices} slices · {coils} coils · {recorded_lines} lines recorded
      </p>

      <div className="mt-6 flex flex-wrap items-end gap-8">
        <Choice label="How much faster" options={SPEEDS.map((s) => [s, `${s}x`])} value={speed} onChange={(s) => choose("speed", s)} />
        <Choice
          label="Show"
          options={[["fast", "Image"], ["error", "Mistakes (3x brighter)"]]}
          value={view}
          onChange={(v) => choose("view", v)}
        />
        <label className="flex flex-col gap-2 text-sm">
          <span className="text-neutral-400">Slice {slice + 1} of {slices}</span>
          <input
            type="range"
            min={0}
            max={slices - 1}
            value={slice}
            onChange={(event) => choose("slice", event.target.value)}
            className="w-56 accent-white"
          />
        </label>
      </div>

      <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-5">
        <figure>
          <figcaption className="mb-2 text-sm font-medium">Full scan (the answer)</figcaption>
          <SliceImage jobId={referenceId} slice={slice} view="full" alt={`Full scan, slice ${slice + 1}`} />
          <p className="mt-2 text-xs text-neutral-500">Every recorded line. Slow to take.</p>
        </figure>
        {METHODS.map((method) => (
          <MethodPanel key={method} scanId={scanId} speed={speed} method={method} slice={slice} view={view} />
        ))}
      </div>

      <section className="mt-10 grid items-start gap-6 md:grid-cols-[14rem_1fr]">
        <SliceImage jobId={referenceId} slice={slice} view="kspace" alt="Recorded lines of k-space" />
        <div className="max-w-xl text-sm text-neutral-400">
          <h2 className="mb-2 font-medium text-neutral-100">What the faster scan recorded</h2>
          <p>
            The scanner measures k-space one line at a time, and each line costs time. A {speed}x faster scan keeps
            only {reference?.lines_kept ?? "…"} of the {recorded_lines} lines: the bright centre, which holds most of
            the picture, and a few random lines further out. The dark gaps are what every method above has to guess.
          </p>
          <p className="mt-2">
            Every method sees the same lines. PSNR and SSIM compare each result with the full scan; higher is better.
          </p>
        </div>
      </section>
    </>
  );
}

function Choice<T extends string | number>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: [T, string][];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex flex-col gap-2 text-sm">
      <span className="text-neutral-400">{label}</span>
      <div className="flex rounded border border-neutral-700">
        {options.map(([option, text]) => (
          <button
            key={option}
            type="button"
            aria-pressed={option === value}
            onClick={() => onChange(option)}
            className="px-3 py-1.5 aria-pressed:bg-neutral-100 aria-pressed:text-neutral-950"
          >
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ViewerSkeleton() {
  return (
    <div aria-busy aria-label="Loading scan">
      <Skeleton className="h-8 w-64" />
      <Skeleton className="mt-2 h-5 w-96 max-w-full" />
      <div className="mt-6 flex flex-wrap gap-8">
        <Skeleton className="h-14 w-36" />
        <Skeleton className="h-14 w-64" />
        <Skeleton className="h-14 w-56" />
      </div>
      <div className="mt-6 grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-5">
        {Array.from({ length: 5 }, (_, i) => (
          <div key={i}>
            <Skeleton className="mb-2 h-5 w-28" />
            <Skeleton className="aspect-square" />
          </div>
        ))}
      </div>
    </div>
  );
}
