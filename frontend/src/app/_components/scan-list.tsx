"use client";

import { useQueries } from "@tanstack/react-query";
import Link from "next/link";
import { api } from "@/lib/api-client";
import { Skeleton } from "./skeleton";
import type { Contrast } from "@/lib/api-types";

const CONTRASTS: { contrast: Contrast; note: string }[] = [
  { contrast: "T1", note: "Fat bright, fluid dark" },
  { contrast: "T2", note: "Fluid bright" },
  { contrast: "FLAIR", note: "Fluid dark, swelling bright" },
];

export function ScanList() {
  const lists = useQueries({
    queries: CONTRASTS.map(({ contrast }) => ({ queryKey: ["scans", contrast], queryFn: () => api.listScans(contrast) })),
  });
  const error = lists.find((list) => list.error)?.error;

  if (error) return <p className="mt-8 text-red-400">{error.message}</p>;
  if (lists.some((list) => !list.data)) return <ScanListSkeleton />;

  return (
    <div className="mt-8 grid gap-8 md:grid-cols-3">
      {CONTRASTS.map(({ contrast, note }, i) => {
        // First repeat only: the same 90 scans the results table was measured on.
        const scans = lists[i].data!.items.filter((scan) => scan.repetition === 1);
        return (
          <section key={contrast}>
            <h2 className="font-medium">
              {contrast} <span className="text-sm text-neutral-500">· {scans.length} scans · {note}</span>
            </h2>
            <ul className="mt-3 grid grid-cols-2 gap-2">
              {scans.map((scan) => (
                <li key={scan.id}>
                  <Link
                    href={`/scans/${scan.id}`}
                    className="block rounded border border-neutral-800 px-3 py-2 font-mono text-sm hover:border-neutral-500"
                  >
                    {scan.id.split("_")[0]}
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

function ScanListSkeleton() {
  return (
    <div className="mt-8 grid gap-8 md:grid-cols-3" aria-busy aria-label="Loading scans">
      {CONTRASTS.map(({ contrast }) => (
        <section key={contrast}>
          <Skeleton className="h-5 w-48" />
          <div className="mt-3 grid grid-cols-2 gap-2">
            {Array.from({ length: 12 }, (_, i) => (
              <Skeleton key={i} className="h-9" />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}
