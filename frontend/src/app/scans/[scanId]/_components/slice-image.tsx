import { api } from "@/lib/api-client";
import type { View } from "@/lib/api-types";
import { Skeleton } from "@/app/_components/skeleton";

export function SliceImage({ jobId, slice, view, alt }: { jobId?: string; slice: number; view: View; alt: string }) {
  if (!jobId) return <Skeleton className="aspect-square" />;
  return (
    <div className="aspect-square overflow-hidden rounded bg-neutral-900">
      {(
        // A plain <img>: the API already sends small finished PNGs, there is nothing for next/image to optimise.
        // eslint-disable-next-line @next/next/no-img-element
        <img src={api.imageUrl(jobId, slice, view)} alt={alt} className="h-full w-full object-contain" />
      )}
    </div>
  );
}
