"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { ApiError, api } from "./api-client";
import type { Method, Speed } from "./api-types";

/**
 * Starts a reconstruction once per (scan, speed, method), then checks it every second until it ends.
 * The mask seed is fixed on the server, so the same three inputs always give the same result:
 * starting it once and keeping the job is safe.
 */
export function useReconstruction(scanId: string, speed: Speed, method: Method) {
  const client = useQueryClient();
  const startKey = ["reconstruction", scanId, speed, method];

  const started = useQuery({
    queryKey: startKey,
    queryFn: () => api.startReconstruction(scanId, speed, method),
    staleTime: Infinity,
    gcTime: Infinity,
    retry: false,
  });

  const jobId = started.data?.id;
  const job = useQuery({
    queryKey: ["reconstruction-job", jobId],
    queryFn: () => api.getReconstruction(jobId!),
    enabled: !!jobId,
    initialData: started.data,
    retry: false,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "completed" || status === "failed" ? false : 1000;
    },
  });

  // The API keeps jobs in memory: after a restart, or once it drops old results, start again.
  const lost = job.error instanceof ApiError && job.error.code === "RECONSTRUCTION_NOT_FOUND";
  useEffect(() => {
    if (lost) client.resetQueries({ queryKey: startKey });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lost]);

  return { job: job.data, error: started.error ?? (lost ? null : job.error) };
}
