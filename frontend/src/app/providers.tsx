"use client";

import { QueryClient, QueryClientProvider, environmentManager } from "@tanstack/react-query";

let browserClient: QueryClient | undefined;

function getQueryClient() {
  const make = () => new QueryClient({ defaultOptions: { queries: { staleTime: 60_000 } } });
  if (environmentManager.isServer()) return make();
  return (browserClient ??= make());
}

export function Providers({ children }: { children: React.ReactNode }) {
  return <QueryClientProvider client={getQueryClient()}>{children}</QueryClientProvider>;
}
