/** A grey block that pulses while its real content loads. */
export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden className={`animate-pulse rounded bg-neutral-800 ${className}`} />;
}
