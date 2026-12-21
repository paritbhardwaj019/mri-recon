import { DataSource } from "./_components/data-source";
import { ScanList } from "./_components/scan-list";

export default function Home() {
  return (
    <>
      <h1 className="text-2xl font-semibold">Pick a scan</h1>
      <p className="mt-2 max-w-2xl text-neutral-400">
        90 brain scans from 30 people the AI never saw while training. Open one to skip some of its recorded lines,
        as a faster scan would, and compare how each method fills them back in.
      </p>
      <DataSource />
      <ScanList />
    </>
  );
}
