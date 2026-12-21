import { Suspense } from "react";
import { ScanViewer, ViewerSkeleton } from "./_components/scan-viewer";

// The viewer reads the scan ID and the ?speed=&slice=&view= choices from the URL, so it renders in the browser.
export default function ScanPage() {
  return (
    <Suspense fallback={<ViewerSkeleton />}>
      <ScanViewer />
    </Suspense>
  );
}
