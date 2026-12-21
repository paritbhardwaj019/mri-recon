import type { Metadata } from "next";
import { Geist_Mono, Manrope } from "next/font/google";
import Link from "next/link";
import { Providers } from "./providers";
import "./globals.css";

const manrope = Manrope({ variable: "--font-manrope", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "MRI reconstruction",
  description: "Faster MRI scans rebuilt with and without AI, compared on real M4Raw data.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${manrope.variable} ${geistMono.variable} h-full antialiased`}>
      {/* Browser extensions add attributes to <body>; ignore that, not our own mismatches. */}
      <body suppressHydrationWarning className="min-h-full bg-neutral-950 text-neutral-100">
        <header className="border-b border-neutral-800">
          <nav className="mx-auto flex max-w-6xl items-center gap-6 px-6 py-4">
            <Link href="/" className="font-semibold">
              MRI reconstruction
            </Link>
            <span className="text-sm text-neutral-400">4x, 8x and 10x faster scans, rebuilt four ways</span>
          </nav>
        </header>
        <Providers>
          <main className="mx-auto max-w-6xl px-6 py-8">{children}</main>
        </Providers>
      </body>
    </html>
  );
}
