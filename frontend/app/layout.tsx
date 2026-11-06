import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AuditPulse AI - Automated Code Audit & Analysis",
  description: "Production-ready automated code audit and architectural compliance platform",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-[#090d16] text-slate-100 min-h-screen antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        {children}
      </body>
    </html>
  );
}

