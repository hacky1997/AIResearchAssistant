import type { Metadata } from "next"
import "./globals.css"

export const metadata: Metadata = {
  title: "AI Research Assistant",
  description: "Production-level research pipeline from topic to paper.",
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50">
        <nav className="border-b border-slate-200 bg-white px-6 py-3 flex items-center gap-3">
          <div className="w-7 h-7 rounded bg-navy flex items-center justify-center">
            <span className="text-white text-xs font-bold">R</span>
          </div>
          <span className="font-semibold text-slate-800">Research Assistant</span>
          <span className="text-xs text-slate-400 ml-1">beta</span>
        </nav>
        <main className="max-w-4xl mx-auto px-4 py-8">
          {children}
        </main>
      </body>
    </html>
  )
}
