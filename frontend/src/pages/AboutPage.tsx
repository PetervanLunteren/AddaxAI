/**
 * About page.
 *
 * App-level page (not project-scoped). Reachable from the global
 * hamburger menu. Reads the version via the Electron IPC; in dev /
 * browser the version falls back to "(dev)".
 *
 * The contributors row pulls from GitHub's public contributors API at
 * page-open time. If GitHub is unreachable or rate-limited, the
 * component degrades silently — the surrounding copy still makes sense
 * without avatars.
 */

import { t } from "i18next";
import { useEffect, useState } from "react";
import { HomeButton } from "../components/layout/HomeButton";
import { useQuery } from "@tanstack/react-query";
import { Trans } from "react-i18next";
import { Tag } from "lucide-react";
import { formatVersion } from "@/lib/version";

const REPO = "PetervanLunteren/AddaxAI";
const LICENSE_URL = `https://github.com/${REPO}?tab=MIT-1-ov-file#readme`;

interface GithubContributor {
  login: string;
  id: number;
  avatar_url: string;
  html_url: string;
  contributions: number;
  type: string;
}

export default function AboutPage() {
  // eslint-disable-next-line i18next/no-literal-string -- stands in for a version, see lib/version.ts
  const [version, setVersion] = useState<string>("(dev)");

  useEffect(() => {
    if (typeof window !== "undefined" && window.electronAPI?.getVersion) {
      window.electronAPI.getVersion().then(setVersion).catch(() => {
        setVersion(t("menu.versionUnknown", "(unknown)"));
      });
    }
  }, []);

  const { data: contributors } = useQuery({
    queryKey: ["contributors", REPO],
    queryFn: async (): Promise<GithubContributor[]> => {
      const res = await fetch(
        `https://api.github.com/repos/${REPO}/contributors?per_page=30`,
      );
      if (!res.ok) {
        throw new Error(`GitHub returned ${res.status}`);
      }
      const all: GithubContributor[] = await res.json();
      // Drop obvious bots (dependabot, github-actions[bot], etc.).
      return all.filter(
        // eslint-disable-next-line i18next/no-literal-string -- part of a GitHub name
        (c) => c.type !== "Bot" && !c.login.toLowerCase().includes("[bot]"),
      );
    },
    staleTime: 60 * 60 * 1000, // 1 hour
    retry: false,
  });

  return (
    <div className="min-h-screen">
      <header className="border-b bg-card/80 backdrop-blur-sm">
        <div className="mx-auto max-w-7xl px-4 py-4 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <HomeButton />
            <img
              src="/branding/logo-mark.png"
              alt="AddaxAI"
              className="h-12 w-12 shrink-0"
            />
            <div>
              <h1 className="text-2xl font-bold tracking-tight">{t("about.page.title", "About")}</h1>
              <span className="mt-1 inline-flex items-center gap-1.5 rounded-md bg-muted px-2 py-1 text-xs font-mono">
                <Tag className="h-3.5 w-3.5" />
                {formatVersion(version)}
              </span>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8 space-y-6">
        <section className="rounded-lg border bg-card p-6 shadow-sm">
          <h2 className="text-lg font-semibold tracking-tight">{t("about.what.title", "What is AddaxAI")}</h2>
          <p className="mt-2 text-sm text-muted-foreground">
            {t("about.what.text", "AddaxAI is an open-source project that makes camera trap image analysis accessible to all conservationists, with no paywalls. The app is released under the MIT license, giving you full freedom to use, modify, and share it. Your data stays on your machine. Your verification work remains private. You stay in complete control of what gets analysed and where the results go. AddaxAI also functions as a model hub, where developers can share and host classification models for others to use, at no cost. The aim is simple: help ecologists spend more time on meaningful work, and less time on repetitive tasks.")}
          </p>
        </section>

        <section className="rounded-lg border bg-card p-6 shadow-sm">
          <h2 className="text-lg font-semibold tracking-tight">{t("about.created.title", "Created by")}</h2>
          <p className="mt-2 text-sm text-muted-foreground">
            <Trans
              i18nKey="about.created.text"
              defaults="Built and maintained by Peter van Lunteren (<company/>, <email/>). None of it would look the way it does without Dan Morris, who has been a key collaborator and a generous adviser on all the difficult stuff."
              components={{
                company: (
                  <a
                    href="https://addaxdatascience.com"
                    className="text-primary hover:underline"
                  >
                    Addax Data Science
                  </a>
                ),
                email: (
                  <a
                    href="mailto:peter@addaxdatascience.com"
                    className="text-primary hover:underline"
                  >
                    peter@addaxdatascience.com
                  </a>
                ),
              }}
            />
          </p>

          {contributors && contributors.length > 0 && (
            <div className="mt-4 rounded-lg border bg-muted p-4">
              <div className="text-xs uppercase tracking-wide text-muted-foreground mb-2">
                {t("about.created.contributors", "Code contributors")}
              </div>
              <div className="flex flex-wrap gap-2">
                {contributors.map((c) => (
                  <a
                    key={c.id}
                    href={c.html_url}
                    title={`${c.login} · ${t("about.created.commits", {
                      count: c.contributions,
                      defaultValue_one: "{{count}} commit",
                      defaultValue_other: "{{count}} commits",
                    })}`}
                    className="block rounded-full ring-2 ring-transparent hover:ring-primary transition-colors"
                  >
                    <img
                      src={c.avatar_url}
                      alt={c.login}
                      className="h-9 w-9 rounded-full"
                      loading="lazy"
                      // Hide the avatar (and its anchor) instead of
                      // showing a broken-image icon if the GitHub
                      // CDN is unreachable.
                      onError={(e) => {
                        const a = e.currentTarget.closest("a");
                        if (a) a.style.display = "none";
                      }}
                    />
                  </a>
                ))}
              </div>
              <p className="mt-2 text-xs text-muted-foreground">
                {t("about.created.order", "Pulled live from GitHub. Order is by commit count, not contribution size.")}
              </p>
            </div>
          )}
        </section>

        <section className="rounded-lg border bg-card p-6 shadow-sm">
          <h2 className="text-lg font-semibold tracking-tight">{t("about.license.title", "Source and license")}</h2>
          <div className="mt-2 text-sm text-muted-foreground space-y-2">
            <div>
              <Trans
                i18nKey="about.license.source"
                defaults="AddaxAI source code: <repository/>"
                components={{
                  repository: (
                    <a
                      href={`https://github.com/${REPO}`}
                      className="text-primary hover:underline"
                    >
                      github.com/{REPO}
                    </a>
                  ),
                }}
              />
            </div>
            <div>
              <Trans
                i18nKey="about.license.license"
                defaults="AddaxAI license: <license/>"
                components={{
                  license: (
                    <a
                      href={LICENSE_URL}
                      className="text-primary hover:underline"
                    >
                      MIT
                    </a>
                  ),
                }}
              />
            </div>
            <p>
              <Trans
                i18nKey="about.license.models"
                defaults="AddaxAI also ships with detection, classification, and embedding models from various developers. These models are not all created or owned by AddaxAI: each one has its own developer, license, citation, and intended use. You are responsible for using each model in line with its license. Open the <details>Model details</details> link below each model in the project settings for the full information."
                components={{ details: <span className="font-medium" /> }}
              />
            </p>
          </div>
        </section>

        <section className="rounded-lg border bg-card p-6 shadow-sm">
          <h2 className="text-lg font-semibold tracking-tight">{t("about.citation.title", "Citation")}</h2>
          <p className="mt-2 text-sm text-muted-foreground">
            {t("about.citation.help", "If AddaxAI was useful in a publication, please cite it as:")}
          </p>
          {/* Hanging indent for bibliography-style citation: the
              first line sits flush, wrapped lines indent under the
              citation body. */}
          {/* eslint-disable i18next/no-literal-string -- a citation */}
          <p className="mt-3 pl-[1.75em] -indent-[1.75em] text-sm text-muted-foreground">
            van Lunteren, P., (2023). AddaxAI: A no-code platform to
            train and deploy custom YOLOv5 object detection models.{" "}
            <em>Journal of Open Source Software</em>, 8(88), 5581,{" "}
            <a
              href="https://doi.org/10.21105/joss.05581"
              className="text-primary hover:underline"
            >
              https://doi.org/10.21105/joss.05581
            </a>
          </p>
          {/* eslint-enable i18next/no-literal-string */}
          <p className="mt-3 text-sm text-muted-foreground">
            <Trans
              i18nKey="about.citation.version"
              defaults="To cite a specific version of the software, use the archived release on Zenodo: <doi/>"
              components={{
                doi: (
                  <a
                    href="https://doi.org/10.5281/zenodo.7223363"
                    className="text-primary hover:underline"
                  >
                    https://doi.org/10.5281/zenodo.7223363
                  </a>
                ),
              }}
            />
          </p>
          <p className="mt-3 text-sm text-muted-foreground">
            <Trans
              i18nKey="about.citation.models"
              defaults="Citations for the individual models you used (MegaDetector, DINOv2, classification models, etc.) are available via the <details>Model details</details> link below each model in the project settings."
              components={{ details: <span className="font-medium" /> }}
            />
          </p>
        </section>

      </main>
    </div>
  );
}
