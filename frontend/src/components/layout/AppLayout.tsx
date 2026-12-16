/**
 * App Layout with Sidebar
 */

import { useState } from "react";
import { Outlet, useParams } from "react-router-dom";
import { Sidebar } from "./Sidebar";
import { SidebarCollapseContext } from "./sidebar-context";
import { DeploymentHealthToast } from "./DeploymentHealthToast";
import { RouteErrorBoundary } from "./RouteErrorBoundary";
import { ModelSetupRequiredDialog } from "../models/ModelSetupRequiredDialog";
import { DistanceRunModal } from "../deployments/DistanceRunModal";
import { cn } from "../../lib/utils";
import { useLabelColors } from "../../hooks/useLabelColors";

const COLLAPSE_KEY = "addaxai:sidebar-collapsed";

export function AppLayout() {
  const { projectId } = useParams<{ projectId: string }>();
  // Species colours for every page under this project.
  useLabelColors(projectId);
  // Collapsed = icon-only rail. Persisted so the choice sticks across
  // reloads. Owned here (not in Sidebar) because the content margin has
  // to track the rail width.
  const [collapsed, setCollapsed] = useState<boolean>(
    () => localStorage.getItem(COLLAPSE_KEY) === "true",
  );
  const toggleCollapsed = () => {
    setCollapsed((prev) => {
      const next = !prev;
      localStorage.setItem(COLLAPSE_KEY, String(next));
      return next;
    });
  };

  return (
    <div className="flex min-h-screen">
      <Sidebar collapsed={collapsed} onToggleCollapsed={toggleCollapsed} />
      {/* Margins track the rail widths in Sidebar.tsx. 72px, not 64px,
          so the collapsed rail's icons keep the same centre as the
          expanded one's. min-w-0 lets the page be narrower than its
          widest table, which then scrolls in its own box. */}
      <main
        className={cn(
          "min-w-0 flex-1 bg-gradient-to-br from-background to-muted transition-[margin] duration-200",
          collapsed ? "ml-[72px]" : "ml-64",
        )}
      >
        {/* No breadcrumb here: the sidebar already shows the project
            name and a "Back to projects" link. The logo links Home. */}
        <SidebarCollapseContext.Provider value={collapsed}>
          <RouteErrorBoundary>
            <Outlet />
          </RouteErrorBoundary>
        </SidebarCollapseContext.Provider>
      </main>
      <DeploymentHealthToast />
      {projectId && <ModelSetupRequiredDialog projectId={projectId} />}
      {/* Here, not on the Deployments page, so a running distance run
          blocks every project page, also after a reload. */}
      {projectId && <DistanceRunModal projectId={projectId} />}
    </div>
  );
}
