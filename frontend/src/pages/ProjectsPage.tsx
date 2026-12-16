/**
 * Projects list page.
 *
 * Following DEVELOPERS.md principles:
 * - Type hints everywhere
 * - Simple, clear structure
 */

import { t } from "i18next";
import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Trans } from "react-i18next";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Plus, MoreVertical, Pencil, Copy, Trash2, ImageIcon } from "lucide-react";
import { projectsApi, type ProjectWithStats } from "../api/projects";
import { modelsApi } from "../api/models";
import { ModelSelectValue } from "../components/models/ModelSelectValue";
import { toApiModelId } from "../lib/model-id";
import { logger } from "../lib/logger";
import { API_BASE_URL } from "../lib/api-client";
import { Button } from "../components/ui/button";
import { HomeButton } from "../components/layout/HomeButton";
import {
  Card,
  CardContent,
  CardFooter,
  CardHeader,
  CardTitle,
} from "../components/ui/card";
import { compactNumber } from "../lib/compact-number";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "../components/ui/dropdown-menu";
import { CreateProjectDialog } from "../components/projects/CreateProjectDialog";
import { DuplicateProjectDialog } from "../components/projects/DuplicateProjectDialog";
import { EditProjectDialog } from "../components/projects/EditProjectDialog";

import { DeleteProjectDialog } from "../components/projects/DeleteProjectDialog";
import { ImportPackageDialog } from "../components/projects/ImportPackageDialog";
import { modelWithoutDetector } from "../lib/box-source";

export function ProjectsPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const [createDialogOpen, setCreateDialogOpen] = useState(false);
  const [importDialogOpen, setImportDialogOpen] = useState(false);
  const [editingProject, setEditingProject] = useState<ProjectWithStats | null>(null);
  const [duplicatingProject, setDuplicatingProject] = useState<ProjectWithStats | null>(null);
  const [deletingProject, setDeletingProject] = useState<ProjectWithStats | null>(null);

  // The "New project…" and "Import bundle…" app-menu items navigate here
  // with ?new=1 / ?import=1; open the dialog and drop the param so a
  // refresh doesn't reopen it. Import has no button: it is rare, and the
  // File menu is where the guide sends people.
  useEffect(() => {
    if (searchParams.get("new") === "1") {
      setCreateDialogOpen(true);
      setSearchParams({}, { replace: true });
    } else if (searchParams.get("import") === "1") {
      setImportDialogOpen(true);
      setSearchParams({}, { replace: true });
    }
  }, [searchParams, setSearchParams]);

  const { data: projects, isLoading, error } = useQuery({
    queryKey: ["projects", "research"],
    queryFn: () => projectsApi.getProjects("research"),
  });


  const { data: detectionModels = [] } = useQuery({
    queryKey: ["models", "detection"],
    queryFn: () => modelsApi.listDetectionModels(),
  });
  const { data: classificationModels = [] } = useQuery({
    queryKey: ["models", "classification"],
    queryFn: () => modelsApi.listClassificationModels(),
  });

  // The models a card names: the detector, then the classifier when the
  // project has one. One line each, so a long name is never cut short,
  // and a project without a classifier simply shows its detector. A
  // model this install does not know reads as its id. The detector is
  // left out when the classifier runs without one (lib/box-source.ts).
  const projectModels = (project: ProjectWithStats) => {
    const classifierId = toApiModelId(project.classification_model_id);
    const classifier = classificationModels.find((m) => m.model_id === classifierId);
    const detectorId = modelWithoutDetector(classifier)
      ? null
      : project.detection_model_id;
    return [
      [detectionModels, detectorId] as const,
      [classificationModels, classifierId] as const,
    ].flatMap(([models, id]) =>
      id ? [models.find((m) => m.model_id === id) ?? { friendly_name: id }] : [],
    );
  };

  // Log errors
  if (error) {
    logger.error("Failed to load projects", { error: error.message });
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-background to-muted">
      {/* Header sits above <main> (relative z-40) so it never paints
          behind the project cards. */}
      <header className="relative z-40 border-b bg-card/80 backdrop-blur-sm">
        <div className="mx-auto max-w-7xl px-4 py-3 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <HomeButton />
              <img
                src="/branding/logo-mark.png"
                alt="AddaxAI"
                className="h-12 w-12 shrink-0"
              />
              <div>
                <h1 className="text-2xl font-bold tracking-tight">
                  {t("projects.page.title", "Projects")}
                </h1>
                <p className="text-sm text-muted-foreground">
                  {t("projects.page.subtitle", "Manage wildlife monitoring projects")}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Button
                onClick={() => {
                  logger.info("User clicked New Project button");
                  setCreateDialogOpen(true);
                }}
              >
                <Plus className="h-4 w-4" />
                {t("projects.page.new", "New project")}
              </Button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        {isLoading ? (
          <div className="text-center text-muted-foreground">
            {t("projects.page.loading", "Loading projects...")}
          </div>
        ) : projects && projects.length > 0 ? (
          <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
            {projects.map((project: ProjectWithStats) => (
              <Card
                key={project.id}
                className="transition-shadow hover:shadow-lg cursor-pointer"
                onClick={() => {
                  logger.info(`User navigated to project: ${project.name}`, {
                    projectId: project.id,
                  });
                  // Land on the index route; ProjectIndexRoute then
                  // redirects to Dashboard or Analyses based on whether
                  // the project has any files yet.
                  navigate(`/projects/${project.id}`);
                }}
              >
                <div className="relative">
                  {project.thumbnail_path ? (
                    <div className="aspect-video overflow-hidden rounded-t-lg">
                      <img
                        src={`${API_BASE_URL}/api/projects/${project.id}/thumbnail?v=${project.updated_at_utc}`}
                        alt={project.name}
                        className="h-full w-full object-cover"
                        loading="lazy"
                      />
                    </div>
                  ) : (
                    <div className="aspect-video rounded-t-lg bg-gradient-to-br from-muted to-border flex items-center justify-center">
                      <ImageIcon className="h-10 w-10 text-muted-foreground/50" />
                    </div>
                  )}
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="secondary"
                        size="icon"
                        className="absolute top-2 right-2 h-7 w-7 rounded-full opacity-80 hover:opacity-100"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <MoreVertical className="h-4 w-4" />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                      <DropdownMenuItem
                        onClick={(e) => {
                          e.stopPropagation();
                          logger.info(`User opened edit dialog for project: ${project.name}`);
                          setEditingProject(project);
                        }}
                      >
                        <Pencil className="h-4 w-4 mr-2" />
                        {t("common.edit", "Edit")}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        onClick={(e) => {
                          e.stopPropagation();
                          logger.info(`User opened duplicate dialog for project: ${project.name}`);
                          setDuplicatingProject(project);
                        }}
                      >
                        <Copy className="h-4 w-4 mr-2" />
                        {t("projects.page.duplicate", "Duplicate")}
                      </DropdownMenuItem>
                      <DropdownMenuItem
                        onClick={(e) => {
                          e.stopPropagation();
                          logger.info(`User opened delete dialog for project: ${project.name}`);
                          setDeletingProject(project);
                        }}
                        className="text-destructive focus:text-destructive"
                      >
                        <Trash2 className="h-4 w-4 mr-2" />
                        {t("common.delete", "Delete")}
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </div>
                <CardHeader className="pb-3">
                  <CardTitle>{project.name}</CardTitle>
                </CardHeader>
                <div className="border-t border-border/50 mx-6 mb-3" />
                <CardContent className="space-y-3 pb-3">
                  {project.description && (
                    <>
                      <p className="text-sm text-muted-foreground line-clamp-4">
                        {project.description}
                      </p>
                      <div className="border-t border-border/50" />
                    </>
                  )}

                  <div className="space-y-1 text-sm text-muted-foreground">
                    {projectModels(project).map((model) => (
                      <p key={model.friendly_name} className="flex">
                        <ModelSelectValue model={model} />
                      </p>
                    ))}
                  </div>
                </CardContent>
                <div className="border-t border-border/50 mx-6" />
                <CardFooter className="pt-3 pb-4 px-6">
                  <p className="text-xs text-muted-foreground">
                    {t("projects.card.files", {
                      count: project.file_count,
                      number: compactNumber(project.file_count),
                      defaultValue_one: "{{number}} file",
                      defaultValue_other: "{{number}} files",
                    })}
                    {" · "}
                    {t("projects.card.observations", {
                      count: project.observation_count,
                      number: compactNumber(project.observation_count),
                      defaultValue_one: "{{number}} observation",
                      defaultValue_other: "{{number}} observations",
                    })}
                    {" · "}
                    {t("projects.card.deployments", {
                      count: project.deployment_count,
                      number: compactNumber(project.deployment_count),
                      defaultValue_one: "{{number}} deployment",
                      defaultValue_other: "{{number}} deployments",
                    })}
                    {" · "}
                    {t("projects.card.trapNights", {
                      count: project.trap_nights,
                      number: compactNumber(project.trap_nights),
                      defaultValue_one: "{{number}} trap night",
                      defaultValue_other: "{{number}} trap nights",
                    })}
                  </p>
                </CardFooter>
              </Card>
            ))}
          </div>
        ) : (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-12">
              <p className="max-w-md text-center text-muted-foreground">
                <Trans
                  i18nKey="projects.page.empty"
                  defaults="There are no projects yet. <create>Click here</create> to create your first one."
                  components={{
                    create: (
                      <button
                        type="button"
                        onClick={() => setCreateDialogOpen(true)}
                        className="font-medium text-primary hover:underline"
                      />
                    ),
                  }}
                />
              </p>
            </CardContent>
          </Card>
        )}
      </main>

      <CreateProjectDialog
        open={createDialogOpen}
        onOpenChange={setCreateDialogOpen}
      />

      <ImportPackageDialog
        open={importDialogOpen}
        onOpenChange={setImportDialogOpen}
      />

      <DuplicateProjectDialog
        open={!!duplicatingProject}
        onOpenChange={(open) => !open && setDuplicatingProject(null)}
        source={duplicatingProject}
      />

      {editingProject && (
        <EditProjectDialog
          project={editingProject}
          open={!!editingProject}
          onOpenChange={(open) => !open && setEditingProject(null)}
        />
      )}

      <DeleteProjectDialog
        project={deletingProject}
        open={!!deletingProject}
        onOpenChange={(open) => !open && setDeletingProject(null)}
      />
    </div>
  );
}
