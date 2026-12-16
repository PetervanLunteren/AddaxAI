/**
 * Model Info Sheet Component
 *
 * Displays detailed information about a detection, classification, or embedding
 * model in a slide-out drawer from the right.
 */

import { t } from "i18next";
import { useState } from "react";
import { Trans } from "react-i18next";
import { useQuery } from "@tanstack/react-query";
import { ExternalLink } from "lucide-react";
import { modelsApi } from "@/api/models";
import { formatVersion, satisfiesMinVersion } from "@/lib/version";
import { className } from "@/lib/class-name";
import { formatLocale } from "@/lib/locale";
import { useAppVersion } from "@/hooks/useAppVersion";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Separator } from "@/components/ui/separator";
import { AGPL_LICENCE_URL, runsOnUltralytics } from "../../lib/agpl";

// The catalog's `domain` values, in words. The same values key the
// track post-filter (backend `app/ml/track_filter.py`).
const DOMAIN_LABELS: Record<string, string> = {
  camera_trap: t("models.info.cameraTrap", "Camera trap footage"),
  underwater: t("models.info.underwater", "Underwater footage"),
};

/** "2026-03" as "March 2026". Anything else is shown as it is. */
function formatReleaseMonth(value: string): string {
  const match = /^(\d{4})-(\d{2})$/.exec(value);
  if (!match) return value;
  const month = Number(match[2]);
  if (month < 1 || month > 12) return value;
  return new Date(Date.UTC(Number(match[1]), month - 1, 1)).toLocaleDateString(formatLocale(), {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

interface ModelInfoSheetProps {
  modelId: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function ModelInfoSheet({ modelId, open, onOpenChange }: ModelInfoSheetProps) {
  // URLs that did not load; a broken picture is dropped, not shown. The
  // set is cleared when the sheet closes, so a picture that failed once
  // (a network hiccup) gets another try the next time any model is
  // opened. The settings page reuses one sheet for three selects, which
  // is why the reset is tied to closing and not to the component's life.
  const [failedImages, setFailedImages] = useState<Set<string>>(new Set());
  const handleOpenChange = (next: boolean) => {
    if (!next) setFailedImages(new Set());
    onOpenChange(next);
  };
  // Fetch all classification models to find the selected one
  const { data: classificationModels } = useQuery({
    queryKey: ["models", "classification"],
    queryFn: () => modelsApi.listClassificationModels(),
    enabled: open && !!modelId,
  });

  // Fetch all detection models
  const { data: detectionModels } = useQuery({
    queryKey: ["models", "detection"],
    queryFn: () => modelsApi.listDetectionModels(),
    enabled: open && !!modelId,
  });

  // Fetch all embedding models
  const { data: embeddingModels } = useQuery({
    queryKey: ["models", "embedding"],
    queryFn: () => modelsApi.listEmbeddingModels(),
    enabled: open && !!modelId,
  });

  // Find the selected model
  const model = [...(classificationModels || []), ...(detectionModels || []), ...(embeddingModels || [])].find(
    (m) => m.model_id === modelId
  );

  // A classifier's classes live in its taxonomy.csv; a detector's in
  // the catalog (`classes`), so the taxonomy is only asked for a
  // classifier (the endpoint answers 400 for a detector).
  const { data: taxonomy } = useQuery({
    queryKey: ["taxonomy", modelId],
    queryFn: () => modelsApi.getTaxonomy(modelId!),
    enabled: open && !!modelId && modelId !== "none" && model?.type === "classification",
  });

  const currentVersion = useAppVersion();

  if (!model) return null;

  const exampleImages = model.example_images.filter((image) => !failedImages.has(image.url));

  const classList =
    model.type === "detection" ? model.classes ?? [] : taxonomy?.all_classes ?? [];

  // Normalize class names: remove underscores, all lowercase
  const formatClassName = (name: string) => {
    // Replace underscores with spaces and make lowercase
    const shown = model.type === "detection" ? className(name) : name;
    return shown.replace(/_/g, " ").toLowerCase();
  };

  // Format the classes with sentence case (only the first letter capitalized).
  // Long lists (SpeciesNet has 2000+) are truncated to keep the panel readable;
  // the full count stays in the heading.
  const MAX_CLASSES_SHOWN = 100;
  const classNames = classList.map(formatClassName);
  const visibleClassList = classNames.slice(0, MAX_CLASSES_SHOWN).join(", ");
  const sentenceCased = visibleClassList.length > 0
    ? visibleClassList.charAt(0).toUpperCase() + visibleClassList.slice(1)
    : "";
  const remainingClasses = classNames.length - Math.min(classNames.length, MAX_CLASSES_SHOWN);
  const formattedClasses =
    remainingClasses > 0 ? t("models.info.moreClasses", "{{classes}} … +{{number}} more", { classes: sentenceCased, number: remainingClasses }) : sentenceCased;

  return (
    <Sheet open={open} onOpenChange={handleOpenChange}>
      <SheetContent className="scroll-shade w-full sm:max-w-xl overflow-y-auto">
        <SheetHeader>
          <SheetTitle className="flex items-center gap-2 text-xl">
            <span className="text-2xl">{model.emoji}</span>
            {model.friendly_name}
          </SheetTitle>
          <SheetDescription>
            {model.type === "detection" ? t("models.info.detection", "Detection model") : model.type === "embedding" ? t("models.info.embedding", "Embedding model") : t("models.info.classification", "Classification model")}
          </SheetDescription>
        </SheetHeader>

        <div className="mt-6 space-y-6">
          {/* Description */}
          <div>
            <h3 className="text-sm font-semibold mb-2">{t("models.info.description", "Description")}</h3>
            <p className="text-sm text-muted-foreground leading-relaxed">{model.description}</p>
          </div>

          {/* Sample training images, each with its credit. URLs from the
              manifest, so they need the network; one that does not load is
              dropped, and the block goes when none is left. */}
          {exampleImages.length > 0 && (
            <div>
              <h3 className="text-sm font-semibold mb-2">{t("models.info.trainingImages", "Training images")}</h3>
              <div className="grid grid-cols-2 gap-2">
                {exampleImages.map((image) => (
                  <figure key={image.url}>
                    <img
                      src={image.url}
                      alt={t("models.info.trainingImage", "Training image for {{model}}", { model: model.friendly_name })}
                      className="w-full rounded-md border object-cover aspect-[4/3]"
                      onError={() =>
                        setFailedImages((prev) => new Set(prev).add(image.url))
                      }
                    />
                    <figcaption className="mt-1 text-xs text-muted-foreground">
                      {image.credit}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          )}

          <Separator />

          {/* Embedding specs (for embedding models) */}
          {model.type === "embedding" && model.embedding_dim && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.specifications", "Specifications")}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">
                  {t("models.info.dimensions", "{{number}}-dimensional feature vectors", { number: model.embedding_dim })}
                </p>
              </div>
              <Separator />
            </>
          )}

          {/* Classes: what a detector finds, or what a classifier can name */}
          {classList.length > 0 && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">
                  {t("models.info.classes", "Classes ({{number}})", { number: classList.length })}
                </h3>
                <p className="text-sm text-muted-foreground leading-relaxed">{formattedClasses}</p>
              </div>
              <Separator />
            </>
          )}

          {/* Made for: the footage a detector was trained on */}
          {model.domain && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.madeFor", "Made for")}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">
                  {DOMAIN_LABELS[model.domain] ?? model.domain}
                </p>
              </div>
              <Separator />
            </>
          )}

          {/* Released: the month the developer published this version */}
          {model.release_date && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.released", "Released")}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">
                  {formatReleaseMonth(model.release_date)}
                </p>
              </div>
              <Separator />
            </>
          )}

          {/* Developer */}
          {model.developer && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.developer", "Developer")}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">{model.developer}</p>
              </div>
              <Separator />
            </>
          )}

          {/* Owner (if different from developer) */}
          {model.owner && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.owner", "Owner")}</h3>
                <p className="text-sm text-muted-foreground leading-relaxed">{model.owner}</p>
              </div>
              <Separator />
            </>
          )}

          {/* More Information */}
          {model.info_url && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.moreInformation", "More information")}</h3>
                <a
                  href={model.info_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-primary hover:opacity-80 underline flex items-center gap-1"
                >
                  {model.info_url}
                  <ExternalLink className="h-3 w-3" />
                </a>
              </div>
              <Separator />
            </>
          )}

          {/* Citation */}
          {model.citation && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.citation", "Citation")}</h3>
                <a
                  href={model.citation}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-primary hover:opacity-80 underline flex items-center gap-1"
                >
                  {model.citation}
                  <ExternalLink className="h-3 w-3" />
                </a>
              </div>
              <Separator />
            </>
          )}

          {/* License */}
          {model.license && (
            <>
              <div>
                <h3 className="text-sm font-semibold mb-2">{t("models.info.license", "License")}</h3>
                <a
                  href={model.license}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-primary hover:opacity-80 underline flex items-center gap-1"
                >
                  {model.license}
                  <ExternalLink className="h-3 w-3" />
                </a>
                {runsOnUltralytics(model) && (
                  <a
                    href={AGPL_LICENCE_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-1 text-xs text-muted-foreground hover:opacity-80 underline flex items-center gap-1"
                  >
                    {t("models.info.runsOnUltralytics", "Runs on ultralytics (AGPL-3.0)")}
                    <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
              <Separator />
            </>
          )}

          {/* Version Requirement */}
          {model.min_app_version && currentVersion && (
            <div>
              <h3 className="text-sm font-semibold mb-2">{t("models.info.versionTitle", "Version requirement")}</h3>
              <p className="text-sm text-muted-foreground leading-relaxed">
                {(() => {
                  // Numeric comparison, not string comparison: "7.0.10"
                  // sorts below "7.0.9" character by character, which
                  // would tell users on a new enough build to update.
                  // An unparseable version counts as not meeting the
                  // requirement, so we never claim a version is fine
                  // when we could not actually check it.
                  const meetsRequirement =
                    satisfiesMinVersion(
                      currentVersion,
                      model.min_app_version
                    ) === true;
                  return (
                    <>
                      {t("models.info.versions", "Minimum AddaxAI version required is {{required}}, while your current version is {{current}}.", {
                        required: formatVersion(model.min_app_version),
                        current: formatVersion(currentVersion),
                      })}{" "}
                      {meetsRequirement ? (
                        <span>{t("models.info.versionOk", "You're good to go.")}</span>
                      ) : (
                        <Trans
                          i18nKey="models.info.pleaseUpdate"
                          defaults="Please <update>update AddaxAI<icon/></update>."
                          components={{
                            update: (
                              <a
                                href="https://addaxdatascience.com/addaxai/#install"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-primary hover:opacity-80 underline inline-flex items-center gap-1"
                              />
                            ),
                            icon: <ExternalLink className="h-3 w-3" />,
                          }}
                        />
                      )}
                    </>
                  );
                })()}
              </p>
            </div>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
