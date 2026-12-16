/**
 * The Sites filter of a control bar: the project's sites in a
 * multi-select, under the label "Sites".
 *
 * It fetches its own options, with the query every page shares, so a
 * bar only holds the picked ids.
 */

import { useQuery } from "@tanstack/react-query";
import { t } from "i18next";

import { sitesApi } from "../../api/sites";
import { useNoSiteDeployments } from "../../hooks/useNoSiteDeployments";
import { buildSiteOptions } from "../../lib/site-filter-options";
import { ControlField } from "../ui/control-bar";
import { MultiSelect } from "../ui/multi-select";

interface SitesFieldProps {
  projectId: string;
  /** Picked site ids; empty means every site. */
  value: string[];
  onChange: (siteIds: string[]) => void;
  /** Offer "(no site)" when the project has deployments without one.
   *  Off on the Map, which has nowhere to draw them. */
  includeNoSite?: boolean;
}

export function SitesField({
  projectId,
  value,
  onChange,
  includeNoSite = true,
}: SitesFieldProps) {
  const { data: sites } = useQuery({
    queryKey: ["sites", projectId],
    queryFn: () => sitesApi.list(projectId),
    enabled: !!projectId,
  });
  const { data: noSite } = useNoSiteDeployments(projectId);

  return (
    <ControlField label={t("common.sites", "Sites")}>
      <MultiSelect
        options={buildSiteOptions(sites, includeNoSite ? (noSite?.count ?? 0) : 0)}
        value={value}
        onChange={onChange}
        placeholder={t("sites.field.all", "All sites")}
        searchPlaceholder={t("sites.field.search", "Search sites...")}
        emptyMessage={t("sites.field.none", "No sites found.")}
        summary={(n) =>
          t("sites.field.count", {
            count: n,
            defaultValue_one: "{{count}} site",
            defaultValue_other: "{{count}} sites",
          })
        }
      />
    </ControlField>
  );
}
