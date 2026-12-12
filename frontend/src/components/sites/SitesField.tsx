/**
 * The Sites filter of a control bar: the project's sites in a
 * multi-select, under the label "Sites".
 *
 * It fetches its own options, with the query every page shares, so a
 * bar only holds the picked ids.
 */

import { useQuery } from "@tanstack/react-query";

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
    <ControlField label="Sites">
      <MultiSelect
        options={buildSiteOptions(sites, includeNoSite ? (noSite?.count ?? 0) : 0)}
        value={value}
        onChange={onChange}
        placeholder="All sites"
        searchPlaceholder="Search sites..."
        emptyMessage="No sites found."
        summary={(n) => `${n} site${n > 1 ? "s" : ""}`}
      />
    </ControlField>
  );
}
