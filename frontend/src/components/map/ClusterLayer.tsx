/**
 * Cluster layer for the observation rate map.
 *
 * Groups nearby sites into single bubbles colored by the
 * effort-weighted rate across the cluster, and printing it in the
 * user's rate unit like the legend beside it. Clicking a cluster
 * zooms in to reveal the individual site markers.
 */

import chroma from "chroma-js";
import L from "leaflet";
import MarkerClusterGroup from "react-leaflet-cluster";

import type { ObservationRateMapFeature } from "../../api/statistics";
import { getRateColor, type RateRamp } from "../../lib/heat-color-scale";
import { formatRateShort, rateValue } from "../../lib/trap-night-rate";
import { SiteMarker } from "./SiteMarker";

interface ClusterLayerProps {
  sites: ObservationRateMapFeature[];
  maxRate: number;
  ramp: RateRamp;
}

// @types/leaflet.markercluster isn't installed; type only the bit we use.
type MarkerCluster = { getAllChildMarkers: () => L.CircleMarker[] };

export function ClusterLayer({ sites, maxRate, ramp }: ClusterLayerProps) {
  // Index by coordinate so the cluster icon can look up member features.
  const coordsToFeature = new Map<string, ObservationRateMapFeature>();
  for (const s of sites) {
    coordsToFeature.set(`${s.latitude},${s.longitude}`, s);
  }

  const createClusterCustomIcon = (cluster: MarkerCluster) => {
    const markers = cluster.getAllChildMarkers();
    let totalObs = 0;
    let totalNights = 0;

    for (const marker of markers) {
      const latlng = (marker as L.CircleMarker).getLatLng();
      const feature = coordsToFeature.get(`${latlng.lat},${latlng.lng}`);
      if (feature) {
        totalObs += feature.observation_count;
        totalNights += feature.trap_nights;
      }
    }

    // The colour scale is per 100 trap nights whatever the unit, like the
    // sites' own `rate_per_100`. The number is in the user's unit.
    const hasEffort = totalNights > 0;
    const ratePer100 = hasEffort ? rateValue(totalObs, totalNights, "hundred") : 0;
    const color = getRateColor(ratePer100, maxRate, ramp);
    const text = hasEffort ? formatRateShort(rateValue(totalObs, totalNights)) : "0";
    // Clusters made entirely of zero-observation sites render hollow
    // (transparent fill, dashed border, grey text) to stay consistent
    // with the hex + point rendering.
    const isEmpty = totalObs === 0;

    const background = isEmpty ? "transparent" : color;
    // The number must read on either end of a ramp: dark on a light
    // fill, white on a dark one.
    const onLight = isEmpty || chroma(color).luminance() > 0.4;
    const textColor = isEmpty ? "#555555" : onLight ? "#1a1a1a" : "white";
    const textShadow = onLight ? "none" : "0 0 2px rgba(0,0,0,0.5)";

    return L.divIcon({
      // eslint-disable-next-line i18next/no-literal-string -- HTML around a number
      html: `<div style="
        background-color: ${background};
        width: 40px;
        height: 40px;
        border-radius: 50%;
        border: 2px solid #555555;
        display: flex;
        align-items: center;
        justify-content: center;
        color: ${textColor};
        font-weight: bold;
        font-size: ${text.length > 4 ? 11 : 14}px;
        text-shadow: ${textShadow};
      ">${text}</div>`,
      className: "custom-cluster-icon",
      iconSize: L.point(40, 40, true),
    });
  };

  return (
    <MarkerClusterGroup
      iconCreateFunction={createClusterCustomIcon}
      maxClusterRadius={50}
      spiderfyOnMaxZoom={true}
      showCoverageOnHover={false}
      zoomToBoundsOnClick={true}
    >
      {sites.map((feature) => (
        <SiteMarker
          key={feature.site_id}
          feature={feature}
          color={getRateColor(feature.rate_per_100, maxRate, ramp)}
        />
      ))}
    </MarkerClusterGroup>
  );
}
