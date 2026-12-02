/**
 * A model that is not ready, and what its setup will do: the name and one
 * line such as "Needs weights and environment". Shared by every window
 * that asks before a download, so the wording is the same everywhere.
 */

export interface ModelNeedsInfo {
  needs_weights: boolean;
  needs_env: boolean;
}

function describeNeeds(needs: ModelNeedsInfo): string {
  if (needs.needs_weights && needs.needs_env) return "Needs weights and environment";
  if (needs.needs_weights) return "Needs weights";
  if (needs.needs_env) return "Needs environment";
  return "Needs setup";
}

interface ModelNeedsProps {
  name: string;
  emoji: string;
  needs: ModelNeedsInfo;
}

export function ModelNeeds({ name, emoji, needs }: ModelNeedsProps) {
  return (
    <div className="min-w-0 flex-1">
      <div className="truncate text-sm font-medium">
        <span aria-hidden="true">{emoji}</span> {name}
      </div>
      <div className="text-xs text-muted-foreground">{describeNeeds(needs)}</div>
    </div>
  );
}
