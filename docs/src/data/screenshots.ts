// Screenshot manifest for the landing page and docs.
//
// Every app screenshot is a link, never a file in the repo: a retaken
// screenshot would otherwise stay in git history for good. To add or update
// one, upload the image to GitHub (drag it into an issue or comment you
// keep), and put the link it gives here. Only images the site itself needs
// (logo, favicon, home page background, the placeholder below) live in
// static/img. See docs/README.md.
//
// A src starting with "http" is used as-is; a local path is served from
// /static (see AppShot). Shots are 1440 px wide at 2x, light theme,
// expanded sidebar.

export interface Shot {
  src: string;
  alt: string;
}

export const shots: Record<string, Shot> = {
  appHome: {
    src: "https://github.com/user-attachments/assets/a05a96a1-a6f0-4282-b335-ab287633f159",
    alt: "AddaxAI start screen with the two ways to work",
  },
  projects: {
    src: "https://github.com/user-attachments/assets/af461130-0350-4e2d-bf1f-70f29ab7fe57",
    alt: "Projects overview with photo thumbnails and summary counts",
  },
  dashboard: {
    src: "https://github.com/user-attachments/assets/bf57c226-c22c-4c8a-8fa9-04b7be01c07e",
    alt: "Project dashboard: species counts, a season-long trend, and day and night activity",
  },
  verify: {
    src: "https://github.com/user-attachments/assets/a6779c79-26c3-438f-a6aa-3e8eacd148cc",
    alt: "Review grid with similar animals grouped, several selected, and the relabel action bar",
  },
  verifyOddOneOut: {
    src: "https://github.com/user-attachments/assets/feeecc89-249b-4920-95e9-4d72fb452c25",
    alt: "Similar animals grouped together, with two differently coloured labels standing out as likely mistakes",
  },
  verifyOddOneOutSelected: {
    src: "https://github.com/user-attachments/assets/7204e57b-ba75-44cc-a87e-4472fc15db6c",
    alt: "The two odd labels selected, ready to be corrected in one action",
  },
  verifyEmpties: {
    src: "https://github.com/user-attachments/assets/db85c46c-0206-4252-98b8-ebc999787fcf",
    alt: "The Empties tab: one tile per file where the AI found nothing, with three selected and ready to verify",
  },
  counts: {
    src: "https://github.com/user-attachments/assets/fe6a4a2e-a192-444c-a779-d10be6095074",
    alt: "Counts page: how many animals of each species were seen per sequence",
  },
  countsEvent: {
    src: "https://github.com/user-attachments/assets/7eae918b-c39c-4222-9020-d0cf439c9a59",
    alt: "A sequence opened on the Counts page: the best frame, the film strip of the sequence below, and the count editor with a Confirm button",
  },
  pairedCameras: {
    src: "https://github.com/user-attachments/assets/3849091c-1fee-4c70-bc2c-671344ba26f1",
    alt: "The new deployment form with a station folder chosen and Paired cameras ticked",
  },
  processQueue: {
    src: "https://github.com/user-attachments/assets/f63b7bbf-e1c9-420f-beff-98e71e036938",
    alt: "Process page: a new deployment being added and five waiting in the queue",
  },
  sites: {
    src: "https://github.com/user-attachments/assets/8fb45254-3883-49c9-a82f-8f8a905e0796",
    alt: "Sites table with habitat, elevation, notes, and tags",
  },
  deployments: {
    src: "https://github.com/user-attachments/assets/1dba68ba-7266-4d9d-9489-45ffeb61d709",
    alt: "Deployments table with camera periods, notes, and tags",
  },
  export: {
    src: "https://github.com/user-attachments/assets/86bd9558-5334-47dd-9fb7-551467da8698",
    alt: "Export page with format options including Camtrap DP",
  },
  map: {
    src: "https://github.com/user-attachments/assets/ea96f53d-5738-41fe-a09c-7b9c8fc79258",
    alt: "Map of camera sites shaded by how often animals were seen",
  },
  mapSatellite: {
    src: "https://github.com/user-attachments/assets/5f9f5f8a-d420-46b3-b2ba-5443b6263a37",
    alt: "The same site map on satellite imagery, showing forest cover and terrain",
  },
  activity: {
    src: "https://github.com/user-attachments/assets/fd37694b-dfba-4788-953e-b017fa553fc1",
    alt: "Daily activity of two species compared, with the overlap coefficient",
  },
  timeline: {
    src: "https://github.com/user-attachments/assets/1ba4ecd4-b1ad-4b5e-9eea-f0e4d4e4e3fb",
    alt: "Deployment timeline showing when each camera was active",
  },
  confusionMatrix: {
    src: "https://github.com/user-attachments/assets/c8fc78c3-ee3c-45d7-a248-382ab39e179e",
    alt: "Confusion matrix comparing the AI's labels with the confirmed labels",
  },
  perClass: {
    src: "https://github.com/user-attachments/assets/7739da3f-11ee-441a-9596-5c94d3bbf59b",
    alt: "Per-species accuracy of the AI against the confirmed labels",
  },
  calibration: {
    src: "https://github.com/user-attachments/assets/030f05da-dd9f-4850-930b-aeb8bb2317d6",
    alt: "Calibration page: per label the answers so far and the score to trust it from, with one label's curve opened",
  },
  folderRun1Setup: {
    src: "https://github.com/user-attachments/assets/beb4d82a-70bc-4add-aec5-19ad251da788",
    alt: "Analyse a folder, step 1: pick the folder and the models",
  },
  folderRun2Labels: {
    src: "https://github.com/user-attachments/assets/d4fc573e-a860-4a7c-ac36-84be440fbb87",
    alt: "Analyse a folder, step 2: check the labels the AI gave",
  },
  folderRun3Counts: {
    src: "https://github.com/user-attachments/assets/71948042-9e25-4aea-92af-43afb0686372",
    alt: "Analyse a folder, step 3: check the AI's counts",
  },
  folderRun4Save: {
    src: "https://github.com/user-attachments/assets/c6bf8517-b20b-4064-b73d-4c084a9edb22",
    alt: "Analyse a folder, step 4: choose what to save",
  },
  folderRunSaved: {
    src: "https://github.com/user-attachments/assets/93a86aac-0b93-403c-b49c-b4d2b3f61775",
    alt: "Folder run finished: open the output folder, or turn it into a project",
  },
  distanceCheck: {
    src: "https://github.com/user-attachments/assets/d8a22355-3bba-4a89-b79b-24bcd4b773cf",
    alt: "Reference points, Check and save: depth map with distance lines and the error per point",
  },
  distanceLabel: {
    src: "https://github.com/user-attachments/assets/7cd1f544-e655-40d1-afca-c4f415a66ba9",
    alt: "A photo on the Labels page with a box labelled Person 83%, 16 m",
  },
};

// True when a slot has no real image wired in yet (all are live now, but the
// AppShot component still checks so a future placeholder shows its caption).
export function isPlaceholder(key: string): boolean {
  const src = shots[key]?.src;
  return !src || src.endsWith("screenshot-placeholder.svg");
}
