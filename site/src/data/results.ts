export const paper = {
  title: "Teaching a small image model the names and parts of Nepali dress",
  author: "Prashansa Tuladhar",
  date: "December 2026",
  month: "2026-12",
  description: "A study of garment names, visible dress parts and the limits of blind image ratings in a Nepali dress generator.",
  repo: "https://github.com/Prasha0x0/nepali-dress-lora",
  pdf: "/paper/nepali-dress-paper.pdf",
} as const;

export const trainingSet = {
  status: "Processed training split used for SD 1.5 v1 and v2",
  total: 768,
  kaggleImages: 858,
  kaggleLabels: 24,
  rows: [
    { dress: "Newar", photos: 507 },
    { dress: "Tharu", photos: 189 },
    { dress: "Dhaka topi", photos: 31 },
    { dress: "Chaubandi Cholo", photos: 18 },
    { dress: "Gunyu Cholo", photos: 17 },
    { dress: "Daura Suruwal", photos: 6 },
    { dress: "Sari with Dhaka cholo", photos: 0 },
    { dress: "Gurung", photos: 0 },
    { dress: "Sherpa", photos: 0 },
    { dress: "Limbu", photos: 0 },
  ],
} as const;

export const training = {
  status: "Completed SD 1.5 rounds, through v2",
  base: "Stable Diffusion 1.5",
  unetRank: 8,
  targets: ["to_q", "to_k", "to_v", "to_out.0"],
  modules: 128,
  parametersMillions: 1.59,
  verifiedTensors: 256,
  encoderRank: 8,
  unetRate: 1e-4,
  encoderRate: 5e-5,
  steps: 1500,
  accumulation: 4,
  minSnrGamma: 5,
  checkpointEvery: 250,
  v1MinutesT4: 35,
  v2MinutesT4: 85,
  square: "512 × 512",
  portrait: "512 × 768",
  portraitGroup: 461,
  reviewed: { total: 135, wraps: 43, fullLength: 17, group: 53, cropped: 15, dance: 7 },
  sampledWomen: 60,
  sampledViewsPct: 20,
  trainablePrecision: "fp32",
  mixedPrecision: "fp16",
  schedule: "cosine with warm-up",
} as const;

export const v1 = {
  status: "First SD 1.5 round, Stage 6 blind review",
  pairs: 30,
  winsOverOriginal: 24,
  pOriginal: "< 0.0001",
  pBase: 0.68,
  rows: [
    { model: "Base SD 1.5", clip: 28.2, categoryPct: 60.0, similarity: 0.742, score: 2.27 },
    { model: "Original Nepal LoRA", clip: 26.0, categoryPct: 53.3, similarity: 0.618, score: 1.37 },
    { model: "Continued training (v1)", clip: 29.5, categoryPct: 73.3, similarity: 0.752, score: 2.24 },
  ],
} as const;

export const v2 = {
  status: "SD 1.5 retraining report, 12 December 2026",
  scale: [1, 5],
  raters: 3,
  target: 4.0,
  test1Seeds: 8,
  test2Seeds: 6,
  strength: 1.0,
  guidance: 9,
  steps: 30,
  agreement1: [0.88, 0.91],
  agreement2: [0.79, 0.89],
  promptTuningBest: 2.92,
  promptTuningStrength: 2.0,
  threshold: 3.5,
  reachedThresholdPct: 88,
  clearDrop: 0.25,
  clearDropP: 0.05,
  paired: [
    { category: "Newar", difference: 1.54, p: 0.008 },
    { category: "None", difference: 0.75, p: 0.016 },
  ],
  // The paired differences in both tests come directly from the report.
  // Displayed means there have already been rounded.
  rows: [
    { setting: "Newar, v1", score: 2.42, borderPct: 38, genericPct: 75, quality: 3.46 },
    { setting: "Newar, v2 final ×1.0", score: 3.96, borderPct: 100, genericPct: 0, quality: 3.75 },
    { setting: "Newar, v2 final ×1.25", score: 3.83, borderPct: 75, genericPct: 0, quality: 3.21 },
    { setting: "Newar, v2 step 1000 ×1.0", score: 3.92, borderPct: 100, genericPct: 0, quality: 3.54 },
    { setting: "None, v1", score: 1.12, borderPct: 0, genericPct: 100, quality: 3.50 },
    { setting: "None, v2 final ×1.0", score: 1.88, borderPct: 0, genericPct: 88, quality: 3.38 },
    { setting: "None, v2 final ×1.25", score: 2.58, borderPct: 12, genericPct: 38, quality: 3.04 },
    { setting: "Square, Newar, v2", score: 2.83, borderPct: 38, genericPct: 25, quality: 3.83 },
    { setting: "Square, none, v2", score: 1.46, borderPct: 0, genericPct: 100, quality: 3.33 },
  ],
  selectedImages: {
    status: "Selected README examples, individual images rated in the v2 study",
    chaubandi: 4.0,
    gunyu: 4.0,
  },
} as const;

export const dresses = {
  status: "SD 1.5 v2 Test 2, Stage 6 prompts",
  rows: [
    { dress: "Newar (Haku Patasi)", v1: 2.78, v2: 4.17, difference: 1.39, p: 0.062 },
    { dress: "Chaubandi Cholo", v1: 2.06, v2: 3.06, difference: 1.00, p: 0.031 },
    { dress: "Gunyu Cholo", v1: 2.17, v2: 3.00, difference: 0.83, p: 0.156 },
    { dress: "Dhaka topi", v1: 1.44, v2: 2.06, difference: 0.61, p: 0.188 },
    { dress: "Tharu", v1: 2.56, v2: 3.00, difference: 0.44, p: 0.125 },
    { dress: "Daura Suruwal", v1: 2.44, v2: 2.17, difference: -0.28, p: 0.375 },
  ],
  all: { v1: 2.24, v2: 2.91, difference: 0.67, genericPct: [61, 31], allPartsPct: [3, 31] },
} as const;

interface BenchmarkRow {
  id: "sd15_v2" | "sd15_v2_hyper8" | "klein4b" | "zimage_turbo";
  setup: string;
  score: number;
  quality: number;
  allPartsPct: number;
  genericPct: number;
  t4Seconds: number | null;
  l4Seconds: number;
  peakGiB: number;
  difference: number | null;
  wins: number | null;
  losses: number | null;
  ties: number | null;
  p: number | null;
  steps: number;
  guidance: number;
  size: string;
}

export const benchmark = {
  status: "Blind benchmark, 13 December 2026. Newer bases received no project training.",
  seeds: [11, 22, 33],
  prompts: 7,
  perSetup: 21,
  images: 84,
  agreement: [0.87, 0.94],
  comparisons: 3,
  displaySize: training.portrait,
  rows: [
    { id: "sd15_v2", setup: "Standard", score: 2.68, quality: 3.02, allPartsPct: 25, genericPct: 32, t4Seconds: 7.0, l4Seconds: 3.1, peakGiB: 2.9, difference: null, wins: null, losses: null, ties: null, p: null, steps: v2.steps, guidance: v2.guidance, size: training.portrait },
    { id: "sd15_v2_hyper8", setup: "Fast", score: 3.03, quality: 3.10, allPartsPct: 37, genericPct: 22, t4Seconds: 2.5, l4Seconds: 1.2, peakGiB: 3.0, difference: 0.35, wins: 10, losses: 1, ties: 10, p: 0.005, steps: 8, guidance: 5, size: training.portrait },
    { id: "klein4b", setup: "FLUX.2 klein 4B", score: 3.22, quality: 4.00, allPartsPct: 48, genericPct: 33, t4Seconds: 20.9, l4Seconds: 16.3, peakGiB: 7.8, difference: 0.54, wins: 8, losses: 6, ties: 7, p: 0.11, steps: 4, guidance: 1, size: "768 × 1152" },
    { id: "zimage_turbo", setup: "Z-Image Turbo", score: 3.49, quality: 4.05, allPartsPct: 52, genericPct: 17, t4Seconds: null, l4Seconds: 28.5, peakGiB: 11.9, difference: 0.81, wins: 14, losses: 1, ties: 6, p: 0.001, steps: 9, guidance: 0, size: "768 × 1152" },
  ] as const satisfies readonly BenchmarkRow[],
} as const;

export const prompts = {
  status: "December benchmark, means across seeds and blind raters",
  rows: [
    { prompt: "Haku Patasi test", sd15_v2: 4.00, sd15_v2_hyper8: 4.00, klein4b: 3.56, zimage_turbo: 4.00 },
    { prompt: "Newar (Haku Patasi)", sd15_v2: 3.78, sd15_v2_hyper8: 4.11, klein4b: 4.00, zimage_turbo: 4.00 },
    { prompt: "Chaubandi Cholo", sd15_v2: 2.33, sd15_v2_hyper8: 2.67, klein4b: 2.00, zimage_turbo: 2.78 },
    { prompt: "Gunyu Cholo", sd15_v2: 2.56, sd15_v2_hyper8: 3.44, klein4b: 2.00, zimage_turbo: 3.00 },
    // The supplied row repeated zimage_turbo. Keep its final value, as in JavaScript.
    { prompt: "Tharu", sd15_v2: 2.67, sd15_v2_hyper8: 3.00, klein4b: 3.00, zimage_turbo: 4.11 },
    { prompt: "Daura Suruwal", sd15_v2: 2.00, sd15_v2_hyper8: 2.00, klein4b: 3.67, zimage_turbo: 2.33 },
    { prompt: "Dhaka topi", sd15_v2: 1.44, sd15_v2_hyper8: 2.00, klein4b: 4.33, zimage_turbo: 4.22 },
  ],
} as const;

export const klein = {
  status: "Untrained klein against SD 1.5 v2 Fast in the December benchmark",
  difference: 0.19,
  confidencePct: 95,
  interval: [-0.33, 0.75],
  note: "The paired interval includes zero. The direction of the difference is unclear.",
} as const;

export const nextRound = {
  status: "v3 in progress. No evaluation results yet.",
  base: "FLUX.2 klein 4B",
  dresses: ["Gunyu Cholo", "Bakkhu"],
  focus: "New reference work and training photos with visible garment parts and ornaments.",
} as const;
