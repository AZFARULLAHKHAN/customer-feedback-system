import fs from "node:fs";
import path from "node:path";

export type SentimentLabel = "Negative" | "Neutral" | "Positive";

interface PortableModelArtifact {
  model_name: string;
  supports_confidence: boolean;
  labels: SentimentLabel[];
  vocab: Record<string, number>;
  idf: number[];
  classifier:
    | {
        model_type: "multinomial_nb";
        class_log_prior: number[];
        feature_log_prob: number[][];
      }
    | {
        model_type: "logistic_regression" | "linear_svm";
        bias: number[];
        weights: number[][];
      };
  trained_at: string;
  dataset_file: string;
}

const NEGATION_WORDS = new Set([
  "no",
  "nor",
  "not",
  "never",
  "neither",
  "none",
  "nothing",
  "nowhere",
  "hardly",
  "barely",
  "scarcely",
  "without",
  "cannot",
  "against",
]);

const ENGLISH_STOPWORDS = new Set(
  [
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
  ].filter((w) => !NEGATION_WORDS.has(w))
);

const NEGATION_CONTRACTIONS: Array<[RegExp, string]> = [
  [/\bcan't\b/g, "cannot"],
  [/\bwon't\b/g, "will not"],
  [/\bshan't\b/g, "shall not"],
  [/\bdon't\b/g, "do not"],
  [/\bdoesn't\b/g, "does not"],
  [/\bdidn't\b/g, "did not"],
  [/\bisn't\b/g, "is not"],
  [/\baren't\b/g, "are not"],
  [/\bwasn't\b/g, "was not"],
  [/\bweren't\b/g, "were not"],
  [/\bhaven't\b/g, "have not"],
  [/\bhasn't\b/g, "has not"],
  [/\bhadn't\b/g, "had not"],
  [/\bcouldn't\b/g, "could not"],
  [/\bwouldn't\b/g, "would not"],
  [/\bshouldn't\b/g, "should not"],
  [/\bmustn't\b/g, "must not"],
  [/\bain't\b/g, "is not"],
  [/\bn't\b/g, " not"],
];

const IRREGULAR_LEMMAS: Record<string, string> = {
  tasted: "taste", tastes: "taste", tasting: "taste",
  arrived: "arrive", arrives: "arrive", arriving: "arrive",
  ordered: "order", orders: "order", ordering: "order",
  shipped: "ship", shipping: "ship", ships: "ship",
  packaged: "package", packaging: "package", packages: "package",
  damaged: "damage", damaging: "damage",
  leaked: "leak", leaking: "leak", leaks: "leak",
  crushed: "crush", dented: "dent", broken: "break",
  spoiled: "spoil", expired: "expire", melted: "melt",
  delayed: "delay", delays: "delay",
  priced: "price", prices: "price", pricing: "price",
  refunded: "refund", refunds: "refund",
  replied: "reply", responded: "respond", ignored: "ignore",
  loved: "love", loves: "love", loving: "love",
  hated: "hate", hates: "hate",
  recommended: "recommend", recommending: "recommend",
  disappointed: "disappoint", disappointing: "disappoint",
  beans: "bean", bags: "bag", boxes: "box", jars: "jar",
  bottles: "bottle", bars: "bar", snacks: "snack", drinks: "drink",
  flavors: "flavor", flavours: "flavor", flavour: "flavor",
  ingredients: "ingredient", items: "item", products: "product",
  reviews: "review", stars: "star", days: "day", weeks: "week",
  better: "good", best: "good", worse: "bad", worst: "bad",
};

const ASPECT_KEYWORDS: Record<string, string[]> = {
  "Product Quality": [
    "quality", "taste", "flavor", "flavour", "fresh", "stale", "spoiled",
    "expired", "rotten", "broken", "defective", "damaged", "texture", "smell",
    "aroma", "ingredient", "ingredients", "delicious", "awful", "horrible",
    "soggy", "burnt", "mold", "mould", "durable", "cheaply", "authentic", "bland",
  ],
  Delivery: [
    "delivery", "shipping", "shipped", "arrived", "arrive", "late", "delayed",
    "delay", "fast", "quick", "prompt", "courier", "carrier", "tracking",
    "dispatch", "transit", "overnight", "weeks", "never arrived", "missing item",
    "wrong item",
  ],
  Packaging: [
    "packaging", "package", "packaged", "box", "bag", "seal", "sealed",
    "unsealed", "leak", "leaking", "leaked", "crushed", "dented", "torn",
    "ripped", "broken seal", "jar", "bottle", "wrapper", "wrap", "container",
    "melted", "spilled",
  ],
  Price: [
    "price", "priced", "pricing", "expensive", "overpriced", "cheap",
    "affordable", "value", "worth", "cost", "costly", "money", "deal",
    "bargain", "discount", "budget", "ripoff", "rip off", "waste of money",
  ],
  "Customer Service": [
    "customer service", "support", "seller", "vendor", "refund", "return",
    "replacement", "response", "responsive", "rude", "helpful", "unhelpful",
    "representative", "agent", "warranty", "email", "contacted",
    "communication", "resolved", "ignored",
  ],
};

const COMPLAINT_PATTERNS: Record<string, string[]> = {
  "Damaged or Poor Packaging": [
    "crushed", "dented", "leaked", "leaking", "broken seal", "unsealed",
    "torn", "ripped", "spilled", "melted", "damaged box", "poor packaging",
  ],
  "Stale, Expired, or Defective Product": [
    "stale", "expired", "spoiled", "rotten", "mold", "mould", "defective",
    "broken", "bad taste", "awful", "burnt", "soggy", "rancid",
  ],
  "Late or Missing Delivery": [
    "late", "delayed", "delay", "never arrived", "lost", "wrong item",
    "missing", "slow shipping", "took weeks",
  ],
  "Overpriced / Poor Value": [
    "overpriced", "too expensive", "not worth", "waste of money",
    "rip off", "ripoff", "way too much",
  ],
  "Unresponsive Support or Refund Issue": [
    "no refund", "refused refund", "rude", "unhelpful", "ignored",
    "no response", "terrible service", "bad customer service", "never replied",
  ],
};

function simpleLemmatize(token: string): string {
  if (token in IRREGULAR_LEMMAS) return IRREGULAR_LEMMAS[token];
  if (token.length > 4 && token.endsWith("ies")) return token.slice(0, -3) + "y";
  if (
    token.length > 4 &&
    token.endsWith("es") &&
    ["s", "x", "z", "h"].includes(token[token.length - 3])
  ) {
    return token.slice(0, -2);
  }
  if (token.length > 3 && token.endsWith("s") && !token.endsWith("ss")) {
    return token.slice(0, -1);
  }
  return token;
}

/**
 * Identical NLP normalization pipeline to backend/training/train_portable.py.
 */
export function preprocessText(text: string): string {
  if (!text || !text.trim()) return "";
  let cleaned = text
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/<[^>]+>/g, " ")
    .replace(/(https?:\/\/\S+|www\.\S+)/gi, " ")
    .replace(/\b[\w.-]+@[\w.-]+\.\w+\b/g, " ")
    .toLowerCase();

  for (const [regex, replacement] of NEGATION_CONTRACTIONS) {
    cleaned = cleaned.replace(regex, replacement);
  }

  cleaned = cleaned.replace(/[^a-z\s]/g, " ").replace(/\s+/g, " ").trim();
  if (!cleaned) return "";

  const tokens: string[] = [];
  for (const tok of cleaned.split(" ")) {
    if (tok.length < 2 && !NEGATION_WORDS.has(tok)) continue;
    if (ENGLISH_STOPWORDS.has(tok)) continue;
    tokens.push(simpleLemmatize(tok));
  }
  return tokens.join(" ");
}

function escapeRegExp(term: string): string {
  return term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function containsTerm(lowerText: string, term: string): boolean {
  const re = new RegExp(`\\b${escapeRegExp(term)}\\b`);
  return re.test(lowerText);
}

export function extractAspects(reviewText: string): string[] {
  if (!reviewText) return [];
  const lowered = reviewText.toLowerCase();
  const matched: string[] = [];
  for (const [aspect, keywords] of Object.entries(ASPECT_KEYWORDS)) {
    if (keywords.some((kw) => containsTerm(lowered, kw))) {
      matched.push(aspect);
    }
  }
  return matched;
}

export function extractComplaints(
  reviewText: string,
  sentiment: SentimentLabel,
  aspects: string[]
): string[] {
  if (sentiment === "Positive") return [];
  const lowered = reviewText.toLowerCase();
  const complaints: string[] = [];
  for (const [category, patterns] of Object.entries(COMPLAINT_PATTERNS)) {
    if (patterns.some((kw) => containsTerm(lowered, kw))) {
      complaints.push(category);
    }
  }
  if (complaints.length === 0 && sentiment === "Negative") {
    return aspects.length > 0
      ? aspects.map((a) => `${a} Issue`)
      : ["General Product Dissatisfaction"];
  }
  return complaints;
}

export class PortableModelRunner {
  private modelsDir: string;
  private artifact: PortableModelArtifact | null = null;
  private metadata: Record<string, unknown> | null = null;
  private loadError: string | null = null;

  constructor(modelsDir: string) {
    this.modelsDir = modelsDir;
    this.reload();
  }

  reload(): void {
    const portablePath = path.join(this.modelsDir, "portable_model.json");
    const metadataPath = path.join(this.modelsDir, "model_metadata.json");

    this.artifact = null;
    this.metadata = null;
    this.loadError = null;

    if (fs.existsSync(metadataPath)) {
      try {
        this.metadata = JSON.parse(fs.readFileSync(metadataPath, "utf-8")) as Record<
          string,
          unknown
        >;
      } catch {
        this.metadata = null;
      }
    }

    if (!fs.existsSync(portablePath)) {
      this.loadError =
        "No trained ML model artifact found in backend/models/. Run `python3 backend/training/train_portable.py` or `python backend/training/train_model.py` to train the sentiment model.";
      return;
    }

    try {
      this.artifact = JSON.parse(
        fs.readFileSync(portablePath, "utf-8")
      ) as PortableModelArtifact;
    } catch (err) {
      this.artifact = null;
      this.loadError = `Failed to load trained model artifact: ${
        err instanceof Error ? err.message : String(err)
      }`;
    }
  }

  get isLoaded(): boolean {
    return this.artifact !== null;
  }

  get modelName(): string | null {
    return this.artifact ? this.artifact.model_name : null;
  }

  get supportsConfidence(): boolean {
    return this.artifact ? Boolean(this.artifact.supports_confidence) : false;
  }

  get modelMetadata(): Record<string, unknown> | null {
    return this.artifact ? this.metadata : null;
  }

  get errorMessage(): string | null {
    return this.loadError;
  }

  private vectorize(cleanedText: string): Map<number, number> {
    if (!this.artifact) return new Map();
    const tokens = cleanedText ? cleanedText.split(" ") : [];
    const grams: string[] = [...tokens];
    for (let i = 0; i < tokens.length - 1; i++) {
      grams.push(`${tokens[i]} ${tokens[i + 1]}`);
    }

    const counts = new Map<string, number>();
    for (const g of grams) {
      counts.set(g, (counts.get(g) || 0) + 1);
    }

    const vec = new Map<number, number>();
    let normSq = 0;
    for (const [term, cnt] of counts.entries()) {
      const idx = this.artifact.vocab[term];
      if (idx === undefined) continue;
      const val = (1 + Math.log(cnt)) * this.artifact.idf[idx];
      vec.set(idx, val);
      normSq += val * val;
    }

    if (normSq > 0) {
      const invNorm = 1 / Math.sqrt(normSq);
      for (const [k, v] of vec.entries()) {
        vec.set(k, v * invNorm);
      }
    }
    return vec;
  }

  predict(reviewText: string): {
    cleanedText: string;
    sentiment: SentimentLabel;
    confidence: number | null;
    modelName: string;
  } {
    if (!this.artifact) {
      throw new Error(this.loadError || "Trained model is unavailable.");
    }

    const cleanedText = preprocessText(reviewText);
    const vec = this.vectorize(cleanedText);
    const { classifier, labels, model_name, supports_confidence } = this.artifact;

    const scores: number[] = [];
    if (classifier.model_type === "multinomial_nb") {
      for (let c = 0; c < labels.length; c++) {
        let s = classifier.class_log_prior[c];
        const flp = classifier.feature_log_prob[c];
        for (const [fIdx, val] of vec.entries()) {
          s += val * flp[fIdx];
        }
        scores.push(s);
      }
    } else {
      for (let c = 0; c < labels.length; c++) {
        let s = classifier.bias[c];
        const wRow = classifier.weights[c];
        for (const [fIdx, val] of vec.entries()) {
          s += val * wRow[fIdx];
        }
        scores.push(s);
      }
    }

    let bestIdx = 0;
    for (let i = 1; i < scores.length; i++) {
      if (scores[i] > scores[bestIdx]) bestIdx = i;
    }

    let confidence: number | null = null;
    if (supports_confidence) {
      const maxS = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - maxS));
      const sum = exps.reduce((a, b) => a + b, 0);
      confidence = Math.round((exps[bestIdx] / sum) * 10000) / 10000;
    }

    return {
      cleanedText,
      sentiment: labels[bestIdx],
      confidence,
      modelName: model_name,
    };
  }
}
