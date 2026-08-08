import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const outDir = path.dirname(fileURLToPath(import.meta.url));

function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += c;
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  return rows.filter(r => r.length > 1 || r[0] !== "");
}

async function csvRows(name) {
  return parseCSV(await fs.readFile(path.join(outDir, name), "utf8"));
}

function coerce(rows) {
  if (!rows.length) return rows;
  return rows.map((r, i) => r.map(v => {
    if (typeof v !== "string") return v;
    if (i === 0 || v === "") return v;
    if (v === "True" || v === "true") return true;
    if (v === "False" || v === "false") return false;
    const n = Number(v);
    return Number.isFinite(n) && v.trim() !== "" ? n : v;
  }));
}

function select(rows, predicate, columns = null) {
  const header = rows[0];
  const idx = Object.fromEntries(header.map((h, i) => [h, i]));
  const picked = rows.slice(1).filter(r => predicate(Object.fromEntries(header.map((h, i) => [h, r[i]]))));
  if (!columns) return [header, ...picked];
  return [columns, ...picked.map(r => columns.map(c => r[idx[c]]))];
}

function addSheet(workbook, name, rows, note) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
  const data = coerce(rows);
  const nRows = data.length, nCols = Math.max(...data.map(r => r.length));
  const matrix = data.map(r => [...r, ...Array(nCols - r.length).fill(null)]);
  sheet.getRangeByIndexes(0, 0, nRows, nCols).values = matrix;
  const header = sheet.getRangeByIndexes(0, 0, 1, nCols);
  header.format = {
    fill: "#285F78",
    font: { bold: true, color: "#FFFFFF", name: "Arial", size: 10 },
    wrapText: true,
    verticalAlignment: "center",
    borders: { bottom: { style: "medium", color: "#173B4C" } },
  };
  sheet.getRangeByIndexes(1, 0, Math.max(nRows - 1, 1), nCols).format = {
    font: { name: "Arial", size: 9 },
    verticalAlignment: "center",
    borders: { insideHorizontal: { style: "thin", color: "#E6E9EC" } },
  };
  sheet.getUsedRange().format.autofitColumns();
  sheet.getUsedRange().format.autofitRows();
  for (let c = 0; c < nCols; c++) {
    const col = sheet.getRangeByIndexes(0, c, nRows, 1);
    const field = String(matrix[0][c]);
    if (/model/i.test(field)) {
      col.format.columnWidthPx = 245;
      col.format.wrapText = false;
    } else if (/path|reason|description/i.test(field)) {
      col.format.columnWidthPx = 360;
      col.format.wrapText = true;
    } else if (/scope|surface|subset|tail|label|key/i.test(field)) {
      col.format.columnWidthPx = 175;
      col.format.wrapText = true;
    } else {
      col.format.columnWidthPx = Math.min(150, Math.max(78, String(matrix[0][c]).length * 7 + 20));
    }
  }
  if (name === "Metadata") {
    sheet.getRangeByIndexes(0, 0, nRows, 1).format.columnWidthPx = 190;
    sheet.getRangeByIndexes(0, 1, nRows, 1).format.columnWidthPx = 500;
    if (nCols > 2) sheet.getRangeByIndexes(0, 2, nRows, nCols - 2).format.columnWidthPx = 155;
    sheet.getRangeByIndexes(1, 0, Math.min(15, nRows - 1), 2).format.wrapText = true;
    sheet.getRangeByIndexes(1, 0, Math.min(15, nRows - 1), 2).format.rowHeightPx = 32;
  }
  header.format.rowHeightPx = 34;
  sheet.freezePanes.freezeRows(1);
  if (note) {
    const noteSheet = workbook.worksheets.getItem("Metadata");
    void noteSheet;
  }
  return sheet;
}

const surface = await csvRows("Supplementary_Fig8_surface_metrics.csv");
const subset = await csvRows("Supplementary_Fig8_subset_metrics.csv");
const tail = await csvRows("Supplementary_Fig8_tail_metrics.csv");
const boot = await csvRows("Supplementary_Fig8_bootstrap_summary.csv");
const registry = await csvRows("Supplementary_Fig8_model_registry.csv");
const thresholds = await csvRows("Supplementary_Fig8_training_tail_thresholds.csv");

const workbook = Workbook.create();
const fig8a = select(surface, () => true,
  ["model","scope","n","n_sequences","rmse","mae","r2","mean_residual","spearman_rho"]);
addSheet(workbook, "Fig8a_AbsoluteRMSE", fig8a);

const fig8b = select(surface, () => true,
  ["model","scope","rmse","delta_rmse","delta_mae","delta_mean_residual"]);
addSheet(workbook, "Fig8b_DeltaRMSE", fig8b);

const fig8c = select(subset, r => ["Overall","Hard sequences","Score tails"].includes(r.subset),
  ["model","subset","n","n_sequences","rmse","mae","r2","delta_rmse","delta_mae","mean_residual"]);
addSheet(workbook, "Fig8c_SubsetEffects", fig8c);

const fig8d = select(surface, r => ["PE","PP","PET","PVC","nylon","PMMA"].includes(r.scope),
  ["model","scope","n","rmse","delta_rmse","mae","mean_residual"]);
addSheet(workbook, "Fig8d_SurfaceEffects", fig8d);

const low = select(tail, r => r.tail === "Strong-binding/low-score tail",
  ["model","surface","n","n_sequences","rmse","mae","mean_residual","delta_rmse","delta_mae"]);
addSheet(workbook, "Fig8e_LowScoreTail", low);

const high = select(tail, r => r.tail === "Weak-binding/high-score tail",
  ["model","surface","n","n_sequences","rmse","mae","mean_residual","delta_rmse","delta_mae"]);
addSheet(workbook, "Fig8e_HighScoreTail", high);

addSheet(workbook, "BootstrapSummary", boot);
addSheet(workbook, "ModelRegistry", registry);

const provenance = JSON.parse(await fs.readFile(path.join(outDir, "Supplementary_Fig8_provenance.json"), "utf8"));
const metadata = [
  ["key", "value"],
  ["figure", "Supplementary Fig. 8 | Surface-resolved performance of pooling and model ablations"],
  ["test observations", provenance.test_observations],
  ["exact peptide sequences", provenance.exact_sequences],
  ["prediction column", provenance.prediction_column],
  ["reference model", provenance.reference_model],
  ["score direction", provenance.score_direction],
  ["tail definition", provenance.tail_definition],
  ["hard-sequence definition", provenance.hard_definition],
  ["bootstrap unit", provenance.bootstrap.unit],
  ["bootstrap replicates", provenance.bootstrap.replicates],
  ["bootstrap seed", provenance.bootstrap.seed],
  ["delta definition", "RMSE_Full − RMSE_candidate; positive values favour candidate"],
  ["confidence interval scope", "Held-out-sequence sampling uncertainty; one training seed per configuration"],
  ["source-data directory", outDir],
  [],
  ["Surface-specific training thresholds", ""],
  ...thresholds,
];
addSheet(workbook, "Metadata", metadata);

const inspect = await workbook.inspect({ kind: "sheet", include: "id,name", maxChars: 5000 });
await fs.writeFile(path.join(outDir, "Supplementary_Fig8_workbook_inspect.txt"), inspect.ndjson ?? String(inspect));

const previewDir = path.join(outDir, "workbook_previews");
await fs.mkdir(previewDir, { recursive: true });
for (const sheetName of [
  "Fig8a_AbsoluteRMSE","Fig8b_DeltaRMSE","Fig8c_SubsetEffects","Fig8d_SurfaceEffects",
  "Fig8e_LowScoreTail","Fig8e_HighScoreTail","BootstrapSummary","ModelRegistry","Metadata"
]) {
  const preview = await workbook.render({ sheetName, autoCrop: "all", scale: 1, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName}.png`), new Uint8Array(await preview.arrayBuffer()));
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(outDir, "Supplementary_Fig8_source_data.xlsx"));
console.log(JSON.stringify({ sheets: 9, output: path.join(outDir, "Supplementary_Fig8_source_data.xlsx") }));
