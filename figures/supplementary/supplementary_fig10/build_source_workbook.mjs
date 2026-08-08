import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const outDir = path.dirname(fileURLToPath(import.meta.url));

function parseCSV(text) {
  const rows = []; let row = [], field = "", quoted = false;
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

async function csv(name) { return parseCSV(await fs.readFile(path.join(outDir, name), "utf8")); }
function coerce(rows) {
  return rows.map((r, i) => r.map(v => {
    if (i === 0 || typeof v !== "string" || v === "") return v;
    if (v.toLowerCase() === "true") return true;
    if (v.toLowerCase() === "false") return false;
    const n = Number(v); return Number.isFinite(n) ? n : v;
  }));
}

function addSheet(wb, name, rows) {
  const sh = wb.worksheets.add(name); sh.showGridLines = false;
  const data = coerce(rows); const nRows = data.length;
  const nCols = Math.max(...data.map(r => r.length));
  const matrix = data.map(r => [...r, ...Array(nCols - r.length).fill(null)]);
  sh.getRangeByIndexes(0, 0, nRows, nCols).values = matrix;
  sh.getRangeByIndexes(0, 0, 1, nCols).format = {
    fill: "#285F78", font: { bold: true, color: "#FFFFFF", name: "Arial", size: 10 },
    wrapText: true, verticalAlignment: "center",
    borders: { bottom: { style: "medium", color: "#173B4C" } },
  };
  if (nRows > 1) sh.getRangeByIndexes(1, 0, nRows - 1, nCols).format = {
    font: { name: "Arial", size: 9 }, verticalAlignment: "center",
    borders: { insideHorizontal: { style: "thin", color: "#E6E9EC" } },
  };
  sh.getUsedRange().format.autofitColumns(); sh.getUsedRange().format.autofitRows();
  for (let c = 0; c < nCols; c++) {
    const field = String(matrix[0][c] ?? "");
    const col = sh.getRangeByIndexes(0, c, nRows, 1);
    if (/path|source|reason|note|evidence/i.test(field)) { col.format.columnWidthPx = 330; col.format.wrapText = true; }
    else if (/sequence/i.test(field)) col.format.columnWidthPx = 150;
    else col.format.columnWidthPx = Math.min(170, Math.max(85, field.length * 7 + 20));
  }
  sh.getRangeByIndexes(0, 0, 1, nCols).format.rowHeightPx = 34;
  sh.freezePanes.freezeRows(1);
}

const wb = Workbook.create();
const sheets = [
  ["Fig10a_MaterialCounts", "Supplementary_Fig10_material_counts.csv"],
  ["Fig10a_Attrition", "Supplementary_Fig10_filter_attrition.csv"],
  ["Fig10b_TaskMatrix", "Supplementary_Fig10_task_distribution.csv"],
  ["Fig10b_Negatives", "Supplementary_Fig10_negative_construction.csv"],
  ["Fig10b_Lengths", "Supplementary_Fig10_sequence_lengths.csv"],
  ["Fig10c_TrainingCurves", "Supplementary_Fig10_training_curves_long.csv"],
  ["Fig10d_TaskMetrics", "Supplementary_Fig10_task_metrics.csv"],
  ["Fig10e_ProjectionData", "Supplementary_Fig10_representation_embeddings.csv"],
  ["Fig10f_RepresentationMetrics", "Supplementary_Fig10_representation_metrics.csv"],
  ["Fig10f_ExpertSimilarity", "Supplementary_Fig10_expert_similarity.csv"],
  ["OverlapAudit", "Supplementary_Fig10_overlap_audit.csv"],
  ["CheckpointAveraging", "Supplementary_Fig10_checkpoint_averaging.csv"],
];
for (const [name, file] of sheets) addSheet(wb, name, await csv(file));
const provenance = JSON.parse(await fs.readFile(path.join(outDir, "Supplementary_Fig10_provenance.json"), "utf8"));
const metadata = [
  ["key", "value"],
  ["figure", "Supplementary Fig. 10 | Auxiliary pretraining corpus, optimization and representation diagnostics"],
  ["formal manifest", provenance.formal_auxiliary_manifest],
  ["binary pairs", provenance.formal_binary_pairs],
  ["contrastive pairs", provenance.formal_contrastive_pairs],
  ["configuration", provenance.formal_config],
  ["selected checkpoint", provenance.selected_checkpoint],
  ["backbone", "facebook/esm2_t12_35M_UR50D (frozen token cache, 480 dimensions)"],
  ["checkpoint averaging", "Top-3 parameter average over 188 exported tensors; not an ensemble or uncertainty estimator"],
  ["bootstrap", "500 sequence-group replicates; seed 42"],
  ["missing diagnostics", "See Supplementary_Fig10_missing_diagnostics.csv"],
];
addSheet(wb, "Metadata", metadata);

const inspect = await wb.inspect({ kind: "sheet", include: "id,name", maxChars: 5000 });
await fs.writeFile(path.join(outDir, "Supplementary_Fig10_workbook_inspect.txt"), inspect.ndjson ?? String(inspect));
const previewDir = path.join(outDir, "workbook_previews");
await fs.mkdir(previewDir, { recursive: true });
for (const [sheetName] of [...sheets, ["Metadata"]]) {
  const preview = await wb.render({ sheetName, autoCrop: "all", scale: 0.75, format: "png" });
  await fs.writeFile(path.join(previewDir, `${sheetName}.png`), new Uint8Array(await preview.arrayBuffer()));
}
const output = await SpreadsheetFile.exportXlsx(wb);
await output.save(path.join(outDir, "Supplementary_Fig10_source_data.xlsx"));
console.log(JSON.stringify({ sheets: sheets.length + 1, output: path.join(outDir, "Supplementary_Fig10_source_data.xlsx") }));
