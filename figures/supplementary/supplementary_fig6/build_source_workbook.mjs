import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const out = path.dirname(fileURLToPath(import.meta.url)) + path.sep;
const names = [
  "Fig6a_QueryMaps", "Fig6b_EvidenceSensitivity", "Fig6b_SurfaceEnrichment",
  "Fig6c_TerminalGates", "Fig6d_ScoreTailBranches", "Fig6e_Hyperparameters",
  "SampleAudit", "Metadata",
];
const first = await fs.readFile(`${out}_xlsx_${names[0]}.csv`, "utf8");
const wb = await Workbook.fromCSV(first, { sheetName: names[0] });
for (const name of names.slice(1)) {
  const csv = await fs.readFile(`${out}_xlsx_${name}.csv`, "utf8");
  await wb.fromCSV(csv, { sheetName: name });
}
for (const name of names) {
  const sheet = wb.worksheets.getItem(name);
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  const used = sheet.getUsedRange();
  used.format.font = { name: "Arial", size: 9, color: "#222222" };
  used.format.wrapText = false;
  used.format.autofitColumns();
  used.format.autofitRows();
  const header = used.getRow(0);
  header.format.fill = "#DCE6F1";
  header.format.font = { name: "Arial", size: 9, bold: true, color: "#1F2933" };
  header.format.borders = { preset: "bottom", style: "thin", color: "#7A8793" };
}
const file = await SpreadsheetFile.exportXlsx(wb);
await file.save(`${out}Supplementary_Fig6_source_data.xlsx`);
const inspection = await wb.inspect({ kind: "sheet", include: "id,name", maxChars: 4000 });
await fs.writeFile(`${out}Supplementary_Fig6_source_data_inspection.txt`, inspection.ndjson, "utf8");
for (const name of names) {
  const preview = await wb.render({ sheetName: name, autoCrop: "all", scale: 0.8, format: "png" });
  await fs.writeFile(`${out}_preview_${name}.png`, new Uint8Array(await preview.arrayBuffer()));
}

