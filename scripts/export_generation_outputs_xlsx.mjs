import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const repoRoot = process.cwd();
const finalDir = path.join(repoRoot, "final_full_experiment_english");
const progressPaths = [
  path.join(finalDir, "generation_openrouter_deepseek_progress.json"),
  path.join(finalDir, "generation_deepseek_r1_openrouter_progress.json"),
];
const missingPath = path.join(finalDir, "missing_openrouter_deepseek_generation.jsonl");
const outputPath = path.join(finalDir, "completed_generation_and_extracted_outputs.xlsx");

const textLimit = 32000;

function cleanText(value, maxChars = textLimit) {
  if (value === undefined || value === null) return "";
  const text = String(value).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (text.length <= maxChars) return text;
  return `${text.slice(0, maxChars - 80)}\n[TRUNCATED: original length ${text.length} chars]`;
}

function extractBrief(promptUser) {
  const text = cleanText(promptUser);
  const match = text.match(/### Brief\s*\n([\s\S]*?)(?:\n\s*###|\n\s*##|$)/i);
  return match ? match[1].trim() : "";
}

function shardNumber(runId) {
  const match = runId.match(/shard_(\d+)/);
  return match ? Number(match[1]) : "";
}

function colName(index) {
  let n = index + 1;
  let out = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    n = Math.floor((n - 1) / 26);
  }
  return out;
}

async function exists(filePath) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function readJson(filePath) {
  return JSON.parse(await fs.readFile(filePath, "utf8"));
}

function uniquePush(target, items) {
  const seen = new Set(target);
  for (const item of items || []) {
    if (!seen.has(item)) {
      seen.add(item);
      target.push(item);
    }
  }
}

async function listDirs(dirPath) {
  try {
    const entries = await fs.readdir(dirPath, { withFileTypes: true });
    return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort();
  } catch {
    return [];
  }
}

async function listSampleFiles(dirPath) {
  try {
    const entries = await fs.readdir(dirPath, { withFileTypes: true });
    return entries
      .filter((entry) => entry.isFile() && /^sample_\d+\.json$/.test(entry.name))
      .map((entry) => entry.name)
      .sort();
  } catch {
    return [];
  }
}

function applyHeaderStyle(range) {
  range.format.fill = { color: "#1F2937" };
  range.format.font = { color: "#FFFFFF", bold: true };
  range.format.wrapText = true;
}

function addTableIfPossible(sheet, rangeAddress, name) {
  try {
    const table = sheet.tables.add(rangeAddress, true, name);
    table.style = "TableStyleMedium2";
    table.showFilterButton = true;
  } catch {
    // Export should not fail just because the table facade rejects a range.
  }
}

function writeMatrix(sheet, startCell, matrix) {
  if (!matrix.length || !matrix[0].length) return;
  const range = sheet.getRange(startCell).resize(matrix.length, matrix[0].length);
  range.values = matrix;
}

function sortRows(rows) {
  return rows.sort((a, b) => {
    const ka = [a[0], a[2], a[5], a[6]].join("|");
    const kb = [b[0], b[2], b[5], b[6]].join("|");
    return ka.localeCompare(kb, undefined, { numeric: true });
  });
}

async function main() {
  const progressItems = [];
  for (const progressPath of progressPaths) {
    if (await exists(progressPath)) {
      progressItems.push(await readJson(progressPath));
    }
  }
  const runIds = [];
  const models = [];
  let samplesPerModel = 3;
  for (const progress of progressItems) {
    uniquePush(runIds, progress.run_ids || []);
    uniquePush(models, progress.models || []);
    samplesPerModel = Number(progress.samples_per_model || samplesPerModel || 3);
  }
  const rows = [];
  const extractedRows = [];
  const errors = [];
  const modelCounts = new Map();
  const familyCounts = new Map();
  const shardCounts = new Map();
  const taskSet = new Set();

  for (const model of models) {
    modelCounts.set(model, { rows: 0, tasks: new Set(), samples: new Set(), totalTokens: 0, totalCost: 0 });
  }

  for (const runId of runIds) {
    const runRoot = path.join(repoRoot, "data", "runs", runId);
    const runSampleRoot = path.join(runRoot, "idea_samples");
    const shard = shardNumber(runId);
    const shardRecord = { runId, shard, rows: 0, tasks: new Set(), models: new Set(), errors: 0 };
    shardCounts.set(runId, shardRecord);

    for (const model of models) {
      const modelRoot = path.join(runSampleRoot, model);
      const taskIds = await listDirs(modelRoot);
      for (const taskId of taskIds) {
        const taskRoot = path.join(modelRoot, taskId);
        const sampleFiles = await listSampleFiles(taskRoot);
        for (const sampleFile of sampleFiles) {
          const sampleIndex = Number(sampleFile.match(/sample_(\d+)\.json/)?.[1] || 0);
          if (sampleIndex >= samplesPerModel) continue;
          const samplePath = path.join(taskRoot, sampleFile);
          try {
            const item = await readJson(samplePath);
            const prompt = item.prompt || {};
            const usage = item.token_usage || {};
            const taskType = item.task_type || "";
            const taskSubtype = item.task_subtype || "";
            const promptUser = cleanText(prompt.user || "");
            const brief = extractBrief(promptUser);
            const row = [
              runId,
              shard,
              item.task_id || taskId,
              taskType,
              taskSubtype,
              item.model_id || model,
              sampleIndex,
              brief,
              cleanText(item.core_idea),
              cleanText(item.visual_description),
              cleanText(item.raw_output),
              promptUser,
              usage.total_tokens ?? "",
              usage.cost ?? "",
              cleanText(item.timestamp),
              path.relative(repoRoot, samplePath),
            ];
            rows.push(row);

            taskSet.add(item.task_id || taskId);
            const mc = modelCounts.get(model);
            mc.rows += 1;
            mc.tasks.add(item.task_id || taskId);
            mc.samples.add(`${item.task_id || taskId}:${sampleIndex}`);
            mc.totalTokens += Number(usage.total_tokens || 0);
            mc.totalCost += Number(usage.cost || 0);
            const familyKey = taskType || "unknown";
            if (!familyCounts.has(familyKey)) familyCounts.set(familyKey, { rows: 0, tasks: new Set(), models: new Set() });
            const fc = familyCounts.get(familyKey);
            fc.rows += 1;
            fc.tasks.add(item.task_id || taskId);
            fc.models.add(model);
            shardRecord.rows += 1;
            shardRecord.tasks.add(item.task_id || taskId);
            shardRecord.models.add(model);
          } catch (error) {
            shardRecord.errors += 1;
            errors.push([runId, shard, taskId, model, sampleIndex, samplePath, cleanText(error.message)]);
          }
        }
      }
    }
  }

  for (const runId of runIds) {
    const runRoot = path.join(repoRoot, "data", "runs", runId);
    for (const model of models) {
      const modelRoot = path.join(runRoot, "extracted", model);
      const taskFiles = await listSampleFiles(modelRoot);
      // listSampleFiles only matches sample_*.json; use a direct read for extracted task jsons.
      void taskFiles;
      let entries = [];
      try {
        entries = await fs.readdir(modelRoot, { withFileTypes: true });
      } catch {
        continue;
      }
      for (const entry of entries) {
        if (!entry.isFile() || !entry.name.endsWith(".json")) continue;
        const extractedPath = path.join(modelRoot, entry.name);
        try {
          const item = await readJson(extractedPath);
          extractedRows.push([
            runId,
            shardNumber(runId),
            item.task_id || entry.name.replace(/\.json$/, ""),
            item.task_type || "",
            item.task_subtype || "",
            item.model_id || model,
            item.sample_index ?? "",
            item.primary_fallback ? "yes" : "no",
            cleanText(item.idea || item.core_idea || ""),
            cleanText(item.visual_description || ""),
            cleanText(item.raw_output || ""),
            item.language || "",
            item.format_ok === undefined ? "" : (item.format_ok ? "yes" : "no"),
            cleanText((item.format_issues || []).join("; ")),
            item.content_ok === undefined ? "" : (item.content_ok ? "yes" : "no"),
            cleanText((item.content_issues || []).join("; ")),
            item.needs_manual_review === undefined ? "" : (item.needs_manual_review ? "yes" : "no"),
            item.extraction_confidence ?? "",
            item.extraction_mode || "",
            item.extract_model || "",
            cleanText(item.audit_notes || ""),
            item.token_usage?.total_tokens ?? "",
            item.token_usage?.cost ?? "",
            path.relative(repoRoot, extractedPath),
          ]);
        } catch (error) {
          errors.push([runId, shardNumber(runId), "", model, "", extractedPath, cleanText(error.message)]);
        }
      }
    }
  }

  if (await exists(missingPath)) {
    const missingText = await fs.readFile(missingPath, "utf8");
    for (const line of missingText.split(/\n/).filter(Boolean)) {
      try {
        const item = JSON.parse(line);
        errors.push([
          item.run_id || "",
          shardNumber(item.run_id || ""),
          item.task_id || "",
          item.model_id || "",
          item.sample_index ?? "",
          "",
          cleanText(item.error || "missing sample"),
        ]);
      } catch {
        errors.push(["", "", "", "", "", "", cleanText(line)]);
      }
    }
  }

  sortRows(rows);
  extractedRows.sort((a, b) => [a[0], a[2], a[5]].join("|").localeCompare([b[0], b[2], b[5]].join("|"), undefined, { numeric: true }));

  const recordedFailedJobs = progressItems.reduce((sum, item) => sum + Number(item.failed_jobs || 0), 0);
  const workbook = Workbook.create();

  const summary = workbook.worksheets.add("Summary");
  summary.showGridLines = false;
  const summaryRows = [
    ["Ekphrasis Generation Output Export", ""],
    ["Generated at", new Date().toISOString()],
    ["Scope", "Completed non-POE / official-DeepSeek generation outputs"],
    ["Rows exported", rows.length],
    ["Official extracted rows", extractedRows.length],
    ["Unique tasks", taskSet.size],
    ["Models included", models.length],
    ["Samples per model-task", samplesPerModel],
    ["Expected rows", runIds.length * 20 * models.length * samplesPerModel],
    ["Recorded failed jobs", recordedFailedJobs],
    ["Missing/error rows in workbook", errors.length],
    ["Output root", "data/runs/full400_activebt_v2_singlepass_shard_001...020/idea_samples"],
    ["Not included yet", "POE-routed models"],
  ];
  writeMatrix(summary, "A1", summaryRows);
  summary.getRange("A1:B1").format.fill = { color: "#0F172A" };
  summary.getRange("A1:B1").format.font = { color: "#FFFFFF", bold: true, size: 14 };
  summary.getRange("A1:B13").format.wrapText = true;
  summary.getRange("A:A").format.columnWidthPx = 210;
  summary.getRange("B:B").format.columnWidthPx = 640;

  const outputHeaders = [
    "run_id",
    "shard",
    "task_id",
    "task_type",
    "task_subtype",
    "model_id",
    "sample_index",
    "brief",
    "core_idea",
    "visual_description",
    "raw_output",
    "prompt_user",
    "total_tokens",
    "cost",
    "timestamp",
    "source_file",
  ];
  const outputs = workbook.worksheets.add("Outputs");
  outputs.showGridLines = false;
  writeMatrix(outputs, "A1", [outputHeaders, ...rows]);
  const outputRange = `A1:${colName(outputHeaders.length - 1)}${rows.length + 1}`;
  applyHeaderStyle(outputs.getRange(`A1:${colName(outputHeaders.length - 1)}1`));
  outputs.freezePanes.freezeRows(1);
  outputs.freezePanes.freezeColumns(3);
  addTableIfPossible(outputs, outputRange, "OutputsTable");
  const widths = [240, 60, 100, 115, 180, 260, 90, 360, 430, 560, 560, 500, 95, 95, 190, 520];
  widths.forEach((width, idx) => {
    outputs.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });
  outputs.getRange(outputRange).format.wrapText = true;
  outputs.getRange(`M2:N${rows.length + 1}`).format.numberFormat = [["0.0000"]];

  const extractedHeaders = [
    "run_id",
    "shard",
    "task_id",
    "task_type",
    "task_subtype",
    "model_id",
    "sample_index",
    "primary_fallback",
    "core_idea",
    "visual_description",
    "raw_output",
    "language",
    "format_ok",
    "format_issues",
    "content_ok",
    "content_issues",
    "needs_manual_review",
    "extraction_confidence",
    "extraction_mode",
    "extract_model",
    "audit_notes",
    "total_tokens",
    "cost",
    "source_file",
  ];
  const extracted = workbook.worksheets.add("Official Extracted");
  extracted.showGridLines = false;
  writeMatrix(extracted, "A1", [extractedHeaders, ...extractedRows]);
  const extractedRange = `A1:${colName(extractedHeaders.length - 1)}${extractedRows.length + 1}`;
  applyHeaderStyle(extracted.getRange(`A1:${colName(extractedHeaders.length - 1)}1`));
  extracted.freezePanes.freezeRows(1);
  extracted.freezePanes.freezeColumns(3);
  addTableIfPossible(extracted, extractedRange, "OfficialExtractedTable");
  [240, 60, 100, 115, 180, 260, 90, 110, 430, 560, 560, 90, 80, 420, 80, 520, 130, 120, 190, 230, 420, 95, 95, 520].forEach((width, idx) => {
    extracted.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });
  extracted.getRange(extractedRange).format.wrapText = true;

  const modelSheet = workbook.worksheets.add("Model Counts");
  modelSheet.showGridLines = false;
  const modelRows = [["model_id", "rows", "unique_tasks", "task_sample_pairs", "total_tokens", "estimated_cost"]];
  for (const model of models) {
    const mc = modelCounts.get(model);
    modelRows.push([
      model,
      mc.rows,
      mc.tasks.size,
      mc.samples.size,
      mc.totalTokens,
      Number(mc.totalCost.toFixed(6)),
    ]);
  }
  writeMatrix(modelSheet, "A1", modelRows);
  applyHeaderStyle(modelSheet.getRange("A1:F1"));
  modelSheet.freezePanes.freezeRows(1);
  addTableIfPossible(modelSheet, `A1:F${modelRows.length}`, "ModelCountsTable");
  [280, 90, 110, 135, 120, 120].forEach((width, idx) => {
    modelSheet.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });

  const familySheet = workbook.worksheets.add("Family Counts");
  familySheet.showGridLines = false;
  const familyRows = [["task_type", "rows", "unique_tasks", "models"]];
  for (const [family, fc] of [...familyCounts.entries()].sort()) {
    familyRows.push([family, fc.rows, fc.tasks.size, fc.models.size]);
  }
  writeMatrix(familySheet, "A1", familyRows);
  applyHeaderStyle(familySheet.getRange("A1:D1"));
  familySheet.freezePanes.freezeRows(1);
  addTableIfPossible(familySheet, `A1:D${familyRows.length}`, "FamilyCountsTable");
  [180, 90, 120, 90].forEach((width, idx) => {
    familySheet.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });

  const shardSheet = workbook.worksheets.add("Shard Counts");
  shardSheet.showGridLines = false;
  const shardRows = [["shard", "run_id", "rows", "unique_tasks", "models", "parse_errors"]];
  for (const record of [...shardCounts.values()].sort((a, b) => a.shard - b.shard)) {
    shardRows.push([record.shard, record.runId, record.rows, record.tasks.size, record.models.size, record.errors]);
  }
  writeMatrix(shardSheet, "A1", shardRows);
  applyHeaderStyle(shardSheet.getRange("A1:F1"));
  shardSheet.freezePanes.freezeRows(1);
  addTableIfPossible(shardSheet, `A1:F${shardRows.length}`, "ShardCountsTable");
  [70, 330, 90, 120, 80, 105].forEach((width, idx) => {
    shardSheet.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });

  const errorSheet = workbook.worksheets.add("Errors");
  errorSheet.showGridLines = false;
  const errorHeaders = ["run_id", "shard", "task_id", "model_id", "sample_index", "source_file", "error"];
  const errorRows = errors.length ? errors : [["", "", "", "", "", "", "No missing or parse-error rows found."]];
  writeMatrix(errorSheet, "A1", [errorHeaders, ...errorRows]);
  applyHeaderStyle(errorSheet.getRange("A1:G1"));
  errorSheet.freezePanes.freezeRows(1);
  addTableIfPossible(errorSheet, `A1:G${errorRows.length + 1}`, "ErrorsTable");
  [280, 70, 110, 280, 90, 520, 520].forEach((width, idx) => {
    errorSheet.getRange(`${colName(idx)}:${colName(idx)}`).format.columnWidthPx = width;
  });
  errorSheet.getRange(`A1:G${errorRows.length + 1}`).format.wrapText = true;

  await workbook.inspect({ kind: "table", range: "Summary!A1:B12", tableMaxRows: 12, tableMaxCols: 2 });
  await workbook.inspect({ kind: "table", range: "Model Counts!A1:F12", tableMaxRows: 13, tableMaxCols: 6 });
  await workbook.render({ sheetName: "Summary", range: "A1:B12", scale: 1, format: "png" });
  await workbook.render({ sheetName: "Outputs", range: "A1:J16", scale: 1, format: "png" });
  await workbook.render({ sheetName: "Official Extracted", range: "A1:J16", scale: 1, format: "png" });

  await fs.mkdir(finalDir, { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(outputPath);

  console.log(JSON.stringify({
    outputPath,
    rows: rows.length,
    extractedRows: extractedRows.length,
    uniqueTasks: taskSet.size,
    models: models.length,
    samplesPerModel,
    errors: errors.length,
  }, null, 2));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
