import type { jsPDF } from "jspdf";
import {
  reportEntryDisplayValue,
  type MaintenanceReport,
  type ReportEntry,
} from "./maintenance-report";

type RGB = [number, number, number];

const COLORS: Record<string, RGB> = {
  navy: [20, 38, 63],
  green: [21, 128, 61],
  orange: [217, 119, 6],
  ink: [30, 41, 59],
  muted: [89, 102, 120],
  border: [218, 226, 234],
  pale: [244, 247, 250],
  white: [255, 255, 255],
  paleGreen: [237, 247, 240],
  paleOrange: [255, 247, 237],
};

const PAGE_MARGIN = 16;
const CONTENT_WIDTH = 178;
const CONTENT_BOTTOM = 277;
const MM_PER_POINT = 25.4 / 72;
const NOT_AVAILABLE = "Not available";

const SENSOR_FIELDS = [
  { prefix: "Air temperature", label: "Air temperature", unit: "K" },
  { prefix: "Process temperature", label: "Process temperature", unit: "K" },
  { prefix: "Rotational speed", label: "Rotational speed", unit: "rpm" },
  { prefix: "Torque", label: "Torque", unit: "Nm" },
  { prefix: "Tool wear", label: "Tool wear", unit: "min" },
];

interface PdfLayout {
  doc: jsPDF;
  report: MaintenanceReport;
  y: number;
  pageWidth: number;
  pageHeight: number;
}

interface ShapContribution {
  feature: string;
  inputValue: number;
  shapValue: number;
  direction: "increases risk" | "reduces risk";
}

function printableText(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^\x20-\xFF\n\r\t]/g, "?");
}

function setFillColor(doc: jsPDF, color: RGB): void {
  doc.setFillColor(color[0], color[1], color[2]);
}

function setTextColor(doc: jsPDF, color: RGB): void {
  doc.setTextColor(color[0], color[1], color[2]);
}

function setDrawColor(doc: jsPDF, color: RGB): void {
  doc.setDrawColor(color[0], color[1], color[2]);
}

function cleanValue(value: string | null | undefined): string {
  return printableText(reportEntryDisplayValue(value ?? null));
}

function findSection(
  report: MaintenanceReport,
  title: string
): MaintenanceReport["sections"][number] | undefined {
  return report.sections.find((section) => section.title === title);
}

function findEntry(
  report: MaintenanceReport,
  sectionTitle: string,
  label: string
): ReportEntry | undefined {
  return findSection(report, sectionTitle)?.entries.find(
    (entry) => entry.label === label
  );
}

function getValue(
  report: MaintenanceReport,
  sectionTitle: string,
  label: string
): string {
  return cleanValue(findEntry(report, sectionTitle, label)?.value);
}

function findEntryByPrefix(
  report: MaintenanceReport,
  sectionTitle: string,
  prefix: string
): ReportEntry | undefined {
  return findSection(report, sectionTitle)?.entries.find((entry) =>
    entry.label.startsWith(prefix)
  );
}

function pageBackground(doc: jsPDF, pageWidth: number, pageHeight: number): void {
  setFillColor(doc, COLORS.white);
  doc.rect(0, 0, pageWidth, pageHeight, "F");
}

function formattedGeneratedAt(report: MaintenanceReport): string {
  const date = new Date(report.generatedAt);
  if (Number.isNaN(date.getTime())) {
    return cleanValue(report.generatedAt || null);
  }
  return date.toISOString().replace("T", " ").replace(/\.\d{3}Z$/, " UTC");
}

function drawCoverHeader(layout: PdfLayout): number {
  const { doc, report, pageWidth, pageHeight } = layout;
  pageBackground(doc, pageWidth, pageHeight);
  setFillColor(doc, COLORS.green);
  doc.rect(0, 0, pageWidth, 3, "F");

  const x = PAGE_MARGIN;
  const y = 12;
  const width = CONTENT_WIDTH;
  const height = 46;
  setFillColor(doc, COLORS.navy);
  doc.roundedRect(x, y, width, height, 2, 2, "F");
  setFillColor(doc, COLORS.green);
  doc.rect(x, y, 3, height, "F");
  setFillColor(doc, COLORS.orange);
  doc.rect(x + 3, y, 1, height, "F");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(15);
  setTextColor(doc, COLORS.white);
  doc.text("BIHORVA", x + 10, y + 12);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(7.5);
  setTextColor(doc, [203, 213, 225]);
  doc.text("INTELLIGENT INDUSTRIAL OPERATIONS", x + 10, y + 18);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  setTextColor(doc, COLORS.white);
  doc.text("Maintenance Report", x + 10, y + 34);

  const detailsX = x + 112;
  doc.setFont("helvetica", "bold");
  doc.setFontSize(6.5);
  setTextColor(doc, [203, 213, 225]);
  doc.text("REPORT ID", detailsX, y + 12);
  doc.text("GENERATED (UTC)", detailsX, y + 27);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(8);
  setTextColor(doc, COLORS.white);
  const reportId = doc.splitTextToSize(
    printableText(report.reportId),
    x + width - detailsX - 4
  );
  doc.text(reportId, detailsX, y + 18);
  doc.setFontSize(7.5);
  doc.text(
    doc.splitTextToSize(
      printableText(formattedGeneratedAt(report)),
      x + width - detailsX - 4
    ),
    detailsX,
    y + 33
  );

  return y + height + 9;
}

function drawRunningHeader(layout: PdfLayout): number {
  const { doc, report, pageWidth, pageHeight } = layout;
  pageBackground(doc, pageWidth, pageHeight);
  setFillColor(doc, COLORS.green);
  doc.rect(0, 0, pageWidth, 2.5, "F");

  doc.setFont("helvetica", "bold");
  doc.setFontSize(9);
  setTextColor(doc, COLORS.navy);
  doc.text("BIHORVA", PAGE_MARGIN, 11);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(7.5);
  setTextColor(doc, COLORS.muted);
  doc.text(
    printableText(`Maintenance Report | ${report.reportId}`),
    PAGE_MARGIN,
    17
  );
  setDrawColor(doc, COLORS.border);
  doc.line(PAGE_MARGIN, 21, pageWidth - PAGE_MARGIN, 21);
  return 28;
}

function startNewPage(layout: PdfLayout): void {
  layout.doc.addPage("a4", "portrait");
  layout.y = drawRunningHeader(layout);
}

function ensureSpace(layout: PdfLayout, height: number): void {
  if (layout.y + height > CONTENT_BOTTOM) {
    startNewPage(layout);
  }
}

function wrappedLines(
  doc: jsPDF,
  text: string,
  width: number
): string[] {
  const lines = doc.splitTextToSize(printableText(text), width);
  return Array.isArray(lines) ? lines : [lines];
}

function lineHeight(fontSize: number): number {
  return fontSize * MM_PER_POINT * 1.35;
}

function drawWrappedText(
  layout: PdfLayout,
  text: string,
  x: number,
  width: number,
  fontSize: number,
  color: RGB,
  fontStyle: "normal" | "bold" = "normal"
): void {
  const { doc } = layout;
  const height = lineHeight(fontSize);
  const paragraphs = printableText(text).split(/\r?\n/);

  doc.setFont("helvetica", fontStyle);
  doc.setFontSize(fontSize);
  setTextColor(doc, color);

  paragraphs.forEach((paragraph, paragraphIndex) => {
    const lines = paragraph ? wrappedLines(doc, paragraph, width) : [""];
    lines.forEach((line) => {
      ensureSpace(layout, height + 0.5);
      if (line) doc.text(line, x, layout.y);
      layout.y += height;
    });
    if (paragraphIndex < paragraphs.length - 1) {
      layout.y += 1;
    }
  });
}

function drawSectionHeading(
  layout: PdfLayout,
  number: number,
  title: string
): void {
  ensureSpace(layout, 22);
  const { doc } = layout;
  const x = PAGE_MARGIN;
  setFillColor(doc, COLORS.paleGreen);
  doc.roundedRect(x, layout.y - 5.2, 9, 8, 1, 1, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(7.5);
  setTextColor(doc, COLORS.green);
  doc.text(String(number).padStart(2, "0"), x + 1.3, layout.y);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  setTextColor(doc, COLORS.navy);
  doc.text(printableText(title.toUpperCase()), x + 12, layout.y);
  setDrawColor(doc, COLORS.border);
  doc.line(x + 12, layout.y + 2.2, x + CONTENT_WIDTH, layout.y + 2.2);
  layout.y += 9;
}

function drawNarrativeBlock(
  layout: PdfLayout,
  label: string,
  value: string
): void {
  const { doc } = layout;
  const labelSize = 8;
  const valueSize = 8.8;
  const labelHeight = lineHeight(labelSize);
  const valueHeight = lineHeight(valueSize);
  const lines = wrappedLines(doc, value, CONTENT_WIDTH - 5);
  ensureSpace(layout, labelHeight + Math.min(lines.length, 1) * valueHeight + 3);

  doc.setFont("helvetica", "bold");
  doc.setFontSize(labelSize);
  setTextColor(doc, COLORS.ink);
  doc.text(printableText(label), PAGE_MARGIN, layout.y);
  layout.y += labelHeight + 0.5;

  setFillColor(doc, COLORS.green);
  doc.rect(PAGE_MARGIN, layout.y - 2.4, 0.7, 3.2, "F");
  drawWrappedText(
    layout,
    value,
    PAGE_MARGIN + 3,
    CONTENT_WIDTH - 3,
    valueSize,
    COLORS.muted
  );
  layout.y += 2.5;
}

function drawSummaryCards(layout: PdfLayout): void {
  const health = getValue(
    layout.report,
    "Machine Health Assessment",
    "Overall machine health assessment (model-derived)"
  );
  const probability = getValue(
    layout.report,
    "Machine Health Assessment",
    "Failure probability"
  );
  const threshold = getValue(
    layout.report,
    "Predictive Maintenance Analysis",
    "Prediction threshold"
  );
  const healthRisk = getValue(
    layout.report,
    "Machine Health Assessment",
    "Risk classification"
  ).toLowerCase()
    .includes("at or above");
  const cards = [
    { label: "MACHINE HEALTH", value: health, accent: healthRisk ? COLORS.orange : COLORS.green },
    { label: "FAILURE PROBABILITY", value: probability, accent: COLORS.orange },
    { label: "MODEL THRESHOLD", value: threshold, accent: COLORS.navy },
  ];
  const gap = 4;
  const cardWidth = (CONTENT_WIDTH - gap * 2) / 3;
  const cardTextWidth = cardWidth - 10;
  const cardLines = cards.map((card) =>
    wrappedLines(layout.doc, card.value, cardTextWidth)
  );
  const cardHeight = Math.max(
    24,
    ...cardLines.map((lines) => 13 + lines.length * lineHeight(8.7))
  );
  ensureSpace(layout, cardHeight + 2);

  cards.forEach((card, index) => {
    const x = PAGE_MARGIN + index * (cardWidth + gap);
    const y = layout.y - 4;
    setFillColor(layout.doc, COLORS.white);
    setDrawColor(layout.doc, COLORS.border);
    layout.doc.roundedRect(x, y, cardWidth, cardHeight, 1.5, 1.5, "FD");
    setFillColor(layout.doc, card.accent);
    layout.doc.roundedRect(x, y, 1.5, cardHeight, 0.5, 0.5, "F");

    layout.doc.setFont("helvetica", "bold");
    layout.doc.setFontSize(6.8);
    setTextColor(layout.doc, COLORS.muted);
    layout.doc.text(card.label, x + 5, y + 7);

    layout.doc.setFont("helvetica", "bold");
    layout.doc.setFontSize(8.7);
    setTextColor(layout.doc, COLORS.navy);
    layout.doc.text(cardLines[index], x + 5, y + 14);
  });
  layout.y += cardHeight + 3;
}

interface TableRow {
  cells: string[];
  rightAligned?: number[];
}

function drawTable(
  layout: PdfLayout,
  headers: string[],
  rows: TableRow[],
  columnWidths: number[]
): void {
  const headerHeight = 8.5;
  const fontSize = 8;
  const rowLineHeight = lineHeight(fontSize);
  const drawHeader = () => {
    let x = PAGE_MARGIN;
    setFillColor(layout.doc, COLORS.navy);
    layout.doc.rect(PAGE_MARGIN, layout.y - 5.5, CONTENT_WIDTH, headerHeight, "F");
    layout.doc.setFont("helvetica", "bold");
    layout.doc.setFontSize(7.5);
    setTextColor(layout.doc, COLORS.white);
    headers.forEach((header, index) => {
      layout.doc.text(printableText(header), x + 3, layout.y);
      x += columnWidths[index];
    });
    layout.y += headerHeight;
  };

  ensureSpace(layout, headerHeight + rowLineHeight + 5);
  drawHeader();

  rows.forEach((row, rowIndex) => {
    const cellLines = row.cells.map((cell, index) =>
      wrappedLines(layout.doc, cell, columnWidths[index] - 6)
    );
    const rowHeight =
      Math.max(1, ...cellLines.map((lines) => lines.length)) *
        rowLineHeight +
      4;
    if (layout.y + rowHeight > CONTENT_BOTTOM) {
      startNewPage(layout);
      drawHeader();
    }

    const rowTop = layout.y - 5.5;
    setFillColor(
      layout.doc,
      rowIndex % 2 === 0 ? COLORS.pale : COLORS.white
    );
    setDrawColor(layout.doc, COLORS.border);
    layout.doc.rect(PAGE_MARGIN, rowTop, CONTENT_WIDTH, rowHeight, "FD");

    let x = PAGE_MARGIN;
    cellLines.forEach((lines, index) => {
      layout.doc.setFont("helvetica", "normal");
      layout.doc.setFontSize(fontSize);
      setTextColor(layout.doc, COLORS.ink);
      lines.forEach((line, lineIndex) => {
        const y = layout.y + lineIndex * rowLineHeight;
        if (row.rightAligned?.includes(index)) {
          layout.doc.text(line, x + columnWidths[index] - 3, y, {
            align: "right",
          });
        } else {
          layout.doc.text(line, x + 3, y);
        }
      });
      x += columnWidths[index];
    });
    layout.y += rowHeight;
  });
  layout.y += 3;
}

function parseShapContributions(value: string): ShapContribution[] {
  const pattern =
    /^(.+): input (-?(?:\d+\.?\d*|\.\d+)), SHAP (-?(?:\d+\.?\d*|\.\d+)) \((increases risk|reduces risk)\)$/gm;
  const contributions: ShapContribution[] = [];

  for (const match of value.matchAll(pattern)) {
    const inputValue = Number(match[2]);
    const shapValue = Number(match[3]);
    const direction = match[4];
    if (
      !Number.isFinite(inputValue) ||
      !Number.isFinite(shapValue) ||
      (direction !== "increases risk" && direction !== "reduces risk")
    ) {
      continue;
    }
    contributions.push({
      feature: match[1],
      inputValue,
      shapValue,
      direction,
    });
  }
  return contributions;
}

function drawShapChart(
  layout: PdfLayout,
  contributions: ShapContribution[]
): void {
  const { doc } = layout;
  const labelWidth = 68;
  const chartX = PAGE_MARGIN + labelWidth + 3;
  const chartWidth = 72;
  const valueX = PAGE_MARGIN + CONTENT_WIDTH;
  const zeroX = chartX + chartWidth / 2;
  const rowHeights = contributions.map((item) => {
    const label = `${item.feature} (input ${item.inputValue})`;
    return Math.max(
      9,
      wrappedLines(doc, label, labelWidth - 2).length * lineHeight(7.2) + 2
    );
  });
  const totalHeight = rowHeights.reduce((total, height) => total + height, 0);
  const fitsOnOnePage = totalHeight + 9 <= CONTENT_BOTTOM - 28;
  if (fitsOnOnePage) {
    ensureSpace(layout, totalHeight + 9);
  }

  const maxMagnitude = Math.max(
    ...contributions.map((item) => Math.abs(item.shapValue)),
    0.000001
  );
  const firstY = layout.y;
  const bottomY = firstY + totalHeight;
  if (fitsOnOnePage) {
    setDrawColor(doc, COLORS.border);
    doc.line(zeroX, firstY - 1, zeroX, bottomY - 1);
  }

  contributions.forEach((item, index) => {
    const rowHeight = rowHeights[index];
    if (!fitsOnOnePage) {
      ensureSpace(layout, rowHeight + 1);
    }
    const centerY = layout.y + rowHeight / 2 - 1;
    const label = `${item.feature} (input ${item.inputValue})`;
    const labelLines = wrappedLines(doc, label, labelWidth - 2);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(7.2);
    setTextColor(doc, COLORS.ink);
    doc.text(labelLines, PAGE_MARGIN, layout.y + 1);

    setDrawColor(doc, COLORS.border);
    doc.line(chartX, centerY, chartX + chartWidth, centerY);
    if (!fitsOnOnePage) {
      doc.line(zeroX, layout.y - 1, zeroX, layout.y + rowHeight - 1);
    }
    const magnitude = (Math.abs(item.shapValue) / maxMagnitude) * (chartWidth / 2 - 2);
    const isIncrease = item.direction === "increases risk";
    setFillColor(doc, isIncrease ? COLORS.orange : COLORS.green);
    if (magnitude > 0) {
      doc.roundedRect(
        isIncrease ? zeroX : zeroX - magnitude,
        centerY - 1.6,
        magnitude,
        3.2,
        0.8,
        0.8,
        "F"
      );
    }

    doc.setFont("helvetica", "bold");
    doc.setFontSize(7.2);
    setTextColor(doc, isIncrease ? COLORS.orange : COLORS.green);
    doc.text(item.shapValue.toFixed(5), valueX, centerY + 1, {
      align: "right",
    });
    layout.y += rowHeight;
  });

  layout.y = bottomY + 3;
}

function drawFooter(doc: jsPDF, pageNumber: number, pageCount: number): void {
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  setDrawColor(doc, COLORS.border);
  doc.line(PAGE_MARGIN, pageHeight - 14, pageWidth - PAGE_MARGIN, pageHeight - 14);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(7);
  setTextColor(doc, COLORS.muted);
  doc.text(
    "AI-assisted decision support; verify findings with qualified personnel.",
    PAGE_MARGIN,
    pageHeight - 8
  );
  doc.setFont("helvetica", "bold");
  setTextColor(doc, COLORS.navy);
  doc.text(`${pageNumber} / ${pageCount}`, pageWidth - PAGE_MARGIN, pageHeight - 8, {
    align: "right",
  });
}

export async function createMaintenanceReportPdf(
  report: MaintenanceReport
): Promise<jsPDF> {
  const { jsPDF: JsPDF } = await import("jspdf");
  const doc = new JsPDF({
    orientation: "portrait",
    format: "a4",
    unit: "mm",
    compress: true,
  });
  const layout: PdfLayout = {
    doc,
    report,
    y: 0,
    pageWidth: doc.internal.pageSize.getWidth(),
    pageHeight: doc.internal.pageSize.getHeight(),
  };
  layout.y = drawCoverHeader(layout);
  doc.setProperties({
    title: "BIHORVA Maintenance Report",
    subject: `Predictive maintenance report ${report.reportId}`,
    creator: "BIHORVA",
  });

  drawSectionHeading(layout, 1, "Executive Summary");
  drawSummaryCards(layout);

  drawSectionHeading(layout, 2, "Machine Sensor Readings");
  const sensorRows = SENSOR_FIELDS.map((sensor) => {
    const entry = findEntryByPrefix(
      report,
      "Machine Sensor Information",
      sensor.prefix
    );
    return {
      cells: [sensor.label, cleanValue(entry?.value), sensor.unit],
      rightAligned: [1],
    };
  });
  drawTable(layout, ["MEASUREMENT", "READING", "UNIT"], sensorRows, [
    92,
    48,
    38,
  ]);
  drawNarrativeBlock(
    layout,
    "Reading source",
    getValue(report, "Machine Sensor Information", "Reading source")
  );

  drawSectionHeading(layout, 3, "Predictive Failure Analysis");
  [
    ["Predicted failure information", "Predicted failure information"],
    ["Failure prediction model", "Failure prediction model"],
    ["Anomaly detection model", "Anomaly detection model"],
    ["Prediction threshold", "Prediction threshold"],
    ["Recommended maintenance action", "Recommended maintenance action"],
  ].forEach(([label, entryLabel]) => {
    drawNarrativeBlock(
      layout,
      label,
      getValue(report, "Predictive Maintenance Analysis", entryLabel)
    );
  });

  drawSectionHeading(layout, 4, "Anomaly Detection");
  [
    ["Anomaly status", "Anomaly status"],
    ["Anomaly score", "Anomaly score"],
    ["Abnormal sensor readings", "Abnormal sensor readings"],
    ["Explanation of detected anomaly", "Explanation of detected anomaly"],
    ["Interpretation", "Interpretation"],
  ].forEach(([label, entryLabel]) => {
    drawNarrativeBlock(
      layout,
      label,
      getValue(report, "Anomaly Detection", entryLabel)
    );
  });

  drawSectionHeading(layout, 5, "SHAP Feature Contributions");
  const shapInformation = getValue(
    report,
    "Explainable AI",
    "Feature contribution information"
  );
  const contributions =
    shapInformation === NOT_AVAILABLE
      ? []
      : parseShapContributions(shapInformation);
  if (contributions.length > 0) {
    drawWrappedText(
      layout,
      "Contribution bars use the returned SHAP values. Orange indicates increased predicted risk; green indicates reduced predicted risk.",
      PAGE_MARGIN,
      CONTENT_WIDTH,
      8,
      COLORS.muted
    );
    layout.y += 2;
    drawShapChart(layout, contributions);
    const explanation = getValue(
      report,
      "Explainable AI",
      "Explanation of the prediction"
    );
    if (explanation !== NOT_AVAILABLE) {
      drawNarrativeBlock(layout, "Interpretation", explanation);
    }
  } else {
    drawNarrativeBlock(
      layout,
      "Feature contribution information",
      NOT_AVAILABLE
    );
  }

  drawSectionHeading(layout, 6, "Maintenance Action Plan");
  [
    ["01 | Maintenance priority", "Maintenance priority (derived)"],
    ["02 | Model-identified issue", "Identified issue (model output)"],
    ["03 | Recommended corrective action", "Recommended corrective action"],
  ].forEach(([label, entryLabel]) => {
    drawNarrativeBlock(
      layout,
      label,
      getValue(report, "Maintenance Recommendations", entryLabel)
    );
  });

  drawSectionHeading(layout, 7, "Engineer Remarks & Follow-up");
  [
    ["Machine ID", "Machine ID"],
    ["Machine name", "Machine name"],
    ["Reporting period", "Reporting period"],
    ["Report generated by", "Report generated by"],
  ].forEach(([label, entryLabel]) => {
    drawNarrativeBlock(
      layout,
      label,
      getValue(report, "Report Information", entryLabel)
    );
  });
  drawNarrativeBlock(
    layout,
    "Engineer remarks",
    getValue(report, "Maintenance Recommendations", "Maintenance notes")
  );
  drawNarrativeBlock(
    layout,
    "Inspection follow-up",
    getValue(
      report,
      "Maintenance Recommendations",
      "Follow-up inspection recommendation"
    )
  );

  drawSectionHeading(layout, 8, "Technical Disclaimer");
  drawNarrativeBlock(
    layout,
    "Important",
    getValue(report, "Disclaimer", "Important")
  );

  const pageCount = doc.getNumberOfPages();
  for (let page = 1; page <= pageCount; page += 1) {
    doc.setPage(page);
    drawFooter(doc, page, pageCount);
  }
  return doc;
}

export async function downloadMaintenanceReportPdf(
  report: MaintenanceReport
): Promise<void> {
  const generatedAt = new Date(report.generatedAt);
  if (Number.isNaN(generatedAt.getTime())) {
    throw new Error("Cannot generate PDF: report generation date is invalid.");
  }
  const reportDate = generatedAt.toISOString().slice(0, 10);
  const doc = await createMaintenanceReportPdf(report);
  doc.save(`BIHORVA_Maintenance_Report_${reportDate}.pdf`);
}
