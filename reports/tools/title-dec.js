// Титульный лист отчёта о производственной практике (7 семестр)
// по официальному образцу кафедры «Автоматика» НИЯУ МИФИ (books/7_sem_official/Титул_отчета (Б22-603,604,605).doc).
const d = require("docx");

const FONT = "Times New Roman";
const TOTAL_W = 9638; // ширина текстового поля: 210 - 30 - 15 = 165 мм
const NONE = { style: d.BorderStyle.NONE, size: 0, color: "FFFFFF" };
const LINE = { style: d.BorderStyle.SINGLE, size: 6, color: "000000" };
const NO_BORDERS = { top: NONE, bottom: NONE, left: NONE, right: NONE };
const BOTTOM_ONLY = { top: NONE, bottom: LINE, left: NONE, right: NONE };

function p(children, opts = {}) {
  return {
    raw: new d.Paragraph({
      children: typeof children === "string"
        ? [new d.TextRun({ text: children, font: FONT, size: opts.size || 28, bold: opts.bold })]
        : children,
      alignment: opts.align || d.AlignmentType.CENTER,
      spacing: { line: opts.line || 240, before: opts.before || 0, after: opts.after || 0 },
      border: opts.border,
    }),
  };
}

function sigTable(rows, colWidths) {
  return {
    raw: new d.Table({
      width: { size: TOTAL_W, type: d.WidthType.DXA },
      columnWidths: colWidths,
      borders: d.TableBorders.NONE,
      rows: rows.map((r) =>
        new d.TableRow({
          cantSplit: true,
          children: r.cells.map((c, ci) =>
            new d.TableCell({
              width: { size: colWidths[ci], type: d.WidthType.DXA },
              borders: c.underline ? BOTTOM_ONLY : NO_BORDERS,
              margins: { top: r.top ?? 20, bottom: r.bottom ?? 10, left: 40, right: 40 },
              verticalAlign: d.VerticalAlign.BOTTOM,
              children: [
                new d.Paragraph({
                  alignment: c.align || d.AlignmentType.LEFT,
                  spacing: { line: 240, before: 0, after: 0 },
                  children: [
                    new d.TextRun({
                      text: c.text || "",
                      font: FONT,
                      size: c.size || 28,
                      bold: c.bold,
                    }),
                  ],
                }),
              ],
            })
          ),
        })
      ),
    }),
  };
}

module.exports = function decTitle({ theme }) {
  // Ширины столбцов для блока подписей (сумма = 9638 DXA):
  // [роль (3300), пробел (120), подпись (2000), пробел (220), ФИО (3998)]
  const sigW = [3300, 120, 2000, 220, 3998];
  // Ширины для строки «на тему» (сумма = 9638 DXA)
  const themeW = [1200, 8438];

  return [
    // Шапка министерства + жирная горизонтальная линия под ней (как в официальном .doc)
    p("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", {
      size: 22,
      after: 80,
      border: { bottom: { style: d.BorderStyle.SINGLE, size: 24, color: "000000", space: 3 } },
    }),
    p(
      [
        new d.TextRun({ text: "Федеральное государственное автономное образовательное учреждение", font: FONT, size: 22 }),
        new d.TextRun({ break: 1 }),
        new d.TextRun({ text: "высшего образования", font: FONT, size: 22 }),
      ],
      { before: 40, after: 40, line: 240 }
    ),
    p("«НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ ЯДЕРНЫЙ УНИВЕРСИТЕТ «МИФИ»", {
      size: 22,
      bold: true,
      after: 220,
    }),
    p("Институт физико-технических интеллектуальных систем (ИФТИС)", {
      size: 28,
      after: 220,
    }),
    p("Кафедра «Автоматика»", {
      size: 28,
      after: 1100,
    }),

    // Название вида отчёта (как в официальном .doc)
    p(
      [
        new d.TextRun({ text: "ОТЧЕТ О ПРОИЗВОДСТВЕННОЙ ПРАКТИКЕ", font: FONT, size: 28, bold: true }),
        new d.TextRun({ break: 1 }),
        new d.TextRun({ text: "(НАУЧНО-ИССЛЕДОВАТЕЛЬСКОЙ РАБОТЕ, НА БАЗОВЫХ", font: FONT, size: 28, bold: true }),
        new d.TextRun({ break: 1 }),
        new d.TextRun({ text: "ПРЕДПРИЯТИЯХ)", font: FONT, size: 28, bold: true }),
        new d.TextRun({ break: 1 }),
        new d.TextRun({ text: "(7 семестр)", font: FONT, size: 28, bold: true }),
      ],
      { line: 260, after: 420 }
    ),

    // Тема работы на подчёркнутых строках (как в официальном .doc)
    sigTable(
      [
        {
          top: 40, bottom: 20,
          cells: [
            { text: "на тему", size: 28, align: d.AlignmentType.LEFT },
            { text: "Интерактивный ассистент для поддержки принятия решений", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
      ],
      themeW
    ),
    sigTable(
      [
        {
          top: 60, bottom: 20,
          cells: [
            { text: "операторами АЭС на основе формирования и верификации", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
        {
          top: 60, bottom: 20,
          cells: [
            { text: "гипотез о состоянии системы", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
      ],
      [TOTAL_W]
    ),

    p("", { size: 24, after: 560 }),

    // Блок подписей: Студент и Руководитель практики
    sigTable(
      [
        {
          top: 20, bottom: 10,
          cells: [
            { text: "Студент гр. Б23-605", size: 28 },
            { text: "", size: 28 },
            { text: "", size: 28, underline: true },
            { text: "", size: 28 },
            { text: "Шелманова Ева Олеговна", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
        {
          top: 0, bottom: 120,
          cells: [
            { text: "", size: 20 },
            { text: "", size: 20 },
            { text: "(подпись)", size: 20, align: d.AlignmentType.CENTER },
            { text: "", size: 20 },
            { text: "(ФИО)", size: 20, align: d.AlignmentType.CENTER },
          ],
        },
        {
          top: 40, bottom: 10,
          cells: [
            { text: "*Руководитель практики", size: 28 },
            { text: "", size: 28 },
            { text: "", size: 28, underline: true },
            { text: "", size: 28 },
            { text: "Толоконский Андрей Олегович", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
        {
          top: 0, bottom: 80,
          cells: [
            { text: "", size: 20 },
            { text: "", size: 20 },
            { text: "(подпись)", size: 20, align: d.AlignmentType.CENTER },
            { text: "", size: 20 },
            { text: "(ФИО)", size: 20, align: d.AlignmentType.CENTER },
          ],
        },
      ],
      sigW
    ),

    // Должность, учёная степень и звание руководителя
    sigTable(
      [
        {
          top: 40, bottom: 10,
          cells: [
            { text: "к.т.н., доцент кафедры «Теплофизика» НИЯУ МИФИ", size: 28, align: d.AlignmentType.CENTER, underline: true },
          ],
        },
        {
          top: 0, bottom: 40,
          cells: [
            { text: "(должность, ученая степень и звание)", size: 20, align: d.AlignmentType.CENTER },
          ],
        },
      ],
      [TOTAL_W]
    ),

    p("М.П.", { align: d.AlignmentType.LEFT, size: 28, before: 80, after: 1100 }),

    // Строка защиты и оценки
    p("Работа защищена _______________ с оценкой ____________, ECTS _____.", {
      align: d.AlignmentType.LEFT,
      size: 28,
      after: 1200,
    }),

    // Примечание со звёздочкой
    p("* если руководитель не является сотрудником НИЯУ МИФИ, его подпись заверяется печатью отдела кадров по месту работы", {
      align: d.AlignmentType.LEFT,
      size: 20,
      line: 240,
      after: 420,
    }),

    // Город и год
    p("Москва 2026 г.", { size: 28, align: d.AlignmentType.CENTER }),
  ];
};
