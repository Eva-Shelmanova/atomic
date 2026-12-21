// Сборка документа из разметки reports/src/*.md (ГОСТ 7.32-2017).
//   node build-doc.js dec|vkr [--pages N]
// Ссылки [@ключ] нумеруются по первому упоминанию (refs.js); {stat:…} в тексте заменяются статистикой документа:
// pages (передаётся после первой сборки PDF), figs, tabs, refs, apps.
const fs = require("fs");
const path = require("path");
const { build } = require("./gost");
const refs = require("./refs");
const root = path.resolve(__dirname, "..");
const THEME = "Интерактивный ассистент для поддержки принятия решений операторами АЭС на основе формирования и верификации гипотез о состоянии системы";

const DOCS = {
  dec: {
    src: "src/dec-report.md",
    out: "Отчёт по производственной практике (декабрь 2026).docx",
    title: () => ({
      docTitle: "Отчёт по производственной практике (7 семестр)",
      lines: require("./title")({ kind: "ОТЧЁТ ПО ЗАДАНИЮ НА ПРОИЗВОДСТВЕННУЮ ПРАКТИКУ", subtitle: "(научно-исследовательскую работу, на базовых предприятиях)\\n(7 семестр)", theme: THEME }),
    }),
  },
  vkr: {
    src: "src/vkr.md",
    out: "ВКР бакалавра (Шелманова Е. О.).docx",
    title: () => ({ docTitle: "Выпускная квалификационная работа бакалавра", lines: require("./title-vkr")({ theme: THEME }) }),
  },
};

const which = process.argv[2];
const cfg = DOCS[which];
if (!cfg) throw new Error("укажите dec или vkr");
const pi = process.argv.indexOf("--pages");
const pages = pi > 0 ? process.argv[pi + 1] : "??";

let src = fs.readFileSync(path.join(root, cfg.src), "utf8");
const order = [];
src = src.replace(/\[(@[^\]]+)\]/g, (_, inner) => {
  const nums = inner.split(",").map((k) => k.trim().replace(/^@/, "")).map((k) => {
    if (!refs[k]) throw new Error(`нет источника ${k}`);
    if (!order.includes(k)) order.push(k);
    return order.indexOf(k) + 1;
  }).sort((a, b) => a - b);
  return `[${nums.join(", ")}]`;
});
src = src.replace("@references", order.map((k, i) => `${i + 1}) ${refs[k]}`).join("\n"));
const lines = src.split("\n");
const stat = {
  pages,
  figs: lines.filter((l) => l.startsWith("@figure")).length,
  tabs: lines.filter((l) => l.startsWith("@table")).length,
  refs: order.length,
  apps: lines.filter((l) => /^#\* Приложение/i.test(l)).length,
};
src = src.replace(/\{stat:(\w+)\}/g, (_, k) => String(stat[k]));
const tmp = path.join(root, "src", `.${which}.resolved.md`);
fs.writeFileSync(tmp, src);
build({ srcFile: tmp, outFile: path.join(root, cfg.out), title: cfg.title() }).then((c) => {
  console.log(`ok ${cfg.out}: ${c.tableNo} табл., ${c.figNo} рис., ${c.eqNo} формул, ${order.length} источн., ${stat.apps} прил.`);
  fs.unlinkSync(tmp);
});
