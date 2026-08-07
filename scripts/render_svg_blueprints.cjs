#!/usr/bin/env node
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");
const { chromium } = require("playwright");

async function main() {
  const dir = process.argv[2] || "outputs/phantasia_rich_benchmark_blueprints";
  const absDir = path.resolve(dir);
  const svgs = fs
    .readdirSync(absDir)
    .filter((name) => name.endsWith(".svg"))
    .sort();

  const chromeCandidates = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
  ];
  const executablePath = chromeCandidates.find((candidate) => fs.existsSync(candidate));
  const browser = await chromium.launch({
    headless: true,
    ...(executablePath ? { executablePath } : {}),
  });
  const page = await browser.newPage({
    viewport: { width: 1800, height: 1050 },
    deviceScaleFactor: 1,
  });

  for (const name of svgs) {
    const svgPath = path.join(absDir, name);
    const pngPath = svgPath.replace(/\.svg$/, ".png");
    await page.goto(pathToFileURL(svgPath).href);
    await page.screenshot({
      path: pngPath,
      clip: { x: 0, y: 0, width: 1800, height: 1050 },
      timeout: 10000,
    });
    console.log(`${name} -> ${path.basename(pngPath)}`);
  }

  await browser.close();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
