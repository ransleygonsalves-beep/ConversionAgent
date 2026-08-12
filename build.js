const esbuild = require("esbuild");
const fs = require("fs");
const path = require("path");

const isWatch = process.argv.includes("--watch");

const ROOT = __dirname;
const HTML_TEMPLATE_PATH = path.join(ROOT, "src", "ui.html");
const HTML_OUTPUT_PATH = path.join(ROOT, "dist", "ui.html");
const SCRIPT_PLACEHOLDER = '<script id="ui-script" src="./ui.ts"></script>';

function inlineUIScript() {
  const htmlTemplate = fs.readFileSync(HTML_TEMPLATE_PATH, "utf8");
  const jsBundle = fs.readFileSync(path.join(ROOT, "dist", "ui.js"), "utf8");

  if (!htmlTemplate.includes(SCRIPT_PLACEHOLDER)) {
    throw new Error(`Expected placeholder "${SCRIPT_PLACEHOLDER}" not found in src/ui.html`);
  }

  const finalHtml = htmlTemplate.replace(SCRIPT_PLACEHOLDER, `<script>\n${jsBundle}\n</script>`);

  fs.mkdirSync(path.dirname(HTML_OUTPUT_PATH), { recursive: true });
  fs.writeFileSync(HTML_OUTPUT_PATH, finalHtml, "utf8");
  console.log("[build] inlined dist/ui.js into dist/ui.html");
}

const inlineHtmlPlugin = {
  name: "inline-html",
  setup(pluginBuild) {
    pluginBuild.onEnd((result) => {
      if (result.errors.length === 0) {
        inlineUIScript();
      }
    });
  },
};

async function main() {
  const codeConfig = {
    entryPoints: ["src/code.ts"],
    bundle: true,
    outfile: "dist/code.js",
    target: "es2017",
    format: "iife",
    logLevel: "info",
  };

  const uiConfig = {
    entryPoints: ["src/ui.ts"],
    bundle: true,
    outfile: "dist/ui.js",
    target: "es2017",
    format: "iife",
    logLevel: "info",
    plugins: [inlineHtmlPlugin],
  };

  if (isWatch) {
    const codeContext = await esbuild.context(codeConfig);
    const uiContext = await esbuild.context(uiConfig);
    await codeContext.watch();
    await uiContext.watch();
    console.log("[build] watching for changes…");
  } else {
    await esbuild.build(codeConfig);
    await esbuild.build(uiConfig);
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
