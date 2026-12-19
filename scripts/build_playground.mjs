#!/usr/bin/env node
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const outDir = path.join(rootDir, '_site');
const webDir = path.join(rootDir, 'web');
const skipMoon = process.argv.includes('--skip-moon');

function run(cmd) {
  console.log(`[build_playground] $ ${cmd}`);
  execSync(cmd, { cwd: rootDir, stdio: 'inherit' });
}

if (!skipMoon) {
  run('moon build --release --target wasm-gc playground');
  run('moon build --release --target js playground');
}

const wasmSrc = path.join(rootDir, '_build', 'wasm-gc', 'release', 'build', 'playground', 'playground.wasm');
const jsSrc = path.join(rootDir, '_build', 'js', 'release', 'build', 'playground', 'playground.js');

if (!fs.existsSync(wasmSrc)) {
  throw new Error(`Missing built wasm-gc artifact: ${wasmSrc}`);
}
if (!fs.existsSync(jsSrc)) {
  throw new Error(`Missing built js artifact: ${jsSrc}`);
}

fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(outDir, { recursive: true });

for (const file of fs.readdirSync(webDir)) {
  fs.copyFileSync(path.join(webDir, file), path.join(outDir, file));
}

fs.copyFileSync(wasmSrc, path.join(outDir, 'moonqp.wasm'));
fs.copyFileSync(jsSrc, path.join(outDir, 'moonqp.js'));
fs.writeFileSync(path.join(outDir, '.nojekyll'), '');

const wasmSize = (fs.statSync(path.join(outDir, 'moonqp.wasm')).size / 1024).toFixed(1);
const jsSize = (fs.statSync(path.join(outDir, 'moonqp.js')).size / 1024).toFixed(1);
console.log(`[build_playground] Ready in _site/ (moonqp.wasm: ${wasmSize} KB, moonqp.js: ${jsSize} KB)`);
