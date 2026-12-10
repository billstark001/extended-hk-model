/* Shared browser selection for offline export and regression checks. */
'use strict';
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function exists(filename) {
  return fs.access(filename).then(() => true, () => false);
}

async function launchBrowser(options = {}) {
  let executablePath;
  if (process.env.CHROME_PATH) {
    executablePath = process.env.CHROME_PATH;
    if (!await exists(executablePath)) throw new Error(`CHROME_PATH does not exist: ${executablePath}`);
  } else if (!await exists(chromium.executablePath())) {
    const macChrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
    if (process.platform === 'darwin' && await exists(macChrome)) executablePath = macChrome;
    else throw new Error('No Chromium executable is available. Run "npx playwright install chromium" or set CHROME_PATH.');
  }
  return chromium.launch({ headless: true, ...options, ...(executablePath ? { executablePath } : {}) });
}

module.exports = { launchBrowser };
