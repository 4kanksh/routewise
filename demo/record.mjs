// Records the demo video by driving the real app in Chrome. Nothing on screen is faked: the
// question is answered live by the agents. The long wait while they work is sped up afterwards.
// Needs: the app running (python app/app.py), Google Chrome, ffmpeg. Usage: npm install && npm run record
import { setTimeout as sleep } from 'node:timers/promises';
import { execFileSync } from 'node:child_process';
import puppeteer from 'puppeteer-core';

const CHROME = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const FFMPEG = process.env.FFMPEG ?? 'ffmpeg';
const APP = process.env.APP_URL ?? 'http://127.0.0.1:7860';
const QUESTION = process.env.QUESTION ?? 'How does LoRA reduce the memory needed to fine-tune a large language model?';
// Drawn at 125% so the app's text stays readable, then saved as 1280x720.
const SIZE = { width: 1024, height: 576, deviceScaleFactor: 1.25 };
const WAIT_SECONDS = 20; // the agents' working time is squeezed into about this long

const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, defaultViewport: SIZE, args: ['--hide-scrollbars', '--force-color-profile=srgb'] });
const page = await browser.newPage();
page.setDefaultTimeout(20_000);

/** Shows a caption along the bottom of the screen. */
async function caption(message) {
  await page.evaluate((value) => {
    let bar = document.getElementById('demo-caption');
    if (!bar) {
      bar = document.createElement('div');
      bar.id = 'demo-caption';
      bar.style.cssText = 'pointer-events:none;position:fixed;left:50%;bottom:14px;transform:translateX(-50%);z-index:9999;background:#ffb454;color:#10202c;font:600 19px "Segoe UI",sans-serif;padding:11px 20px;border-radius:8px;box-shadow:0 6px 24px #0005;width:max-content;max-width:1150px;text-align:center';
      document.body.append(bar);
    }
    bar.textContent = value;
    bar.style.display = value ? 'block' : 'none';
  }, message);
}

async function card(title, lines) {
  await page.setContent(`<body style="margin:0;height:100vh;display:grid;align-content:center;padding:0 70px;background:#0f2a3d;color:#fff;font-family:Segoe UI,sans-serif">
    <h1 style="font-size:52px;margin:0 0 16px">${title}</h1>${lines.map((l) => `<p style="font-size:21px;margin:7px 0;color:#d5e0e7">${l}</p>`).join('')}</body>`);
}

/** Chrome only sends frames when something changes, so nudge a still screen to keep it in the video. */
async function hold(ms) {
  for (let i = 0; i < ms / 100; i++) {
    await page.evaluate((n) => { document.body.style.paddingBottom = `${n % 2}px`; }, i);
    await sleep(100);
  }
}

async function openApp() {
  await page.goto(APP);
  await page.waitForSelector('textarea');
  await page.addStyleTag({ content: 'footer { display: none !important; }' });
}
const pageText = () => page.evaluate(() => document.body.innerText);
/** Waits for text to appear with short checks, so a long run never hits the browser's call timeout. */
async function waitForText(text, limitMs) {
  const end = Date.now() + limitMs;
  while (Date.now() < end) {
    if ((await pageText()).includes(text)) return;
    await sleep(1000);
  }
  throw new Error(`Timed out waiting for "${text}"`);
}
async function smoothScroll(pixels, ms) {
  const steps = Math.round(ms / 50);
  for (let i = 0; i < steps; i++) {
    await page.evaluate((dy) => window.scrollBy(0, dy), pixels / steps);
    await sleep(50);
  }
}

await page.goto(APP);
await page.waitForSelector('textarea');
const recorder = await page.screencast({ path: 'raw.webm', ffmpegPath: FFMPEG, fps: 30 });
const t0 = Date.now();
const marks = {};
try {
  await card('RouteWise', ['A multi-agent research assistant.', 'Agents search the web, take cited notes, write a report and fact-check it,', 'while a router decides which agent goes next.']);
  await hold(5000);

  await openApp();
  await caption('Ask any research question');
  const box = await page.$('textarea');
  await box.click();
  await box.type(QUESTION, { delay: 28 });
  await hold(800);
  const button = await page.waitForSelector('::-p-xpath(//button[normalize-space()="Research"])', { visible: true });
  await button.click();

  await caption('After every step, the router picks the next agent: search, read, write or fact-check');
  await waitForText('Router chose', 120_000);
  await hold(4000);
  marks.fastStart = (Date.now() - t0) / 1000;
  await caption('Sped up: the real run takes a few minutes on free API quotas');
  await waitForText('LLM calls', 900_000);
  marks.fastEnd = (Date.now() - t0) / 1000;

  await caption('A cited report, plus the route the router took, the time, the LLM calls and the cost');
  await hold(5000);
  await caption('');
  await smoothScroll(700, 4000);
  await hold(2500);
  await caption('Every claim points to a numbered source the agents actually read');
  const height = await page.evaluate(() => document.body.scrollHeight);
  await smoothScroll(height, 6000);
  await hold(4000);

  await card('How it works', [
    'LangGraph wires four agents to a router that decides each next step',
    'Every LLM router decision is logged to train a small, fast classifier to replace it',
    'LiteLLM with automatic fallback across models when a quota runs out',
    'MLflow for experiments, Docker, and GitHub Actions CI',
  ]);
  await hold(6000);
  await recorder.stop();

  const text = await pageText().catch(() => '');
  if (text.includes('Something went wrong')) throw new Error('The app reported an error');

  // Keep the start and end at normal speed and squeeze the agents' working time.
  const { fastStart: a, fastEnd: b } = marks;
  const speed = Math.max(1, (b - a) / WAIT_SECONDS);
  const filter = [
    `[0:v]trim=0:${a},setpts=PTS-STARTPTS[v0]`,
    `[0:v]trim=${a}:${b},setpts=(PTS-STARTPTS)/${speed.toFixed(3)}[v1]`,
    `[0:v]trim=${b},setpts=PTS-STARTPTS[v2]`,
    '[v0][v1][v2]concat=n=3:v=1:a=0,scale=1280:720,fps=30[out]',
  ].join(';');
  execFileSync(FFMPEG, ['-v', 'error', '-y', '-i', 'raw.webm', '-filter_complex', filter, '-map', '[out]', '-c:v', 'libx264', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', 'routewise-demo.mp4']);
  console.log(`recorded routewise-demo.mp4 (agents' ${Math.round(b - a)}s of work shown ${speed.toFixed(1)}x faster)`);
} finally {
  await browser.close();
}
