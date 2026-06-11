// Records the README demo GIF source video against a running dev stack
// (API on :8000, dashboard on :5173). Output: dashboard/recordings/*.webm
import { chromium } from "playwright";

const URL = "http://localhost:5173";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const browser = await chromium.launch();
const context = await browser.newContext({
  viewport: { width: 1280, height: 800 },
  recordVideo: { dir: "recordings", size: { width: 1280, height: 800 } },
});
const page = await context.newPage();

await page.goto(URL);
await page.waitForSelector(".fleet-card", { timeout: 15000 });

// Let the charts fill with nominal walking-gait telemetry.
await sleep(6000);

const cards = page.locator(".fleet-card");

// Focus the second robot.
await cards.nth(1).click();
await sleep(3000);

// Inject overheat: status -> warning, temp trace climbs in the health chart.
await cards.nth(1).locator("select").selectOption("overheat");
await sleep(8000);

// Inject imu_dropout on the third robot: status -> fault (red).
await cards.nth(2).locator("select").selectOption("imu_dropout");
await sleep(1500);
await cards.nth(2).click(); // show the frozen IMU chart
await sleep(5000);

// Clear both faults, fleet recovers to nominal.
await cards.nth(2).getByRole("button", { name: "clear" }).click();
await cards.nth(1).getByRole("button", { name: "clear" }).click();
await cards.nth(1).click();
await sleep(4000);

const video = page.video();
await context.close();
console.log("VIDEO:" + (await video.path()));
await browser.close();
