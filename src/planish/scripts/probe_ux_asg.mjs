/**
 * Live Playwright Application State Graph (ASG) & Pre/Post-Action UX Oracle.
 * Detects dead controls, fake alert/confirm/prompt stubs, orphan hidden modals,
 * JS runtime errors, and failed network responses without mutating source code.
 *
 * Resolves `playwright-core` relative to `LOUPE_BIN` (zero hardcoded user paths).
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const loupeBin = process.env.LOUPE_BIN || "";
if (!loupeBin) {
    throw new Error("Set LOUPE_BIN to locate playwright-core inside loupe/node_modules.");
}
const loupeRoot = path.resolve(path.dirname(loupeBin), "..");
const playwrightPath = require.resolve("playwright-core", {
    paths: [path.join(loupeRoot, "node_modules")],
});
const { chromium } = require(playwrightPath);

const MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
};

function parseArgs(argv) {
    const parsed = { file: "", url: "", maxControls: 24, waitMs: 800 };
    for (let index = 0; index < argv.length; index += 1) {
        const token = argv[index];
        if (token === "--file" && argv[index + 1]) {
            parsed.file = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--url" && argv[index + 1]) {
            parsed.url = String(argv[index + 1]);
            index += 1;
        } else if (token === "--max-controls" && argv[index + 1]) {
            parsed.maxControls = Math.max(1, Math.min(60, Number(argv[index + 1]) || 24));
            index += 1;
        } else if (token === "--wait" && argv[index + 1]) {
            parsed.waitMs = Math.max(100, Number(argv[index + 1]) || 800);
            index += 1;
        }
    }
    return parsed;
}

function startStaticFileServer(filePath) {
    const rootDirectory = path.dirname(filePath);
    const entryName = path.basename(filePath);
    return new Promise((resolve, reject) => {
        const server = http.createServer((request, response) => {
            const urlPath = decodeURIComponent((request.url || "/").split("?")[0]);
            const relative = urlPath === "/" ? entryName : urlPath.replace(/^\/+/, "");
            const targetPath = path.resolve(rootDirectory, relative);
            if (!targetPath.startsWith(rootDirectory) || !fs.existsSync(targetPath)) {
                response.writeHead(404);
                response.end("Not found");
                return;
            }
            const ext = path.extname(targetPath).toLowerCase();
            response.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
            fs.createReadStream(targetPath).pipe(response);
        });
        server.on("error", reject);
        server.listen(0, "127.0.0.1", () => {
            const address = server.address();
            resolve({ server, url: `http://127.0.0.1:${address.port}/${entryName}` });
        });
    });
}

async function capturePageState(page) {
    return page.evaluate(() => {
        const allNodes = document.querySelectorAll("*");
        const textBody = (document.body?.innerText || "").replace(/\s+/g, " ").trim();
        let hash = 0;
        for (let i = 0; i < textBody.length; i += 1) {
            hash = ((hash << 5) - hash + textBody.charCodeAt(i)) | 0;
        }
        const modalNodes = Array.from(document.querySelectorAll('[role="dialog"], dialog, .modal, [data-modal]'));
        const visibleModalIds = [];
        const hiddenModalIds = [];
        modalNodes.forEach((node, modalIndex) => {
            const style = getComputedStyle(node);
            const rect = node.getBoundingClientRect();
            const isOpenAttr = node.tagName === "DIALOG" ? node.hasAttribute("open") : true;
            const visible = isOpenAttr && style.display !== "none" && style.visibility !== "hidden" && Number(style.opacity) > 0.01 && rect.width > 8 && rect.height > 8;
            const identifier = node.id || node.getAttribute("aria-label") || `${node.tagName.toLowerCase()}_${modalIndex}`;
            if (visible) visibleModalIds.push(identifier);
            else hiddenModalIds.push(identifier);
        });
        const controls = Array.from(
            document.querySelectorAll('button, [role="button"], [role="tab"], a[href], select, input[type="checkbox"], input[type="radio"], details > summary')
        );
        const ariaSignature = controls.map((control) => {
            return [
                control.getAttribute("aria-selected") || "",
                control.getAttribute("aria-expanded") || "",
                control.getAttribute("aria-pressed") || "",
                control.checked ? "1" : "0",
                control.value || "",
            ].join(":");
        }).join("|");
        const activeClasses = controls.map((control) => `${control.className || ""}`).join("|");
        const visibleCount = Array.from(document.querySelectorAll("section, article, li, tr, [role='tabpanel']"))
            .filter((element) => {
                const style = getComputedStyle(element);
                return style.display !== "none" && style.visibility !== "hidden";
            }).length;
        return {
            url: location.href,
            title: document.title || "",
            dom_count: allNodes.length,
            text_len: textBody.length,
            text_hash: hash,
            visible_block_count: visibleCount,
            visible_modals: visibleModalIds,
            hidden_modals: hiddenModalIds,
            aria_signature: ariaSignature,
            class_signature: activeClasses,
        };
    });
}

async function runProbe() {
    const startMs = Date.now();
    const args = parseArgs(process.argv.slice(2));
    if (!args.file && !args.url) {
        throw new Error("Provide --file <path> or --url <url>.");
    }
    let server = null;
    let targetUrl = args.url;
    if (args.file) {
        const started = await startStaticFileServer(args.file);
        server = started.server;
        targetUrl = started.url;
    }

    const browser = await chromium.launch({
        headless: true,
        channel: "chrome",
        args: [
            "--use-angle=d3d11",
            "--enable-gpu",
            "--ignore-gpu-blocklist",  // house-lint-disable-line code/chrome-audio-output -- --disable-audio-output follows on the next line
            "--disable-audio-output",
        ],
    });

    const runtimeErrors = [];
    const failedRequests = [];
    const fakeDialogStubs = [];
    let networkActivityCount = 0;
    let activeControlLabel = "";

    try {
        const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
        const page = await context.newPage();
        page.on("pageerror", (error) => {
            runtimeErrors.push({
                kind: "pageerror",
                control: activeControlLabel || "initial_load",
                message: String(error.message || error).slice(0, 220),
            });
        });
        page.on("console", (message) => {
            if (message.type() === "error") {
                const locUrl = message.location?.()?.url || "";
                if (!locUrl.endsWith("/favicon.ico")) {
                    runtimeErrors.push({
                        kind: "console_error",
                        control: activeControlLabel || "initial_load",
                        message: String(message.text() || "").slice(0, 220),
                    });
                }
            }
        });
        page.on("response", (response) => {
            if (response.status() >= 400 && !response.url().endsWith("/favicon.ico")) {
                failedRequests.push({
                    url: response.url().slice(0, 180),
                    status: response.status(),
                    control: activeControlLabel || "initial_load",
                });
            }
        });
        page.on("request", (request) => {
            if (!request.url().endsWith("/favicon.ico")) {
                networkActivityCount += 1;
            }
        });
        page.on("dialog", async (dialog) => {
            fakeDialogStubs.push({
                type: dialog.type(),
                message: String(dialog.message() || "").slice(0, 160),
                trigger_control: activeControlLabel || "initial_load",
            });
            await dialog.dismiss().catch(() => {});
        });

        await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 20000 });
        await page.waitForTimeout(args.waitMs);

        const initialState = await capturePageState(page);
        const initialHiddenModals = new Set(initialState.hidden_modals);
        const reachedModals = new Set(initialState.visible_modals);

        const origin = new URL(targetUrl).origin;
        const candidateControls = await page.evaluate(({ maxControls, pageOrigin }) => {
            const selector = 'button, [role="button"], [role="tab"], a[href], select, input[type="checkbox"], input[type="radio"], details > summary';
            const nodes = Array.from(document.querySelectorAll(selector));
            const items = [];
            for (let nodeIndex = 0; nodeIndex < nodes.length && items.length < maxControls; nodeIndex += 1) {
                const node = nodes[nodeIndex];
                const style = getComputedStyle(node);
                const rect = node.getBoundingClientRect();
                if (style.display === "none" || style.visibility === "hidden" || Number(style.opacity) <= 0.01) continue;
                if (rect.width < 8 || rect.height < 8) continue;
                const tag = node.tagName.toLowerCase();
                const href = tag === "a" ? (node.getAttribute("href") || "") : "";
                let external = false;
                if (href && /^https?:\/\//i.test(href)) {
                    try {
                        external = new URL(href).origin !== pageOrigin;
                    } catch {
                        external = true;
                    }
                }
                const label = (
                    node.innerText
                    || node.getAttribute("aria-label")
                    || node.getAttribute("title")
                    || node.getAttribute("value")
                    || ""
                ).replace(/\s+/g, " ").trim().slice(0, 80);
                const disabled = Boolean(node.disabled || node.getAttribute("aria-disabled") === "true");
                const alreadyActiveTab = (
                    (node.getAttribute("role") === "tab" && node.getAttribute("aria-selected") === "true")
                    || (node.getAttribute("aria-pressed") === "true")
                );
                node.setAttribute("data-planish-ux-idx", String(nodeIndex));
                items.push({
                    index: nodeIndex,
                    tag,
                    role: node.getAttribute("role") || "",
                    label,
                    href,
                    external,
                    disabled,
                    alreadyActiveTab,
                    bbox: {
                        x: Math.round(rect.x),
                        y: Math.round(rect.y),
                        w: Math.round(rect.width),
                        h: Math.round(rect.height),
                    },
                });
            }
            return items;
        }, { maxControls: args.maxControls, pageOrigin: origin });

        const transitions = [];
        const deadControls = [];
        let controlsTested = 0;

        for (const control of candidateControls) {
            if (control.disabled || control.external || control.alreadyActiveTab) continue;
            // Skip normal in-page anchor jumps to non-empty hash IDs unless button/tab.
            if (control.tag === "a" && !control.role && control.href && control.href.startsWith("#") && control.href.length > 1) {
                const targetExists = await page.evaluate((hashHref) => {
                    const idName = hashHref.slice(1);
                    return Boolean(document.getElementById(idName));
                }, control.href);
                if (targetExists) continue;
            }
            controlsTested += 1;
            activeControlLabel = control.label || `${control.tag}#${control.index}`;
            const preState = await capturePageState(page);
            const errBefore = runtimeErrors.length;
            const dialogBefore = fakeDialogStubs.length;
            const netBefore = networkActivityCount;
            const locator = page.locator(`[data-planish-ux-idx="${control.index}"]`).first();
            let clickError = "";
            try {
                await locator.scrollIntoViewIfNeeded({ timeout: 1500 });
                if (control.tag === "select") {
                    const optCount = await locator.locator("option").count();
                    if (optCount > 1) {
                        const targetVal = await locator.locator("option").nth(1).getAttribute("value");
                        if (targetVal !== null) {
                            await locator.selectOption(targetVal, { timeout: 2000 });
                        }
                    }
                } else {
                    await locator.click({ timeout: 2000 });
                }
            } catch (error) {
                clickError = String(error.message || error).slice(0, 140);
            }
            await page.waitForTimeout(220);
            let postState;
            try {
                postState = await capturePageState(page);
            } catch {
                // Navigation may have occurred mid-click; treat URL change as alive.
                postState = { ...preState, url: page.url() };
            }
            for (const modalId of postState.visible_modals) {
                reachedModals.add(modalId);
            }

            const urlChanged = postState.url !== preState.url;
            const domMutated = (
                postState.dom_count !== preState.dom_count
                || postState.text_hash !== preState.text_hash
                || postState.visible_block_count !== preState.visible_block_count
            );
            const ariaChanged = (
                postState.aria_signature !== preState.aria_signature
                || postState.class_signature !== preState.class_signature
            );
            const modalOpened = postState.visible_modals.some((id) => !preState.visible_modals.includes(id));
            const dialogTriggered = fakeDialogStubs.length > dialogBefore;
            const networkTriggered = networkActivityCount > netBefore;
            const newErrors = runtimeErrors.length - errBefore;

            const isActionControl = (
                control.tag === "button"
                || control.role === "button"
                || control.role === "tab"
                || control.tag === "summary"
                || (control.tag === "a" && (control.href === "#" || control.href === "" || control.href.startsWith("javascript:")))
            );
            const noMutation = !urlChanged && !domMutated && !ariaChanged && !modalOpened && !dialogTriggered && !networkTriggered;
            const isDead = isActionControl && (noMutation || newErrors > 0);
            const transition = {
                label: activeControlLabel,
                tag: control.tag,
                role: control.role,
                url_changed: urlChanged,
                dom_mutated: domMutated,
                aria_changed: ariaChanged,
                modal_opened: modalOpened,
                dialog_triggered: dialogTriggered,
                network_triggered: networkTriggered,
                new_errors: newErrors,
                click_error: clickError || null,
                dead: isDead,
            };
            transitions.push(transition);
            if (isDead && !clickError) {
                deadControls.push({
                    label: activeControlLabel,
                    tag: control.tag,
                    role: control.role,
                    reason: newErrors > 0 ? "runtime_error_on_click" : "no_state_or_network_mutation",
                });
            }

            if (modalOpened) {
                await page.keyboard.press("Escape").catch(() => {});
                await page.waitForTimeout(120);
                // If Escape did not dismiss the modal, try an explicit close button inside it.
                const stillOpen = await capturePageState(page).catch(() => postState);
                if (stillOpen.visible_modals.length > preState.visible_modals.length) {
                    const closeBtn = page.locator('[role="dialog"] button:has-text("Close"), dialog button:has-text("Close"), .modal button:has-text("Close"), [aria-label*="close" i]').first();
                    await closeBtn.click({ timeout: 800 }).catch(() => {});
                    await page.waitForTimeout(100);
                }
            }
            if (urlChanged && postState.url !== targetUrl) {
                await page.goto(targetUrl, { waitUntil: "domcontentloaded", timeout: 15000 }).catch(() => {});
                await page.waitForTimeout(250);
            }
        }

        const orphanModals = [...initialHiddenModals].filter((id) => !reachedModals.has(id));
        const output = {
            target: args.file || args.url,
            initial_state: {
                url: initialState.url,
                title: initialState.title,
                dom_count: initialState.dom_count,
                hidden_modals: initialState.hidden_modals,
            },
            controls_discovered: candidateControls.length,
            controls_tested: controlsTested,
            transitions,
            dead_controls: deadControls,
            fake_dialog_stubs: fakeDialogStubs,
            orphan_modals: orphanModals,
            runtime_errors: runtimeErrors,
            failed_requests: failedRequests,
            elapsed_ms: Date.now() - startMs,
        };
        process.stdout.write(JSON.stringify(output, null, 2) + "\n");
    } finally {
        await browser.close();
        if (server) server.close();
    }
}

runProbe().catch((error) => {
    process.stderr.write(String(error?.stack || error) + "\n");
    process.exit(1);
});
