/**
 * Phase 6A+6B: Extract wide-gamut colors, area-weighted surface palettes,
 * section bands, CSS lighting/filter/mask/blend effects, @keyframes, transitions,
 * and :hover diffs via Playwright + Chrome DevTools Protocol (CDP).
 *
 * Resolves `playwright-core` relative to `LOUPE_BIN` (zero hardcoded user paths).
 * CRITICAL CDP ordering: `DOM.enable` must be called before `CSS.enable`.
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

const FRONTIER_SITES = [
    { id: "linear", url: "https://linear.app" },
    { id: "teenage_engineering", url: "https://teenage.engineering" },
    { id: "rauno", url: "https://rauno.me" },
    { id: "stripe", url: "https://stripe.com" },
];

const DEFAULT_OUT_DIR = path.resolve("data/phase6_cdp_blueprint");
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

function parseCliArgs(argv) {
    const parsed = { file: "", out: "", batchJson: "", outDir: DEFAULT_OUT_DIR };
    for (let index = 0; index < argv.length; index += 1) {
        const token = argv[index];
        if (token === "--file" && argv[index + 1]) {
            parsed.file = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--out" && argv[index + 1]) {
            parsed.out = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--batch-json" && argv[index + 1]) {
            parsed.batchJson = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--out-dir" && argv[index + 1]) {
            parsed.outDir = path.resolve(argv[index + 1]);
            index += 1;
        }
    }
    return parsed;
}

function classifyFontVoice(fontFamily) {
    const lowered = String(fontFamily || "").toLowerCase();
    const withoutSans = lowered.replaceAll("sans-serif", "").replaceAll("ui-sans", "");
    if (/(mono|jetbrains|ibm plex mono|fira code|courier|consolas|sf mono|geist mono|berkeley)/.test(withoutSans)) {
        return "mono";
    }
    if (/(serif|georgia|garamond|newsreader|instrument serif|playfair|times|merriweather|sohne)/.test(withoutSans) && !/sohne(?!\s*mono)/.test(withoutSans)) {
        return "serif";
    }
    if (/\bserif\b/.test(withoutSans)) {
        return "serif";
    }
    return "sans";
}

function recommendedGoogleFont(primaryFont, fontVoice) {
    const lowered = String(primaryFont || "").toLowerCase();
    if (fontVoice === "mono") return "IBM Plex Mono";
    if (fontVoice === "serif") return "Instrument Serif";
    if (/geist|inter|sf pro|sohne|helvetica|arial|system/.test(lowered)) return "Inter";
    if (/space|grotesk|univer|te-20|din/.test(lowered)) return "Space Grotesk";
    return "Inter";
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

function extractKeyframeBlocks(cssText, maxCount = 12) {
    const blocks = [];
    const headerRegex = /@keyframes\s+([a-zA-Z0-9_-]+)\s*\{/g;
    let match;
    while ((match = headerRegex.exec(cssText)) !== null && blocks.length < maxCount) {
        const name = match[1];
        let cursor = match.index + match[0].length;
        let depth = 1;
        while (cursor < cssText.length && depth > 0) {
            const char = cssText[cursor];
            if (char === "{") depth += 1;
            else if (char === "}") depth -= 1;
            cursor += 1;
        }
        const body = cssText.slice(match.index, cursor).replace(/\s+/g, " ").trim().slice(0, 260);
        blocks.push({ name, body });
    }
    return blocks;
}

async function inspectTarget(browser, { id, url, waitMs = 2800, captureFramesDir = "" }) {
    const context = await browser.newContext({
        viewport: { width: 1440, height: 900 },
        colorScheme: "light",
        userAgent:
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    });
    const page = await context.newPage();
    const cdp = await context.newCDPSession(page);
    // CRITICAL CDP ORDER: DOM.enable MUST precede CSS.enable.
    await cdp.send("DOM.enable");
    await cdp.send("CSS.enable");
    await cdp.send("Animation.enable");

    const cdpStylesheets = [];
    const cdpAnimations = [];
    cdp.on("CSS.styleSheetAdded", (event) => {
        if (event.header?.origin === "regular") {
            cdpStylesheets.push({ id: event.header.styleSheetId, url: event.header.sourceURL || "" });
        }
    });
    cdp.on("Animation.animationStarted", (event) => {
        const animation = event.animation || {};
        cdpAnimations.push({
            name: animation.name || "",
            type: animation.type || "",
            duration_ms: animation.source?.duration ?? null,
            easing: animation.source?.easing || "",
        });
    });

    try {
        await page.goto(url, { waitUntil: "domcontentloaded", timeout: 25000 });
        await page.waitForTimeout(waitMs);
        await page.evaluate(async () => {
            if (document.fonts && document.fonts.ready) {
                await Promise.race([document.fonts.ready.catch(() => {}), new Promise((done) => setTimeout(done, 400))]);
            }
        });

        let frameTopPath = "";
        let frameScrolledPath = "";
        if (captureFramesDir) {
            fs.mkdirSync(captureFramesDir, { recursive: true });
            frameTopPath = path.join(captureFramesDir, "frame_top.png");
            await page.screenshot({ path: frameTopPath, animations: "allow" });
            const maxScroll = await page.evaluate(() => Math.max(0, document.documentElement.scrollHeight - window.innerHeight));
            if (maxScroll > 250) {
                await page.evaluate(() => window.scrollTo(0, 900));
                await page.waitForTimeout(600);
                frameScrolledPath = path.join(captureFramesDir, "frame_scrolled.png");
                await page.screenshot({ path: frameScrolledPath, animations: "allow" });
                await page.evaluate(() => window.scrollTo(0, 0));
                await page.waitForTimeout(250);
            }
        }

        // Pull all readable stylesheets through CDP (bypasses CORS walls on CDN CSS).
        let readableSheets = 0;
        let totalVarsCount = 0;
        const customVars = [];
        const seenVars = new Set();
        const keyframeNames = [];
        const keyframeBlocks = [];
        const seenKeyframes = new Set();

        for (const sheet of cdpStylesheets) {
            try {
                const { text } = await cdp.send("CSS.getStyleSheetText", { styleSheetId: sheet.id });
                if (!text) continue;
                readableSheets += 1;
                const foundBlocks = extractKeyframeBlocks(text, 15);
                for (const block of foundBlocks) {
                    if (!seenKeyframes.has(block.name)) {
                        seenKeyframes.add(block.name);
                        keyframeNames.push(block.name);
                        if (keyframeBlocks.length < 12) {
                            keyframeBlocks.push(block);
                        }
                    }
                }
                const varMatches = text.matchAll(/(--[a-zA-Z0-9_-]+)\s*:\s*([^;{}]{1,90})/g);
                for (const matched of varMatches) {
                    totalVarsCount += 1;
                    const varName = matched[1];
                    const varVal = matched[2].trim();
                    if (
                        customVars.length < 35 &&
                        !seenVars.has(varName) &&
                        /(color|bg|background|brand|accent|grad|surface|ink|border|shadow|font|radius|ease|spring|duration|te-|grey|gray)/i.test(varName)
                    ) {
                        seenVars.add(varName);
                        customVars.push(`${varName}: ${varVal}`);
                    }
                }
            } catch {
                // Skip stylesheets Chrome refuses to expose.
            }
        }

        const domExtracted = await page.evaluate(() => {
            const resolverCanvas = document.createElement("canvas");
            resolverCanvas.width = 1;
            resolverCanvas.height = 1;
            const resolverCtx = resolverCanvas.getContext("2d", { willReadFrequently: true });

            function resolveColorToRgba(cssValue) {
                const raw = String(cssValue || "").trim();
                if (!raw || raw === "transparent" || raw === "none" || !resolverCtx) return null;
                resolverCtx.clearRect(0, 0, 1, 1);
                resolverCtx.fillStyle = "rgba(0, 0, 0, 0)";
                try {
                    resolverCtx.fillStyle = raw;
                } catch {
                    return null;
                }
                resolverCtx.fillRect(0, 0, 1, 1);
                const pixel = resolverCtx.getImageData(0, 0, 1, 1).data;
                return {
                    red: pixel[0],
                    green: pixel[1],
                    blue: pixel[2],
                    alpha: Number((pixel[3] / 255.0).toFixed(3)),
                    raw,
                };
            }

            function toHex(rgba) {
                if (!rgba) return null;
                const pair = (value) => value.toString(16).padStart(2, "0");
                return `#${pair(rgba.red)}${pair(rgba.green)}${pair(rgba.blue)}`;
            }

            function luminance(rgba) {
                const linear = [rgba.red, rgba.green, rgba.blue].map((channel) => {
                    const ratio = channel / 255.0;
                    return ratio <= 0.03928 ? ratio / 12.92 : ((ratio + 0.055) / 1.055) ** 2.4;
                });
                return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
            }

            function saturation(rgba) {
                const r = rgba.red / 255.0;
                const g = rgba.green / 255.0;
                const b = rgba.blue / 255.0;
                const high = Math.max(r, g, b);
                const low = Math.min(r, g, b);
                return high <= 0.001 ? 0 : (high - low) / high;
            }

            function primaryFontName(stack) {
                const first = String(stack || "").split(",")[0] || "";
                return first.replace(/["']/g, "").trim();
            }

            function parseDurationMs(text) {
                const match = String(text || "").match(/([0-9]*\.?[0-9]+)\s*(ms|s)\b/i);
                if (!match) return 0;
                const durationValue = Number(match[1]);
                return match[2].toLowerCase() === "s" ? Math.round(durationValue * 1000) : Math.round(durationValue);
            }

            const bodyStyle = getComputedStyle(document.body);
            const htmlStyle = getComputedStyle(document.documentElement);
            let groundRgba = resolveColorToRgba(bodyStyle.backgroundColor);
            if (!groundRgba || groundRgba.alpha < 0.2) {
                groundRgba = resolveColorToRgba(htmlStyle.backgroundColor);
            }
            if (!groundRgba || groundRgba.alpha < 0.2) {
                groundRgba = { red: 255, green: 255, blue: 255, alpha: 1.0, raw: "fallback-white" };
            }
            const inkRgba = resolveColorToRgba(bodyStyle.color) || { red: 17, green: 17, blue: 20, alpha: 1.0, raw: "#111114" };
            const polarity = luminance(groundRgba) < 0.35 ? "dark" : "light";

            // Area-weighted surface palette across visible elements (including wide-gamut colors).
            const allElements = Array.from(document.querySelectorAll("*")).slice(0, 1400);
            const rawBuckets = [];
            let wideGamutCount = 0;

            const gradients = new Set();
            const backdropFilters = new Set();
            const boxShadows = new Set();
            const masks = new Set();
            const clipPaths = new Set();
            const blendModes = new Set();
            const filterEffects = new Set();
            const transitionEntries = [];
            const seenTransitions = new Set();

            for (const element of allElements) {
                const rect = element.getBoundingClientRect();
                if (rect.width < 12 || rect.height < 12) continue;
                const computed = getComputedStyle(element);

                if (/oklch|oklab|lab\(|lch\(|color\(display-p3/i.test(
                    `${computed.color} ${computed.backgroundColor} ${computed.backgroundImage} ${computed.boxShadow}`
                )) {
                    wideGamutCount += 1;
                }

                // Surface area accumulation (prioritize top 2800px so hero & accent blocks dominate).
                const absoluteTop = rect.top + window.scrollY;
                if (absoluteTop < 2800) {
                    const bgRgba = resolveColorToRgba(computed.backgroundColor);
                    if (bgRgba && bgRgba.alpha >= 0.45) {
                        const visibleWidth = Math.min(rect.width, 1440);
                        const visibleHeight = Math.min(rect.height, 1400);
                        const area = Math.round(visibleWidth * visibleHeight * bgRgba.alpha);
                        if (area >= 400) {
                            let merged = false;
                            for (const bucket of rawBuckets) {
                                const dist = Math.hypot(
                                    bgRgba.red - bucket.red,
                                    bgRgba.green - bucket.green,
                                    bgRgba.blue - bucket.blue
                                );
                                if (dist < 16) {
                                    const totalArea = bucket.area_px + area;
                                    bucket.red = Math.round((bucket.red * bucket.area_px + bgRgba.red * area) / totalArea);
                                    bucket.green = Math.round((bucket.green * bucket.area_px + bgRgba.green * area) / totalArea);
                                    bucket.blue = Math.round((bucket.blue * bucket.area_px + bgRgba.blue * area) / totalArea);
                                    bucket.area_px = totalArea;
                                    merged = true;
                                    break;
                                }
                            }
                            if (!merged) {
                                rawBuckets.push({
                                    red: bgRgba.red,
                                    green: bgRgba.green,
                                    blue: bgRgba.blue,
                                    raw: bgRgba.raw,
                                    area_px: area,
                                });
                            }
                        }
                    }
                }

                if (computed.backgroundImage && computed.backgroundImage !== "none" && /gradient/i.test(computed.backgroundImage)) {
                    if (gradients.size < 8) gradients.add(computed.backgroundImage.slice(0, 150));
                }
                if (computed.backdropFilter && computed.backdropFilter !== "none" && backdropFilters.size < 6) {
                    backdropFilters.add(computed.backdropFilter.slice(0, 80));
                }
                if (computed.boxShadow && computed.boxShadow !== "none" && boxShadows.size < 8) {
                    boxShadows.add(computed.boxShadow.slice(0, 130));
                }
                const maskImg = computed.maskImage || computed.webkitMaskImage;
                if (maskImg && maskImg !== "none" && masks.size < 6) {
                    masks.add(maskImg.slice(0, 100));
                }
                if (computed.clipPath && computed.clipPath !== "none" && clipPaths.size < 6) {
                    clipPaths.add(computed.clipPath.slice(0, 90));
                }
                if (computed.mixBlendMode && computed.mixBlendMode !== "normal" && blendModes.size < 6) {
                    blendModes.add(computed.mixBlendMode);
                }
                if (computed.filter && computed.filter !== "none" && filterEffects.size < 6) {
                    filterEffects.add(computed.filter.slice(0, 90));
                }
                const transProp = computed.transitionProperty || "";
                const transDur = computed.transitionDuration || "0s";
                const transMs = parseDurationMs(transDur);
                if (transProp && transProp !== "all" && transMs > 0 && transitionEntries.length < 12) {
                    const firstProp = transProp.split(",")[0].trim();
                    const firstEase = (computed.transitionTimingFunction || "ease").split(/,(?![^(]*\))/)[0].trim();
                    const dedupeKey = `${firstProp}|${transMs}|${firstEase}`;
                    if (!seenTransitions.has(dedupeKey)) {
                        seenTransitions.add(dedupeKey);
                        transitionEntries.push({
                            property: firstProp,
                            duration_ms: transMs,
                            easing: firstEase,
                        });
                    }
                }
            }

            rawBuckets.sort((first, second) => second.area_px - first.area_px);
            const totalPaletteArea = rawBuckets.reduce((sum, bucket) => sum + bucket.area_px, 0) || 1;
            const surfacePalette = rawBuckets.slice(0, 8).map((bucket) => ({
                hex: toHex(bucket),
                rgb: [bucket.red, bucket.green, bucket.blue],
                raw: bucket.raw,
                area_px: bucket.area_px,
                share: Number((bucket.area_px / totalPaletteArea).toFixed(4)),
            }));

            // Section-level background progression (captures multi-band pages like Stripe).
            const sectionBands = [];
            const bandNodes = Array.from(document.querySelectorAll("header, main, section, article, footer, main > div")).slice(0, 48);
            for (const element of bandNodes) {
                const rect = element.getBoundingClientRect();
                if (rect.width < 400 || rect.height < 80) continue;
                const computed = getComputedStyle(element);
                const bgRgba = resolveColorToRgba(computed.backgroundColor);
                const hasBg = bgRgba && bgRgba.alpha >= 0.25;
                const hasBgi = computed.backgroundImage && computed.backgroundImage !== "none";
                if (hasBg || hasBgi) {
                    sectionBands.push({
                        tag: element.tagName.toLowerCase(),
                        y: Math.round(rect.top + window.scrollY),
                        h: Math.round(rect.height),
                        bg_hex: hasBg ? toHex(bgRgba) : null,
                        bg_raw: hasBg ? bgRgba.raw : null,
                        bgi: hasBgi ? computed.backgroundImage.slice(0, 110) : null,
                    });
                }
                if (sectionBands.length >= 10) break;
            }

            // Pick best chromatic accent (CTA or saturated large block).
            let accentHex = toHex(inkRgba);
            let accentMode = "monochrome";
            let buttonRadius = "6px";
            let bestScore = -1;
            for (const control of Array.from(document.querySelectorAll("a, button")).slice(0, 120)) {
                const rect = control.getBoundingClientRect();
                if (rect.width < 40 || rect.height < 22 || rect.top > 1500) continue;
                const computed = getComputedStyle(control);
                const bgRgba = resolveColorToRgba(computed.backgroundColor);
                if (!bgRgba || bgRgba.alpha < 0.75) continue;
                const dist = Math.hypot(
                    bgRgba.red - groundRgba.red,
                    bgRgba.green - groundRgba.green,
                    bgRgba.blue - groundRgba.blue
                );
                const sat = saturation(bgRgba);
                if (dist >= 24) {
                    const score = sat * 2.5 + (rect.top < 750 ? 0.35 : 0);
                    if (score > bestScore) {
                        bestScore = score;
                        accentHex = toHex(bgRgba);
                        accentMode = sat >= 0.2 ? "chromatic" : "monochrome";
                        buttonRadius = computed.borderRadius || "6px";
                    }
                }
            }
            if (accentMode === "monochrome") {
                for (const bucket of rawBuckets.slice(0, 6)) {
                    if (saturation(bucket) >= 0.35 && bucket.area_px >= 20000) {
                        accentHex = toHex(bucket);
                        accentMode = "chromatic";
                        break;
                    }
                }
            }

            const heading = document.querySelector("h1") || document.querySelector("h2");
            const headingStyle = heading ? getComputedStyle(heading) : bodyStyle;
            const loadedFonts = [...new Set([...document.fonts].filter((font) => font.status === "loaded").map((font) => font.family.replace(/["']/g, "")))];

            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            let foldWords = 0;
            let textNode;
            while ((textNode = walker.nextNode())) {
                const text = String(textNode.nodeValue || "").trim();
                if (!text) continue;
                const parent = textNode.parentElement;
                if (!parent || ["SCRIPT", "STYLE", "NOSCRIPT", "SVG"].includes(parent.tagName)) continue;
                const rect = parent.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.top < 1600) {
                    foldWords += text.split(/\s+/).filter(Boolean).length;
                }
            }

            const canvases = Array.from(document.querySelectorAll("canvas")).map((canvas) => {
                const rect = canvas.getBoundingClientRect();
                return {
                    w: Math.round(rect.width),
                    h: Math.round(rect.height),
                    top: Math.round(rect.top),
                    cls: String(canvas.className || "").slice(0, 60),
                };
            });

            const docAnimations = typeof document.getAnimations === "function"
                ? document.getAnimations().slice(0, 10).map((animation) => {
                    const timing = animation.effect?.getComputedTiming?.() || {};
                    return {
                        name: animation.animationName || animation.transitionProperty || animation.id || "waapi",
                        state: animation.playState,
                        duration_ms: typeof timing.duration === "number" ? Math.round(timing.duration) : null,
                        easing: timing.easing || "",
                    };
                })
                : [];

            return {
                polarity,
                ground_hex: toHex(groundRgba),
                ground_raw: groundRgba.raw,
                ink_hex: toHex(inkRgba),
                accent_hex: accentHex,
                accent_mode: accentMode,
                button_radius: buttonRadius,
                wide_gamut_count: wideGamutCount,
                surface_palette: surfacePalette,
                section_bands: sectionBands,
                typography: {
                    loaded_fonts: loadedFonts.slice(0, 10),
                    body_font_family: bodyStyle.fontFamily,
                    body_primary_font: primaryFontName(bodyStyle.fontFamily),
                    body_font_size: bodyStyle.fontSize,
                    h1_font_family: headingStyle.fontFamily,
                    h1_primary_font: primaryFontName(headingStyle.fontFamily),
                    h1_font_size: headingStyle.fontSize,
                    h1_font_weight: headingStyle.fontWeight,
                    h1_letter_spacing: headingStyle.letterSpacing,
                    fold_word_count: foldWords,
                },
                css_effects: {
                    gradients: [...gradients],
                    backdrop_filters: [...backdropFilters],
                    box_shadows: [...boxShadows],
                    masks: [...masks],
                    clip_paths: [...clipPaths],
                    blend_modes: [...blendModes],
                    filter_effects: [...filterEffects],
                    svg_count: document.querySelectorAll("svg").length,
                    svg_gradients: document.querySelectorAll("svg linearGradient, svg radialGradient").length,
                    svg_filters: document.querySelectorAll("svg filter").length,
                    canvases,
                },
                motion_dom: {
                    transitions: transitionEntries,
                    doc_animations: docAnimations,
                },
            };
        });

        // Probe real :hover style diffs using CDP CSS.forcePseudoState.
        const hoverDiffs = [];
        try {
            const { root } = await cdp.send("DOM.getDocument", { depth: 1 });
            const { nodeIds } = await cdp.send("DOM.querySelectorAll", {
                nodeId: root.nodeId,
                selector: "a, button",
            });
            const seenHoverSigs = new Set();
            for (const nodeId of nodeIds.slice(0, 35)) {
                const before = await cdp.send("CSS.getComputedStyleForNode", { nodeId });
                const beforeMap = Object.fromEntries(before.computedStyle.map((prop) => [prop.name, prop.value]));
                if (beforeMap.display === "none" || parseFloat(beforeMap.width || "0") < 28) continue;
                await cdp.send("CSS.forcePseudoState", { nodeId, forcedPseudoClasses: ["hover"] });
                const after = await cdp.send("CSS.getComputedStyleForNode", { nodeId });
                await cdp.send("CSS.forcePseudoState", { nodeId, forcedPseudoClasses: [] });
                const afterMap = Object.fromEntries(after.computedStyle.map((prop) => [prop.name, prop.value]));
                const diffs = {};
                for (const propName of ["background-color", "color", "border-color", "box-shadow", "transform", "opacity", "filter"]) {
                    if (beforeMap[propName] !== afterMap[propName]) {
                        diffs[propName] = { from: beforeMap[propName], to: afterMap[propName] };
                    }
                }
                if (Object.keys(diffs).length > 0) {
                    const signature = JSON.stringify(diffs);
                    if (!seenHoverSigs.has(signature)) {
                        seenHoverSigs.add(signature);
                        hoverDiffs.push({ node_id: nodeId, diffs });
                        if (hoverDiffs.length >= 6) break;
                    }
                }
            }
        } catch {
            // Leave hoverDiffs empty if node detached mid-probe.
        }

        const fontVoice = classifyFontVoice(domExtracted.typography.h1_font_family || domExtracted.typography.body_font_family);
        const bodyFontVoice = classifyFontVoice(domExtracted.typography.body_font_family);

        return {
            id,
            url,
            polarity: domExtracted.polarity,
            ground_hex: domExtracted.ground_hex,
            ground_raw: domExtracted.ground_raw,
            ink_hex: domExtracted.ink_hex,
            accent_hex: domExtracted.accent_hex,
            accent_mode: domExtracted.accent_mode,
            button_radius: domExtracted.button_radius,
            wide_gamut_count: domExtracted.wide_gamut_count,
            surface_palette: domExtracted.surface_palette,
            section_bands: domExtracted.section_bands,
            typography: {
                ...domExtracted.typography,
                font_voice: fontVoice,
                body_font_voice: bodyFontVoice,
                google_font_suggestion: recommendedGoogleFont(domExtracted.typography.h1_primary_font, fontVoice),
            },
            cdp_stylesheets: {
                total_regular_sheets: cdpStylesheets.length,
                readable_sheets: readableSheets,
                total_vars_count: totalVarsCount,
                sample_vars: customVars,
            },
            css_effects: domExtracted.css_effects,
            motion: {
                cdp_animations_count: cdpAnimations.length,
                keyframes_names: keyframeNames.slice(0, 20),
                keyframes_samples: keyframeBlocks,
                transitions: domExtracted.motion_dom.transitions,
                doc_animations: domExtracted.motion_dom.doc_animations,
            },
            hover_diffs: hoverDiffs,
            frames: {
                top: frameTopPath,
                scrolled: frameScrolledPath,
            },
        };
    } finally {
        await context.close();
    }
}

async function main() {
    const args = parseCliArgs(process.argv.slice(2));
    const browser = await chromium.launch({
        headless: true,
        channel: "chrome",
        args: [
            "--use-angle=d3d11",
            "--enable-gpu",
            "--ignore-gpu-blocklist",  // house-lint-disable-line code/chrome-audio-output -- --disable-audio-output is present on the next line
            "--disable-audio-output",
        ],
    });
    const servers = [];
    try {
        if (args.batchJson) {
            const manifest = JSON.parse(fs.readFileSync(args.batchJson, "utf8"));
            for (const entry of manifest) {
                const { server, url } = await startStaticFileServer(path.resolve(entry.file));
                servers.push(server);
                const blueprint = await inspectTarget(browser, {
                    id: entry.id || path.basename(entry.file, ".html"),
                    url,
                    waitMs: Number(entry.wait_ms || 1200),
                });
                fs.mkdirSync(path.dirname(path.resolve(entry.out)), { recursive: true });
                fs.writeFileSync(path.resolve(entry.out), JSON.stringify(blueprint, null, 2), "utf8");
                console.log(
                    `[batch] ${blueprint.id.padEnd(24)} | sheets=${blueprint.cdp_stylesheets.readable_sheets}/${blueprint.cdp_stylesheets.total_regular_sheets} hover=${blueprint.hover_diffs.length} trans=${blueprint.motion.transitions.length} top_bg=${blueprint.surface_palette[0]?.hex || "-"}`
                );
            }
            return;
        }

        if (args.file) {
            const { server, url } = await startStaticFileServer(args.file);
            servers.push(server);
            const blueprint = await inspectTarget(browser, {
                id: path.basename(args.file, ".html"),
                url,
                waitMs: 1200,
            });
            const outPath = args.out || args.file.replace(/\.html?$/i, ".cdp_blueprint.json");
            fs.mkdirSync(path.dirname(outPath), { recursive: true });
            fs.writeFileSync(outPath, JSON.stringify(blueprint, null, 2), "utf8");
            console.log(`Saved ${outPath}`);
            return;
        }

        const profiles = {};
        const framesRoot = path.join(args.outDir, "ref_frames");
        for (const site of FRONTIER_SITES) {
            const blueprint = await inspectTarget(browser, {
                id: site.id,
                url: site.url,
                waitMs: 3200,
                captureFramesDir: path.join(framesRoot, site.id),
            });
            profiles[site.id] = blueprint;
            const palettePreview = blueprint.surface_palette.slice(0, 4).map((swatch) => `${swatch.hex}(${Math.round(swatch.share * 100)}%)`).join(" ");
            console.log(
                `${site.id.padEnd(20)} | sheets=${blueprint.cdp_stylesheets.readable_sheets}/${blueprint.cdp_stylesheets.total_regular_sheets} wg=${blueprint.wide_gamut_count} hover=${blueprint.hover_diffs.length} trans=${blueprint.motion.transitions.length} kf=${blueprint.motion.keyframes_names.length} | ${palettePreview}`
            );
        }
        fs.mkdirSync(args.outDir, { recursive: true });
        const outPath = path.join(args.outDir, "cdp_blueprints.json");
        fs.writeFileSync(outPath, JSON.stringify({ extracted_at: new Date().toISOString(), profiles }, null, 2), "utf8");
        console.log(`Saved ${outPath}`);
    } finally {
        for (const server of servers) {
            server.close();
        }
        await browser.close();
    }
}

main().catch((error) => {
    console.error(error);
    process.exit(1);
});
