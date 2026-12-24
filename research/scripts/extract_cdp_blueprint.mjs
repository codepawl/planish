/**
 * Phase 6A+6B: Extract wide-gamut colors, area-weighted surface palettes,
 * section bands, CSS lighting/filter/mask/blend effects, @keyframes, transitions,
 * and :hover diffs via Playwright + Chrome DevTools Protocol (CDP).
 *
 * Resolves `playwright-core` relative to `LOUPE_BIN` (zero hardcoded user paths).
 * CRITICAL CDP ordering: `DOM.enable` must be called before `CSS.enable`.
 */

import { execFileSync } from "node:child_process";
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
    const parsed = {
        file: "",
        url: "",
        out: "",
        batchJson: "",
        outDir: DEFAULT_OUT_DIR,
        motionDir: "",
        recordClip: "",
        waitMs: 0,
    };
    for (let index = 0; index < argv.length; index += 1) {
        const token = argv[index];
        if (token === "--file" && argv[index + 1]) {
            parsed.file = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--url" && argv[index + 1]) {
            parsed.url = String(argv[index + 1]);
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
        } else if (token === "--motion-dir" && argv[index + 1]) {
            parsed.motionDir = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--record-clip" && argv[index + 1]) {
            parsed.recordClip = path.resolve(argv[index + 1]);
            index += 1;
        } else if (token === "--wait" && argv[index + 1]) {
            parsed.waitMs = Number(argv[index + 1]) || 0;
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

function extractKeyframeBlocks(cssText, maxCount = Infinity) {
    const blocks = [];
    const headerRegex = /@(?:-[a-z]+-)?keyframes\s+(?:"([^"]+)"|'([^']+)'|([a-zA-Z0-9_-]+))\s*\{/gi;
    let match;
    while ((match = headerRegex.exec(cssText)) !== null && blocks.length < maxCount) {
        const name = match[1] || match[2] || match[3];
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

async function inspectTarget(browser, { id, url, waitMs = 2800, captureFramesDir = "", motionDir = "", recordClip = "" }) {
    const context = await browser.newContext({
        viewport: { width: 1440, height: 900 },
        colorScheme: "light",
        userAgent:
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    });
    const page = await context.newPage();
    const runtimeErrors = [];
    page.on("pageerror", (error) => {
        runtimeErrors.push({ kind: "pageerror", message: String(error.message || error).slice(0, 260) });
    });
    page.on("console", (message) => {
        if (message.type() === "error") {
            const locUrl = message.location?.()?.url || "";
            if (!locUrl.endsWith("/favicon.ico")) {
                runtimeErrors.push({ kind: "console-error", message: String(message.text() || "").slice(0, 260) });
            }
        }
    });

    // Clean-room WebGL/WebGPU technique sniffer (never exports raw proprietary GLSL source).
    await page.addInitScript(() => {
        const state = {
            pipeline: "none",
            shader_count: 0,
            vertex_count: 0,
            fragment_count: 0,
            shader_compile_errors: [],
            offscreen_transfers: 0,
            primitives: new Set(),
            uniform_families: new Set(),
        };
        window.__planishWebglState = state;

        function classifyShaderSource(sourceText) {
            const text = String(sourceText || "");
            if (/(simplexNoise|snoise|cnoise|perlin|fbm\s*\(|hash21|hash31|valueNoise|noise\s*\()/i.test(text)) {
                state.primitives.add("simplex_or_perlin_noise");
            }
            if (/(fbm|octaves|MAX_NOISE_BANDS|n1\s*=.*n0)/i.test(text)) {
                state.primitives.add("fbm_octaves");
            }
            if (/(u_twist|warp|displace.*noise|noise.*displace|sin\(.*time.*\+.*noise)/i.test(text)) {
                state.primitives.add("domain_warping");
            }
            if (/(gl_Position[\s\S]{0,240}(sin|cos|noise|displace|wave))/i.test(text)) {
                state.primitives.add("vertex_wave_displacement");
            }
            if (/(dFdy|dFdx|fwidth)/i.test(text)) {
                state.primitives.add("dFdy_derivative_highlight");
            }
            if (/(fresnel|pow\(\s*1\.0\s*-\s*(max|clamp|dot)|rimLight|rim\s*=)/i.test(text)) {
                state.primitives.add("fresnel_or_rim_lighting");
            }
            if (/(projectionMatrix|modelViewMatrix|u_proj|uProj|u_mvp|uMvp|u_view|uView|perspective)/i.test(text)) {
                state.primitives.add("3d_projection_matrix");
            }
            if (/(reflect\(|halfVec|specular|diffuse|normalMatrix|vNormal|v_normal|lambert|phong|roughness|metallic)/i.test(text)) {
                state.primitives.add("pbr_or_phong_lighting");
            }
            if (/(paletteTexture|colorRamp|palette\s*\[|u_palette|mix\([^,]+,[^,]+,\s*smoothstep)/i.test(text)) {
                state.primitives.add("palette_ramp_texture");
            }
            if (/(grain|dither|fract\(sin\(dot)/i.test(text)) {
                state.primitives.add("grain_or_dither");
            }
            if (/(raymarch|sdBox|sdSphere|map\s*\(\s*vec3|calcNormal)/i.test(text)) {
                state.primitives.add("sdf_raymarching");
            }
        }

        function classifyUniformName(uniformName) {
            const lowered = String(uniformName || "").toLowerCase();
            if (/time|utime|elapsed/.test(lowered)) state.uniform_families.add("time_driven");
            if (/resolution|aspect|viewport|size/.test(lowered)) state.uniform_families.add("resolution_aware");
            if (/mouse|pointer|cursor|hover|drag/.test(lowered)) state.uniform_families.add("mouse_interactive");
            if (/twist|wave|displace|freq|amp|speed|flow|rot/.test(lowered)) state.uniform_families.add("wave_or_twist_params");
            if (/glow|contrast|saturation|hue|light|color|rim|gloss|specular|rough/.test(lowered)) state.uniform_families.add("lighting_or_grading_params");
        }

        if (HTMLCanvasElement.prototype.transferControlToOffscreen) {
            const origTransfer = HTMLCanvasElement.prototype.transferControlToOffscreen;
            HTMLCanvasElement.prototype.transferControlToOffscreen = function () {
                state.offscreen_transfers += 1;
                return origTransfer.apply(this, arguments);
            };
        }

        function hookWebGLPrototype(Proto, label) {
            if (!Proto) return;
            const origSource = Proto.prototype.shaderSource;
            Proto.prototype.shaderSource = function (shader, source) {
                if (state.pipeline === "none" || state.pipeline === "webgl1") {
                    state.pipeline = label;
                }
                state.shader_count += 1;
                try {
                    const shaderType = this.getShaderParameter(shader, this.SHADER_TYPE);
                    if (shaderType === this.VERTEX_SHADER) state.vertex_count += 1;
                    else if (shaderType === this.FRAGMENT_SHADER) state.fragment_count += 1;
                } catch {}
                classifyShaderSource(source);
                return origSource.apply(this, arguments);
            };
            const origCompile = Proto.prototype.compileShader;
            Proto.prototype.compileShader = function (shader) {
                const outcome = origCompile.apply(this, arguments);
                try {
                    const ok = this.getShaderParameter(shader, this.COMPILE_STATUS);
                    if (!ok) {
                        const info = String(this.getShaderInfoLog(shader) || "compile failed").slice(0, 220);
                        state.shader_compile_errors.push(info);
                    }
                } catch {}
                return outcome;
            };
            const origUniform = Proto.prototype.getUniformLocation;
            Proto.prototype.getUniformLocation = function (program, name) {
                classifyUniformName(name);
                return origUniform.apply(this, arguments);
            };
        }

        hookWebGLPrototype(window.WebGLRenderingContext, "webgl1");
        hookWebGLPrototype(window.WebGL2RenderingContext, "webgl2");

        if (window.GPUDevice && window.GPUDevice.prototype.createShaderModule) {
            const origModule = window.GPUDevice.prototype.createShaderModule;
            window.GPUDevice.prototype.createShaderModule = function (descriptor) {
                state.pipeline = "webgpu";
                state.shader_count += 1;
                classifyShaderSource(descriptor?.code || "");
                return origModule.apply(this, arguments);
            };
        }
    });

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
        const colorVarMap = new Map();
        const keyframeNames = [];
        const keyframeBlocks = [];
        const seenKeyframes = new Set();
        const colorLiteralRegex = /(?:#[0-9a-fA-F]{3,8}\b|\b(?:rgb|rgba|hsl|hsla|oklch|oklab|lch|lab)\(|\bcolor\(\s*display-p3\b)/i;
        const primaryBrandVarRegex = /(?:border-focus|^--(?:hds-(?:canary-)?)?color-brand$|^--brand(?:-color)?$|^--accent(?:-color)?$|^--primary(?:-color)?$|^--gradient-color$|^--suite-color$)/i;
        const brandVarRegex = /(brand|accent|focus|primary|secondary|link|cta|highlight|border-focus|purple|indigo|orange|yellow|pink|suite|gradient|color-)/i;

        for (const sheet of cdpStylesheets) {
            try {
                const { text } = await cdp.send("CSS.getStyleSheetText", { styleSheetId: sheet.id });
                if (!text) continue;
                readableSheets += 1;
                const foundBlocks = extractKeyframeBlocks(text, Infinity);
                for (const block of foundBlocks) {
                    if (!seenKeyframes.has(block.name)) {
                        seenKeyframes.add(block.name);
                        keyframeNames.push(block.name);
                        if (keyframeBlocks.length < 12) {
                            keyframeBlocks.push(block);
                        }
                    }
                }
                const varMatches = text.matchAll(/(--[a-zA-Z0-9_-]+)\s*:\s*([^;{}]{1,120})/g);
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
                    if (!colorVarMap.has(varName) && colorLiteralRegex.test(varVal) && !/gradient\(/i.test(varVal)) {
                        const priority = primaryBrandVarRegex.test(varName) ? 3 : (brandVarRegex.test(varName) ? 2 : 1);
                        colorVarMap.set(varName, { name: varName, value: varVal, priority });
                    }
                }
            } catch {
                // Skip stylesheets Chrome refuses to expose.
            }
        }

        const cssColorVarCandidates = [...colorVarMap.values()]
            .sort((first, second) => second.priority - first.priority)
            .slice(0, 1000);

        const domExtracted = await page.evaluate((colorVarCandidates) => {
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

            const accentBuckets = [];
            function recordAccentCandidate(rgba, sourceTag, varName = null, priorityBoost = 0) {
                if (!rgba || rgba.alpha < 0.35) return;
                const groundDist = Math.hypot(
                    rgba.red - groundRgba.red,
                    rgba.green - groundRgba.green,
                    rgba.blue - groundRgba.blue
                );
                if (groundDist < 6) return;
                const sat = saturation(rgba);
                const lum = luminance(rgba);
                let bucket = null;
                for (const candidate of accentBuckets) {
                    const dist = Math.hypot(
                        rgba.red - candidate.red,
                        rgba.green - candidate.green,
                        rgba.blue - candidate.blue
                    );
                    if (dist < 10) {
                        bucket = candidate;
                        break;
                    }
                }
                if (!bucket) {
                    bucket = {
                        red: rgba.red,
                        green: rgba.green,
                        blue: rgba.blue,
                        raw: rgba.raw,
                        sat,
                        lum,
                        count: 1,
                        priority: priorityBoost,
                        sources: new Set([sourceTag]),
                        var_names: varName ? [varName] : [],
                    };
                    accentBuckets.push(bucket);
                } else {
                    bucket.count += 1;
                    bucket.sources.add(sourceTag);
                    if (priorityBoost > bucket.priority) {
                        bucket.priority = priorityBoost;
                    }
                    if (varName && bucket.var_names.length < 2 && !bucket.var_names.includes(varName)) {
                        bucket.var_names.push(varName);
                    }
                }
            }

            // Collect CSSOM keyframes (catches JS-injected insertRule / adoptedStyleSheets).
            const cssomKeyframes = [];
            const seenCssomKf = new Set();
            function scanRulesForKeyframes(rules) {
                if (!rules) return;
                for (const rule of rules) {
                    if (typeof CSSKeyframesRule !== "undefined" && rule instanceof CSSKeyframesRule && rule.name) {
                        if (!seenCssomKf.has(rule.name)) {
                            seenCssomKf.add(rule.name);
                            cssomKeyframes.push(rule.name);
                        }
                    } else if (rule && rule.cssRules) {
                        try {
                            scanRulesForKeyframes(rule.cssRules);
                        } catch {
                            // Skip inaccessible nested rules.
                        }
                    }
                }
            }
            for (const sheet of Array.from(document.styleSheets || [])) {
                try {
                    scanRulesForKeyframes(sheet.cssRules);
                } catch {
                    // CORS-blocked stylesheet; CDP already handled readable ones.
                }
            }
            for (const sheet of Array.from(document.adoptedStyleSheets || [])) {
                try {
                    scanRulesForKeyframes(sheet.cssRules);
                } catch {
                    // Skip inaccessible adopted sheet.
                }
            }

            for (const element of allElements) {
                const rect = element.getBoundingClientRect();
                if (rect.width < 12 || rect.height < 12) continue;
                const computed = getComputedStyle(element);

                if (/oklch|oklab|lab\(|lch\(|color\(display-p3/i.test(
                    `${computed.color} ${computed.backgroundColor} ${computed.backgroundImage} ${computed.boxShadow}`
                )) {
                    wideGamutCount += 1;
                }

                // Visible borders and foreground text accents.
                const borderChecks = [
                    [computed.borderTopWidth, computed.borderTopColor],
                    [computed.borderRightWidth, computed.borderRightColor],
                    [computed.borderBottomWidth, computed.borderBottomColor],
                    [computed.borderLeftWidth, computed.borderLeftColor],
                ];
                for (const [bWidth, bColor] of borderChecks) {
                    if (parseFloat(bWidth || "0") > 0) {
                        recordAccentCandidate(resolveColorToRgba(bColor), "border", null, 0.2);
                    }
                }
                const fgTag = element.tagName;
                if (["H1", "H2", "H3", "H4", "P", "SPAN", "A", "BUTTON", "STRONG", "CODE", "LI"].includes(fgTag)) {
                    recordAccentCandidate(resolveColorToRgba(computed.color), "text", null, 0.15);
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

            // Accent sources: buttons/links, SVG fills/strokes/stops, and resolved CSS brand/color vars.
            for (const control of Array.from(document.querySelectorAll('a, button, [role="button"], input[type="submit"]')).slice(0, 180)) {
                const rect = control.getBoundingClientRect();
                if (rect.width < 16 || rect.height < 14) continue;
                const computed = getComputedStyle(control);
                const sourceTag = control.tagName === "A" ? "link" : "button";
                recordAccentCandidate(resolveColorToRgba(computed.backgroundColor), sourceTag, null, 0.9);
                recordAccentCandidate(resolveColorToRgba(computed.color), sourceTag, null, 0.55);
                if (parseFloat(computed.borderTopWidth || "0") > 0) {
                    recordAccentCandidate(resolveColorToRgba(computed.borderTopColor), "border", null, 0.7);
                }
            }

            for (const svgNode of Array.from(document.querySelectorAll("svg path, svg circle, svg rect, svg polygon, svg linearGradient stop, svg radialGradient stop")).slice(0, 300)) {
                const computed = getComputedStyle(svgNode);
                const tagName = svgNode.tagName.toLowerCase();
                if (tagName === "stop") {
                    const stopColor = computed.stopColor || svgNode.getAttribute("stop-color") || "";
                    if (stopColor && !/^(none|transparent|url\()/i.test(stopColor)) {
                        recordAccentCandidate(resolveColorToRgba(stopColor), "svg", null, 0.75);
                    }
                    continue;
                }
                for (const paintVal of [computed.fill, computed.stroke]) {
                    if (paintVal && !/^(none|transparent|url\()/i.test(paintVal)) {
                        recordAccentCandidate(resolveColorToRgba(paintVal), "svg", null, 0.6);
                    }
                }
            }

            for (const entry of colorVarCandidates || []) {
                const resolved = resolveColorToRgba(entry.value);
                if (!resolved) continue;
                const isPrimaryBrandOrFocus = /(?:border-focus|^--(?:hds-(?:canary-)?)?color-brand$|^--brand(?:-color)?$|^--accent(?:-color)?$|^--primary(?:-color)?$|^--gradient-color$|^--suite-color$)/i.test(entry.name);
                const isFocusOrBrand = /(brand|accent|focus|primary|suite|stripe|purple|indigo|orange|yellow)/i.test(entry.name) && !/gradient(?:Start|End|Middle)|color-stop|accentColorMode/i.test(entry.name);
                const boost = isPrimaryBrandOrFocus ? 3.5 : (isFocusOrBrand ? 1.8 : (entry.priority >= 2 ? 0.9 : 0.45));
                recordAccentCandidate(resolved, "css_var", entry.name, boost);
            }

            // Two-stage compact accent distillation (max 12 colors, no near-duplicate bloat).
            const maxAccentColors = 12;
            const pickedAccents = [];
            const minColorDist = (target, pool) => {
                if (!pool.length) return 999;
                let best = Infinity;
                for (const item of pool) {
                    const dist = Math.hypot(target.red - item.red, target.green - item.green, target.blue - item.blue);
                    if (dist < best) best = dist;
                }
                return best;
            };

            const scoreAccentPriority = (bucket) => {
                const hasControl = bucket.sources.has("button") || bucket.sources.has("link");
                const hasSvg = bucket.sources.has("svg");
                const hasVar = bucket.sources.has("css_var");
                const varPrimary = bucket.var_names.some((name) => /(?:border-focus|^--(?:hds-(?:canary-)?)?color-brand$|^--brand(?:-color)?$|^--accent(?:-color)?$|^--primary(?:-color)?$|^--gradient-color$|^--suite-color$)/i.test(name));
                const varFocus = bucket.var_names.some((name) => /(brand|accent|focus|primary|suite|stripe)/i.test(name) && !/gradient(?:Start|End|Middle)|color-stop|accentColorMode/i.test(name));
                return (
                    (bucket.sat >= 0.22 ? 2.2 * bucket.sat : 0.3 * bucket.sat)
                    + (varPrimary ? 3.2 : 0)
                    + (varFocus ? 1.4 : 0)
                    + (hasControl ? 1.0 : 0)
                    + (hasSvg ? 0.65 : 0)
                    + (hasVar ? 0.55 : 0)
                    + bucket.priority * 0.4
                    + Math.min(0.6, Math.log1p(bucket.count) * 0.15)
                );
            };

            // Stage 1: top priority chromatic / brand / focus accents (up to 6).
            const priorityOrdered = [...accentBuckets].sort((first, second) => scoreAccentPriority(second) - scoreAccentPriority(first));
            for (const bucket of priorityOrdered) {
                if (pickedAccents.length >= 6) break;
                const isChromaticOrFocus = bucket.sat >= 0.22 || bucket.var_names.some((name) => /(brand|accent|focus|primary)/i.test(name));
                if (!isChromaticOrFocus) continue;
                if (minColorDist(bucket, pickedAccents) >= 12) {
                    pickedAccents.push(bucket);
                }
            }

            // Stage 2: diversity fill up to 12 total against surface_palette union pickedAccents.
            const basePool = surfacePalette.map((swatch) => ({
                red: swatch.rgb[0],
                green: swatch.rgb[1],
                blue: swatch.rgb[2],
            }));
            while (pickedAccents.length < maxAccentColors) {
                const combinedPool = [...basePool, ...pickedAccents];
                let bestCand = null;
                let bestScore = -1;
                for (const bucket of accentBuckets) {
                    if (pickedAccents.includes(bucket)) continue;
                    const distPicked = minColorDist(bucket, pickedAccents);
                    if (distPicked < 14) continue;
                    const distPool = minColorDist(bucket, combinedPool);
                    const interactiveOrVar = bucket.sources.has("button") || bucket.sources.has("link") || bucket.sources.has("css_var") || bucket.sources.has("svg");
                    const diversityScore = distPool * (1.0 + 0.5 * bucket.sat + (interactiveOrVar ? 0.3 : 0.0));
                    if (diversityScore > bestScore) {
                        bestScore = diversityScore;
                        bestCand = bucket;
                    }
                }
                if (!bestCand || bestScore < 8) break;
                pickedAccents.push(bestCand);
            }

            const accentPalette = pickedAccents.map((bucket) => ({
                hex: toHex(bucket),
                rgb: [bucket.red, bucket.green, bucket.blue],
                raw: bucket.raw,
                sources: [...bucket.sources].sort(),
                var_name: bucket.var_names[0] || null,
                saturation: Number(bucket.sat.toFixed(3)),
                count: bucket.count,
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
                accent_palette: accentPalette,
                section_bands: sectionBands,
                cssom_keyframes: cssomKeyframes,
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
        }, cssColorVarCandidates);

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

        let motionFrames = null;
        if (motionDir) {
            fs.mkdirSync(motionDir, { recursive: true });
            const frameT0 = path.join(motionDir, "frame_t0.png");
            const frameT1 = path.join(motionDir, "frame_t1.png");
            const frameT2 = path.join(motionDir, "frame_t2.png");
            await page.screenshot({ path: frameT0, animations: "allow" });
            await page.waitForTimeout(450);
            await page.screenshot({ path: frameT1, animations: "allow" });
            await page.waitForTimeout(450);
            await page.screenshot({ path: frameT2, animations: "allow" });

            let primaryCanvasBbox = null;
            let canvasCropPath = "";
            const canvasInfo = await page.evaluate(() => {
                const candidates = Array.from(document.querySelectorAll("canvas"))
                    .map((canvas) => {
                        const rect = canvas.getBoundingClientRect();
                        return {
                            x: Math.max(0, Math.round(rect.x)),
                            y: Math.max(0, Math.round(rect.y)),
                            w: Math.round(rect.width),
                            h: Math.round(rect.height),
                            area: Math.round(rect.width * rect.height),
                        };
                    })
                    .filter((item) => item.w >= 120 && item.h >= 80 && item.y < 900);
                candidates.sort((first, second) => second.area - first.area);
                return candidates[0] || null;
            });
            if (canvasInfo) {
                const clipX = Math.min(1430, Math.max(0, canvasInfo.x));
                const clipY = Math.min(890, Math.max(0, canvasInfo.y));
                const clipW = Math.min(1440 - clipX, canvasInfo.w);
                const clipH = Math.min(900 - clipY, canvasInfo.h);
                if (clipW >= 60 && clipH >= 60) {
                    primaryCanvasBbox = { x: clipX, y: clipY, w: clipW, h: clipH };
                    canvasCropPath = path.join(motionDir, "canvas_crop.png");
                    await page.screenshot({
                        path: canvasCropPath,
                        clip: { x: clipX, y: clipY, width: clipW, height: clipH },
                        animations: "allow",
                    });
                }
            }

            let hoverBeforePath = "";
            let hoverAfterPath = "";
            const hoverTarget = await page.evaluate(() => {
                const controls = Array.from(document.querySelectorAll("button, a")).filter((element) => {
                    const rect = element.getBoundingClientRect();
                    return rect.width >= 48 && rect.height >= 24 && rect.top >= 12 && rect.top <= 760 && rect.left >= 0 && rect.right <= 1440;
                });
                const chosen = controls[0];
                if (!chosen) return null;
                const rect = chosen.getBoundingClientRect();
                return { x: Math.round(rect.left + rect.width / 2), y: Math.round(rect.top + rect.height / 2) };
            });
            if (hoverTarget) {
                await page.mouse.move(4, 4);
                await page.waitForTimeout(80);
                hoverBeforePath = path.join(motionDir, "hover_before.png");
                await page.screenshot({ path: hoverBeforePath, animations: "allow" });
                await page.mouse.move(hoverTarget.x, hoverTarget.y, { steps: 6 });
                await page.waitForTimeout(240);
                hoverAfterPath = path.join(motionDir, "hover_after.png");
                await page.screenshot({ path: hoverAfterPath, animations: "allow" });
                await page.mouse.move(4, 4);
            }

            motionFrames = {
                t0: frameT0,
                t1: frameT1,
                t2: frameT2,
                hover_before: hoverBeforePath,
                hover_after: hoverAfterPath,
                canvas_crop: canvasCropPath,
                primary_canvas_bbox: primaryCanvasBbox,
            };
        }

        if (recordClip) {
            const clipFramesDir = path.join(path.dirname(recordClip), `_clip_frames_${id}`);
            fs.rmSync(clipFramesDir, { recursive: true, force: true });
            fs.mkdirSync(clipFramesDir, { recursive: true });
            const totalClipFrames = 36;
            for (let frameIndex = 0; frameIndex < totalClipFrames; frameIndex += 1) {
                const frameName = `frame_${String(frameIndex).padStart(3, "0")}.png`;
                await page.screenshot({ path: path.join(clipFramesDir, frameName), animations: "allow" });
                await page.waitForTimeout(45);
            }
            fs.mkdirSync(path.dirname(recordClip), { recursive: true });
            execFileSync(
                "ffmpeg",
                [
                    "-y",
                    "-framerate",
                    "16",
                    "-i",
                    path.join(clipFramesDir, "frame_%03d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "21",
                    "-movflags",
                    "+faststart",
                    recordClip,
                ],
                { stdio: "pipe" }
            );
            fs.rmSync(clipFramesDir, { recursive: true, force: true });
        }

        const webglSummary = await page.evaluate(() => {
            const state = window.__planishWebglState;
            if (!state) {
                return {
                    pipeline: "none",
                    shader_count: 0,
                    vertex_count: 0,
                    fragment_count: 0,
                    shader_compile_errors: [],
                    offscreen_transfers: 0,
                    primitives: [],
                    uniform_families: [],
                };
            }
            return {
                pipeline: state.pipeline,
                shader_count: state.shader_count,
                vertex_count: state.vertex_count,
                fragment_count: state.fragment_count,
                shader_compile_errors: state.shader_compile_errors.slice(0, 8),
                offscreen_transfers: state.offscreen_transfers,
                primitives: [...state.primitives].sort(),
                uniform_families: [...state.uniform_families].sort(),
            };
        }, cssColorVarCandidates);

        for (const name of domExtracted.cssom_keyframes || []) {
            if (!seenKeyframes.has(name)) {
                seenKeyframes.add(name);
                keyframeNames.push(name);
            }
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
            accent_palette: domExtracted.accent_palette,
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
                keyframes_total_count: keyframeNames.length,
                keyframes_names: keyframeNames,
                keyframes_samples: keyframeBlocks,
                transitions: domExtracted.motion_dom.transitions,
                doc_animations: domExtracted.motion_dom.doc_animations,
            },
            hover_diffs: hoverDiffs,
            webgl_summary: webglSummary,
            runtime_errors: runtimeErrors.slice(0, 12),
            motion_frames: motionFrames,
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

        if (args.url) {
            const blueprint = await inspectTarget(browser, {
                id: path.basename(args.out || "target", ".json"),
                url: args.url,
                waitMs: args.waitMs || 3200,
                motionDir: args.motionDir,
                recordClip: args.recordClip,
            });
            const outPath = args.out || path.join(args.outDir, "url_blueprint.json");
            fs.mkdirSync(path.dirname(outPath), { recursive: true });
            fs.writeFileSync(outPath, JSON.stringify(blueprint, null, 2), "utf8");
            console.log(
                `Saved ${outPath} | gl=${blueprint.webgl_summary.pipeline} shaders=${blueprint.webgl_summary.shader_count} errs=${blueprint.runtime_errors.length} prims=${blueprint.webgl_summary.primitives.join(",")}`
            );
            return;
        }

        if (args.file) {
            const { server, url } = await startStaticFileServer(args.file);
            servers.push(server);
            const blueprint = await inspectTarget(browser, {
                id: path.basename(args.file, ".html"),
                url,
                waitMs: args.waitMs || 1400,
                motionDir: args.motionDir,
                recordClip: args.recordClip,
            });
            const outPath = args.out || args.file.replace(/\.html?$/i, ".cdp_blueprint.json");
            fs.mkdirSync(path.dirname(outPath), { recursive: true });
            fs.writeFileSync(outPath, JSON.stringify(blueprint, null, 2), "utf8");
            console.log(
                `Saved ${outPath} | gl=${blueprint.webgl_summary.pipeline} shaders=${blueprint.webgl_summary.shader_count} compileErrs=${blueprint.webgl_summary.shader_compile_errors.length} runtimeErrs=${blueprint.runtime_errors.length}`
            );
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
                `${site.id.padEnd(20)} | sheets=${blueprint.cdp_stylesheets.readable_sheets}/${blueprint.cdp_stylesheets.total_regular_sheets} wg=${blueprint.wide_gamut_count} hover=${blueprint.hover_diffs.length} trans=${blueprint.motion.transitions.length} kf=${blueprint.motion.keyframes_total_count} | ${palettePreview}`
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
