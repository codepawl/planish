/**
 * Extract real computed DOM CSS tokens from live frontier websites for Phase 4C.
 * Resolves `playwright-core` relative to `LOUPE_BIN` (zero hardcoded user paths).
 */

import fs from "node:fs";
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

const TARGET_SITES = [
    { id: "linear", url: "https://linear.app" },
    { id: "teenage_engineering", url: "https://teenage.engineering" },
    { id: "rauno", url: "https://rauno.me" },
    { id: "stripe", url: "https://stripe.com" },
];

const OUT_PATH = path.resolve("data/phase4c_dom_rebuild/dom_profiles.json");

function classifyFontVoice(fontFamily) {
    const lowered = String(fontFamily || "").toLowerCase();
    const withoutSans = lowered.replaceAll("sans-serif", "").replaceAll("ui-sans", "");
    if (/(mono|jetbrains|ibm plex mono|fira code|courier|consolas|sf mono|geist mono)/.test(withoutSans)) {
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
    if (/space|grotesk|univer|te|din/.test(lowered)) return "Space Grotesk";
    return "Inter";
}

async function inspectSite(browser, siteSpec) {
    const context = await browser.newContext({
        viewport: { width: 1440, height: 900 },
        colorScheme: "light",
        userAgent:
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    });
    const page = await context.newPage();
    try {
        await page.goto(siteSpec.url, { waitUntil: "domcontentloaded", timeout: 25000 });
        await page.waitForTimeout(2500);
        const extracted = await page.evaluate(() => {
            function parseRgb(colorString) {
                const match = String(colorString || "").match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([0-9.]+))?\)/i);
                if (!match) return null;
                const alpha = match[4] === undefined ? 1.0 : Number(match[4]);
                return { red: Number(match[1]), green: Number(match[2]), blue: Number(match[3]), alpha };
            }
            function toHex(rgb) {
                if (!rgb) return null;
                const hex = (value) => value.toString(16).padStart(2, "0");
                return `#${hex(rgb.red)}${hex(rgb.green)}${hex(rgb.blue)}`;
            }
            function luminance(rgb) {
                const linear = [rgb.red, rgb.green, rgb.blue].map((channel) => {
                    const ratio = channel / 255.0;
                    return ratio <= 0.03928 ? ratio / 12.92 : ((ratio + 0.055) / 1.055) ** 2.4;
                });
                return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
            }
            function contrast(first, second) {
                const lumA = luminance(first);
                const lumB = luminance(second);
                return (Math.max(lumA, lumB) + 0.05) / (Math.min(lumA, lumB) + 0.05);
            }
            function saturation(rgb) {
                const red = rgb.red / 255.0;
                const green = rgb.green / 255.0;
                const blue = rgb.blue / 255.0;
                const maximum = Math.max(red, green, blue);
                const minimum = Math.min(red, green, blue);
                return maximum <= 0.001 ? 0 : (maximum - minimum) / maximum;
            }
            function primaryFontName(stack) {
                const first = String(stack || "").split(",")[0] || "";
                return first.replace(/["']/g, "").trim();
            }

            const bodyStyle = getComputedStyle(document.body);
            const htmlStyle = getComputedStyle(document.documentElement);
            let groundRgb = parseRgb(bodyStyle.backgroundColor);
            if (!groundRgb || groundRgb.alpha < 0.2) {
                groundRgb = parseRgb(htmlStyle.backgroundColor);
            }
            if (!groundRgb || groundRgb.alpha < 0.2) {
                groundRgb = { red: 255, green: 255, blue: 255, alpha: 1.0 };
            }
            const inkRgb = parseRgb(bodyStyle.color) || { red: 20, green: 20, blue: 24, alpha: 1.0 };
            const groundLum = luminance(groundRgb);
            const polarity = groundLum < 0.35 ? "dark" : "light";

            const heading = document.querySelector("h1") || document.querySelector("h2");
            const headingStyle = heading ? getComputedStyle(heading) : bodyStyle;
            const headingColorRgb = parseRgb(headingStyle.color) || inkRgb;

            // Sample visible surface containers distinct from ground.
            let surfaceHex = null;
            let borderHex = null;
            const containers = Array.from(document.querySelectorAll("main, section, article, header, nav, aside, div"));
            for (const element of containers.slice(0, 260)) {
                const rect = element.getBoundingClientRect();
                if (rect.width < 180 || rect.height < 60 || rect.top > 1800) continue;
                const computed = getComputedStyle(element);
                if (!surfaceHex) {
                    const bg = parseRgb(computed.backgroundColor);
                    if (bg && bg.alpha >= 0.65) {
                        const dist = Math.hypot(bg.red - groundRgb.red, bg.green - groundRgb.green, bg.blue - groundRgb.blue);
                        if (dist >= 10 && dist <= 90) {
                            surfaceHex = toHex(bg);
                        }
                    }
                }
                if (!borderHex) {
                    const borderColor = parseRgb(computed.borderTopColor || computed.borderColor);
                    const borderWidth = parseFloat(computed.borderTopWidth || "0");
                    if (borderColor && borderColor.alpha >= 0.08 && borderWidth >= 0.5 && borderWidth <= 2) {
                        borderHex = toHex(borderColor);
                    }
                }
                if (surfaceHex && borderHex) break;
            }

            // Sample primary CTA / interactive accent.
            let accentRgb = null;
            let bestAccentScore = -1;
            let buttonRadius = "6px";
            const controls = Array.from(document.querySelectorAll("a, button"));
            for (const element of controls.slice(0, 120)) {
                const rect = element.getBoundingClientRect();
                if (rect.width < 44 || rect.height < 24 || rect.top > 1400 || rect.width > 360) continue;
                const computed = getComputedStyle(element);
                const bg = parseRgb(computed.backgroundColor);
                if (bg && bg.alpha >= 0.85) {
                    const dist = Math.hypot(bg.red - groundRgb.red, bg.green - groundRgb.green, bg.blue - groundRgb.blue);
                    const sat = saturation(bg);
                    const cr = contrast(bg, groundRgb);
                    if (dist >= 24 && cr >= 1.6) {
                        const score = sat * 2.0 + Math.min(cr, 10) * 0.12 + (rect.top < 750 ? 0.4 : 0);
                        if (score > bestAccentScore) {
                            bestAccentScore = score;
                            accentRgb = bg;
                            buttonRadius = computed.borderRadius || "6px";
                        }
                    }
                }
            }
            const accentHex = accentRgb ? toHex(accentRgb) : toHex(headingColorRgb);
            const accentMode = accentRgb && saturation(accentRgb) >= 0.20 ? "chromatic" : "monochrome";

            // Count visible words above fold (top 1600px) and full document.
            const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            let foldWords = 0;
            let totalWords = 0;
            let node;
            while ((node = walker.nextNode())) {
                const text = String(node.nodeValue || "").trim();
                if (!text) continue;
                const parent = node.parentElement;
                if (!parent || ["SCRIPT", "STYLE", "NOSCRIPT", "SVG"].includes(parent.tagName)) continue;
                const rect = parent.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                const count = text.split(/\s+/).filter(Boolean).length;
                totalWords += count;
                if (rect.top < 1600) foldWords += count;
            }

            return {
                polarity,
                ground_hex: toHex(groundRgb),
                surface_hex: surfaceHex || (polarity === "dark" ? "#141418" : "#f4f4f5"),
                border_hex: borderHex || (polarity === "dark" ? "#26262c" : "#e4e4e7"),
                ink_hex: toHex(inkRgb),
                heading_hex: toHex(headingColorRgb),
                accent_hex: accentHex,
                accent_mode: accentMode,
                button_radius: buttonRadius,
                body_font_family: bodyStyle.fontFamily,
                body_primary_font: primaryFontName(bodyStyle.fontFamily),
                body_font_size: bodyStyle.fontSize,
                h1_font_family: headingStyle.fontFamily,
                h1_primary_font: primaryFontName(headingStyle.fontFamily),
                h1_font_size: headingStyle.fontSize,
                h1_font_weight: headingStyle.fontWeight,
                h1_letter_spacing: headingStyle.letterSpacing,
                fold_word_count: foldWords,
                total_word_count: totalWords,
            };
        });

        const fontVoice = classifyFontVoice(extracted.h1_font_family || extracted.body_font_family);
        const bodyVoice = classifyFontVoice(extracted.body_font_family);
        return {
            id: siteSpec.id,
            url: siteSpec.url,
            ...extracted,
            font_voice: fontVoice,
            body_font_voice: bodyVoice,
            google_font_suggestion: recommendedGoogleFont(extracted.h1_primary_font, fontVoice),
        };
    } finally {
        await context.close();
    }
}

async function main() {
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
    const profiles = {};
    try {
        for (const siteSpec of TARGET_SITES) {
            const profile = await inspectSite(browser, siteSpec);
            profiles[siteSpec.id] = profile;
            console.log(
                `${siteSpec.id.padEnd(20)} | ${profile.polarity.padEnd(5)} bg=${profile.ground_hex} surf=${profile.surface_hex} ink=${profile.ink_hex} accent=${profile.accent_hex} (${profile.accent_mode}) voice=${profile.font_voice}/${profile.google_font_suggestion} h1=${profile.h1_font_size}/${profile.h1_font_weight} fold_words=${profile.fold_word_count}`
            );
        }
    } finally {
        await browser.close();
    }
    fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
    fs.writeFileSync(OUT_PATH, JSON.stringify({ extracted_at: new Date().toISOString(), profiles }, null, 2), "utf8");
    console.log(`Saved ${OUT_PATH}`);
}

main().catch((error) => {
    console.error(error);
    process.exit(1);
});
