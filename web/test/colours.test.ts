import { describe, expect, it, vi } from "vitest";

/**
 * Keeps the promise at the top of tokens.css: text is readable on every surface it is
 * used on, and so are the controls. The colours are read from the file; only the pairs
 * are listed here. A new use of a colour in src/styles needs a new entry.
 */

type Tokens = Record<string, string>;
type Colour = { rgb: number[]; alpha: number };
/** A colour, and the surfaces under it. "--hover over --chrome" is a see-through layer. */
type Pairs = Record<string, string[]>;

/** WCAG AA for text. */
const TEXT: Pairs = {
  "--fg": [
    "--canvas",
    "--chrome",
    "--surface",
    "--soft",
    "--inline-code",
    "--warn-soft",
    "--danger-soft",
    "--hover over --canvas",
    "--hover over --chrome",
    "--hover over --surface",
    // The menu button of a chat, which has a hover colour of its own inside that of the row.
    "--hover over --soft",
    "--hover over --hover over --chrome",
    // The quiet buttons of a notice.
    "--hover over --warn-soft",
    "--hover over --danger-soft",
  ],
  "--fg-muted": [
    "--canvas",
    "--chrome",
    "--surface",
    "--soft",
    "--inline-code", // Code in a quotation.
    "--warn-soft",
    "--hover over --canvas",
    "--hover over --chrome",
  ],
  "--fg-faint": ["--canvas", "--surface"],
  "--accent-strong": [
    "--canvas",
    "--chrome",
    "--soft",
    "--inline-code", // Code in a link.
    "--hover over --chrome", // What a search found, in the row under the pointer.
  ],
  "--accent-fg": ["--accent", "--accent-strong"],
  "--warn": ["--chrome"],
  "--danger": ["--canvas", "--surface", "--danger-soft"],
  "--well-fg": ["--well", "--well-hover"],
  "--well-faint": ["--well"],
  "--hl-keyword": ["--well"],
  "--hl-string": ["--well"],
  "--hl-number": ["--well"],
  "--hl-meta": ["--well"],
  "--hl-title": ["--well"],
  "--hl-type": ["--well"],
  "--hl-comment": ["--well"],
};

/** WCAG AA for what is not text but has to be seen. */
const CONTROLS: Pairs = {
  "--control-border": [
    "--canvas",
    "--chrome",
    "--surface",
    "--inline-code", // A button under the pointer.
    "--warn-soft",
    "--danger-soft",
  ],
  // The main button, the switch and the slider.
  "--accent": ["--canvas", "--surface"],
  "--focus": [
    "--canvas",
    "--chrome",
    "--surface",
    "--soft",
    "--warn-soft",
    "--danger-soft",
    "--hover over --canvas",
    "--hover over --chrome",
    "--hover over --surface",
  ],
  "--well-focus": ["--well"],
  "--caret": ["--canvas", "--chrome", "--soft", "--hover over --chrome"],
  // On a phone this dot is all that the top bar shows of a service that is ready.
  "--ok": ["--canvas", "--hover over --canvas"],
  "--mark-fg": ["--mark"],
};

// Vitest empties every CSS import, also with ?raw (`css: false` in vite.config.ts), so the
// file is read from disk. The type is written out because the project has no Node types.
const { readFileSync } = await vi.importActual<{
  readFileSync: (path: string, encoding: "utf8") => string;
}>("node:fs");
const css = readFileSync("src/styles/tokens.css", "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

/** The declarations of the first block with this selector. */
function block(selector: string): Tokens {
  const start = css.indexOf(`${selector} {`);
  if (start < 0) throw new Error(`tokens.css has no block "${selector}"`);
  const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("}", start));
  return Object.fromEntries([...body.matchAll(/([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2]]));
}

function colour(tokens: Tokens, name: string): Colour {
  const value = tokens[name] ?? "not declared";
  const hex = /^#(..)(..)(..)$/.exec(value);
  if (hex) return { rgb: hex.slice(1).map((v) => parseInt(v, 16)), alpha: 1 };
  const rgb = /^rgb\((\d+) (\d+) (\d+) \/ ([\d.]+)%\)$/.exec(value);
  if (rgb) return { rgb: rgb.slice(1, 4).map(Number), alpha: Number(rgb[4]) / 100 };
  throw new Error(`${name} is not a colour this test can read: ${value}`);
}

/** The colour that is seen where layers lie on each other, the top one first. */
function flatten(layers: Colour[]): number[] {
  return layers.reduceRight<number[]>(
    (under, { rgb, alpha }) => rgb.map((v, i) => v * alpha + (under[i] ?? 0) * (1 - alpha)),
    [],
  );
}

function luminance(rgb: number[]): number {
  const [r = 0, g = 0, b = 0] = rgb.map((v) => {
    const c = v / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(tokens: Tokens, name: string, surface: string): number {
  const layers = surface.split(" over ").map((layer) => colour(tokens, layer));
  const under = luminance(flatten(layers));
  const over = luminance(flatten([colour(tokens, name), ...layers]));
  return (Math.max(under, over) + 0.05) / (Math.min(under, over) + 0.05);
}

/** One line for each pair with too little contrast. */
function tooFaint(theme: string, tokens: Tokens, pairs: Pairs, needed: number): string[] {
  return Object.entries(pairs).flatMap(([name, surfaces]) =>
    surfaces.flatMap((surface) => {
      const ratio = contrast(tokens, name, surface);
      if (ratio >= needed) return [];
      return `${theme}: ${name} on ${surface} is ${ratio.toFixed(2)}:1, needs ${needed}:1`;
    }),
  );
}

const light = block(":root");
const dark = block(':root[data-theme="dark"]');

describe("colours", () => {
  it("are the same in both dark blocks", () => {
    expect(block(':root:not([data-theme="light"])')).toEqual(dark);
  });

  it.each([
    ["light", light],
    ["dark", { ...light, ...dark }],
  ])("can be read and seen in the %s theme", (theme, tokens) => {
    expect([...tooFaint(theme, tokens, TEXT, 4.5), ...tooFaint(theme, tokens, CONTROLS, 3)]).toEqual([]);
  });

  it("are reported when they cannot be told from their surface", () => {
    const tokens = { ...light, "--fg-faint": light["--canvas"] ?? "" };
    expect(tooFaint("light", tokens, TEXT, 4.5)).toContain(
      "light: --fg-faint on --canvas is 1.00:1, needs 4.5:1",
    );
  });
});
