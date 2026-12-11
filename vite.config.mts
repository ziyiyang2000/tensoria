import { defineConfig } from "vitest/config";

export default defineConfig({
  // Relative base so the build works on GitHub Pages under /tensoria/ and from any sub-path.
  base: "./",
  build: { outDir: "dist", emptyOutDir: true },
  test: {
    include: ["test/**/*.test.ts"],
    coverage: { provider: "v8", include: ["src/tensor/**", "src/nn/**", "src/lm/**"] },
  },
});
