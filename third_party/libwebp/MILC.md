# WebP source used by MILC

This directory contains the static-image C subset of libwebp and SharpYUV, distributed under the original terms in COPYING and PATENTS. The authors are listed in AUTHORS. The source was extracted from the vendor directory of the exact libwebp-sys 0.9.6 crate used by the previous MILC build. The C headers report 1.3.1. Use the crate digest below to identify this snapshot. It is not a claim of identity with an upstream release tarball.

- Crate SHA-256 is `54cd30df7c7165ce74a456e4ca9732c603e8dc5e60784558c1c6dc047f876733`.
- Retained components cover single-image encode/decode, DSP, utility functions, public headers and SharpYUV. Animation mux/demux, sample apps, build systems and Rust bindings are omitted.
- MILC modified `src/enc/quant_enc.c` to include the control header, remap segments before quantization table finalization, and save/apply/restore the per-block rate multipliers in VP8Decimate. The upstream file keeps its original license.
- MILC's own control logic and ABI adapter live in `src/lossy/` at the repository root. The algorithm does not add any decoder extension.

From the project root, verify the exact file set and edits with `python tools/import_webp.py PATH_TO_CRATE --check`. This does not download or write sources. To reproduce into a clean source tree with no third_party/libwebp directory, omit the final flag. Regular Cargo builds require neither the crate archive nor the import tool.

When updating WebP, review upstream fixes, the new digest, the subset and the patch anchors together. Check the internal macroblock layout, code paths, threading, partition retries and the copyright and patent notices. Re-run both test suites, old-reader compatibility, and rate/quality benchmarks. Cargo.lock no longer tracks this native component.
