# Release Checklist

Before tagging a public release, verify the following items:

1. Run the Rust unit test suite with `cargo test`
2. Build the `abi3` wheel via `maturin build --release`
3. Inspect wheel contents to confirm bundled vocabularies and licenses
4. Run standalone Python tests and example scripts

> Always test against synthetic, non-private fixtures in continuous integration.

For additional details, consult the [packaging guide](https://example.org/packaging) and confirm that **all** tests pass on Linux, macOS, and Windows.
