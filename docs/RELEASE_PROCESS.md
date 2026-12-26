# Source and deployment

`web/` is the public application source. The Viridis Site checkout uses the same application files and an owner-specific `.openai/hosting.json` which is not committed here.

For a release, promote reviewed `web/` files into the deployment checkout while preserving its hosting identity and excluding local data, environment files, dependencies and Git metadata. Run the application tests and build, commit and push that exact Site source, package its output, and deploy a saved version. Verify the terminal deployment result and retain the audience settings. Never use a public contributor's manifest to replace the live project's identity.

Do not edit applied SQL migrations. Existing scenario records retain their original method versions; new methods belong in separate comparison groups. A code release is not authorization to expose private projects or enable billing.

## npm packages

`@viridisconservation/dfm-core` and `@viridisconservation/dfm-mcp` are published by [`.github/workflows/npm-publish.yml`](../.github/workflows/npm-publish.yml), by hand, from `main`. It checks that the version matches `package.json` and is new to npm, runs the package's tests, and publishes with provenance. No npm token is stored.

Set up once for each package, by its npm owner: on npmjs.com open the package's **Settings**, find **Trusted Publisher**, choose **GitHub Actions**, and enter user `jdhart81`, repository `hdfm-framework` and workflow `npm-publish.yml`.

To release: merge the version bump, then in the repository's **Actions** tab choose **Publish to npm**, **Run workflow**, pick the package and type the version. Publish `dfm-core` before a `dfm-mcp` that depends on it, then update the npm version named in `packages/dfm-core/README.md`.
