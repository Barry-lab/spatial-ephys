# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - unreleased

### Changed
- The package is renamed from `barrylab` to `spatial_ephys` (distribution name
  `spatial-ephys`). `import barrylab` and every `barrylab.<submodule>` path keep
  working as an alias of the same module objects, with a `DeprecationWarning`; the
  alias will be removed in a future release.
