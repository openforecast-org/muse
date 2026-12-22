---
title: "Cran Comments"
author: "Ivan Svetunkov"
date: "21 December 2026"
output: html_document
---

## Submission

This is an update of `muse` (version 0.1.3) addressing the CRAN request about
the policy "Packages should not attempt to disable compiler diagnostics, nor to
remove other diagnostic information such as symbols in shared objects."

`src/Makevars` used to run `strip --strip-debug` on the shared object after
linking on Linux.  That step has been removed: `src/Makevars` now only sets
`PKG_LIBS`.  The package does not disable any compiler diagnostics (no
`-w`/`-Wno-*` flags and no diagnostic pragmas in the sources).

## Test environments

* local: Ubuntu Linux, R 4.6.1
* (please add win-builder / R-hub results here before submitting)

## R CMD check results

`R CMD check --as-cran` produces no ERRORs or WARNINGs.

Remaining NOTEs:

* **Installed size** -- the installed package is about 18 MB on Linux, almost
  entirely in `libs/` (the compiled shared object, 16.9 MB).  This is inherent
  to the templated Armadillo-based C++ state-space engine; the shared object
  now keeps its debug symbols, as required by CRAN policy, which is why it is
  larger than in the previous release.

All examples, tests, and vignettes run successfully.

## Downstream dependencies

There are currently no reverse dependencies.
