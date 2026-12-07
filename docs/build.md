# Building and running the BeamSlice ns-3 simulations

BeamSlice simulations are ns-3 "scratch" programs built against the ns-3.48 +
5G-LENA tree in `~/ns-allinone-3.48/ns-3.48`. The simulation sources live in this
repo under `sim/`; ns-3 picks them up through a symlink:

```bash
ln -s ~/projects/beamslice/sim/beamslice-baseline \
      ~/ns-allinone-3.48/ns-3.48/scratch/beamslice-baseline
```

> Only ever build with **`-j8` maximum** on this machine — higher parallelism has
> crashed WSL. Never run `wsl --shutdown`.

We keep **two independent build directories** so the fast (optimized) build and
the debuggable (default) build never share artifacts:

| Build | Profile | Flags | Build dir | Output dir | How to run |
|---|---|---|---|---|---|
| **default** | `RelWithDebInfo` (`-Os`) + asserts + logging | debuggable, slower | `cmake-cache/` | `build/` | `./ns3 run` |
| **optimized** | `release` + native (`-O3 -march=native`), no asserts/logging | fast, 2–4× | `cmake-cache-opt/` | `build-opt/` | run the binary directly |

Both read the **same source** (the scratch symlink), so a change to the `.cc` is
picked up by whichever build you rebuild.

## Default build (debug-friendly)

This is the stock ns-3 profile; it is what `./ns3` uses out of the box.

```bash
cd ~/ns-allinone-3.48/ns-3.48
./ns3 build beamslice-baseline -j8
./ns3 run "beamslice-baseline --simTime=3000ms --outDir=$HOME/projects/beamslice/experiments/results"
```

## Optimized build (fast, separate dir)

Configured once with raw CMake into its **own** build and output directories, so
the default `cmake-cache/` and `build/` are left completely untouched:

```bash
cd ~/ns-allinone-3.48/ns-3.48
# configure (once)
cmake -S . -B cmake-cache-opt -G Ninja \
  -DCMAKE_BUILD_TYPE=release \
  -DNS3_NATIVE_OPTIMIZATIONS=ON \
  -DNS3_OUTPUT_DIRECTORY=$HOME/ns-allinone-3.48/ns-3.48/build-opt \
  -DNS3_EXAMPLES=OFF -DNS3_TESTS=OFF \
  -DNS3_ENABLED_MODULES="nr;applications;internet;mobility;antenna;point-to-point;buildings;flow-monitor"

# build just our target (re-run after editing the .cc)
cmake --build cmake-cache-opt -j8 --target scratch_beamslice-baseline_beamslice-baseline

# run the optimized binary DIRECTLY (not through ./ns3 run)
./build-opt/scratch/beamslice-baseline/ns3.48-beamslice-baseline-optimized \
    --simTime=3000ms --outDir=$HOME/projects/beamslice/experiments/results
```

Notes:
- `NS3_EXAMPLES=OFF` / `NS3_TESTS=OFF` keep the configure light, as requested.
- `NS3_ENABLED_MODULES="..."` restricts the build to the modules the `nr` stack
  and this simulation need. This is **required** for the optimized profile:
  with logging compiled out (`NS3_LOG=OFF`), the unrelated `lorawan` contrib
  module fails to compile (it relies on logging macros). Restricting modules
  both avoids that and speeds up the build. nr pulls in its own dependencies
  (spectrum, propagation, lte, …) automatically. The default build has logging
  on, so it builds every module and does not need this flag.
- The optimized profile compiles out `NS_LOG` and `NS_ASSERT`, so `--logging`
  has no effect in that build. Use the default build when you need logs/asserts.
- Rebuild only the scratch target when you change the `.cc`; the first configure
  builds the full ns-3 + nr libraries once into `build-opt/`.

## ⚠️ `-march=native` is CPU-specific

The optimized build uses `-DNS3_NATIVE_OPTIMIZATIONS=ON`, i.e. `-march=native`.
The resulting binaries are tuned to **this machine's CPU** and may fault with
`SIGILL` (illegal instruction) on a different CPU. This matters for portability:

- Do **not** copy `build-opt/` binaries to another machine.
- For a **Docker image** meant to run on varied hardware, drop
  `-DNS3_NATIVE_OPTIMIZATIONS=ON` (plain `-DCMAKE_BUILD_TYPE=release` gives `-O3`
  without `-march=native`) or pin a conservative `-march=` baseline (e.g.
  `x86-64-v2`/`v3`) matching the deployment target. Build inside the image so the
  flags match where it will run.

## Which build for what

- **Debugging / developing a scenario:** default build (`./ns3`), for asserts,
  logs, and gdb-friendly symbols.
- **Measurement campaigns / many seeds:** optimized build, for the 2–4× speedup.
- Always confirm the two builds produce **identical KPIs for the same
  `--RngRun`** before trusting an optimized campaign (ns-3 is deterministic per
  seed; the profile must not change results).
