# pnn_multiplex

This pipeline was developed for use with IHC images with 4 channels, where one channel is WFA. Our images are from a Zeiss LSM800 confocal microscope, but the pipeline and detection tools should be agnostic to what microscope was used. 

It leans on two excellent tools that other people wrote — Cellpose for cell counting
or soma/nuclear/membrane labels, and the Ciampi/Lupori PNN detector for perineuronal nets (WFA) and overall WFA intensity.
**Please cite them** if you publish anything using this; links and papers are under
[Tools that we relied on](#tools-that-we-relied-on).

MIT licensed — use it however you like.

---

## The main logic of this pipeline

Everything is anchored on **DAPI nuclei**. The pipeline first finds every nucleus (DAPI) using Cellpose, and that
becomes the list of cells. It includes a GUI where you can manually inspect the DAPI detection and add/remove cells as needed. This step is critical since everything else is anchored on DAPI. 

Then, for each non-WFA marker, it either:
- **measures** how bright that marker is around or within the cell (e.g. for ERa, where puncta can be found in the nucleus, cytoplasm, or membrane), or
- **detects** objects (e.g. DARPP-32⁺ soma) and **matches** each to a cell.

For WFA, it uses Lupori et al's ML tool to detect PNNs, but only counts them when it matches it to a
nucleus, not solely by asking whether the WFA channel is bright where there is a cell.

Next, the user can manually draw ROIs (e.g. NAc shell and core) and the pipeline will generate the area of the ROI as well as record which ROI each cell can be found in. It creates a master csv for each mouseID with each row being one cell, its PNN status (and PNN intensity), ERa intensity, DARPP-32 status, which ROI, and various other relevant measures.

---

## Platform support

| | status |
|---|---|
| **macOS (Apple Silicon)** | tested — the pipeline and all three environments were built and run here |
| **macOS (Intel), Linux** | should work; unverified |
| **Windows** | Python code is platform-independent, but `make` is not installed by default — see [Windows](#windows). Environments unverified. |

If you get it running somewhere new, please open an issue saying so — including
anything you had to change. `python tests/suite.py` is a quick way to check the
pipeline logic works on your machine.

## Installing

### Check your computer and install requirements (optional shortcut)

These scripts do steps 1 and 2 below for you. Package versions come from
`environment/requirements-*.txt`; the scripts do not repeat them.

| | macOS / Linux | Windows (PowerShell) |
|---|---|---|
| 1. check (read-only, changes nothing) | `bash scripts/check_requirements.sh` | `powershell -ExecutionPolicy Bypass -File scripts\check_requirements.ps1` |
| 2. preview the install | `bash scripts/install.sh --dry-run` | `powershell -File scripts\install.ps1 -DryRun` |
| 3. install (asks first) | `bash scripts/install.sh` | `powershell -File scripts\install.ps1` |
| 4. check again | `bash scripts/check_requirements.sh` | `powershell -File scripts\check_requirements.ps1` |

Add `--no-pnn` (`-NoPnn` on Windows) to skip the PNN detector, its repo and its weights.
The check prints PASS / FAIL / MISSING / WARN per item and exits non-zero if anything is
missing. The install script lists every command before running it, never uses `sudo`,
and tells you what to do by hand for anything it won't automate (for example installing
`make` on Linux, or Miniconda without Homebrew or winget).

**Tested:** macOS 14 (Apple Silicon): the check script on a machine with all three
environments built, and the install script's `--dry-run` plan. The three requirements files
were rebuilt in fresh environments (analysis, seg: pip install, `pip check`; seg also a
Cellpose run). **Not tested:** Linux, Intel Macs, Windows (including both `.ps1` scripts), and
the install script's real (non-dry) run.

### 1. Get the prerequisites

You need **conda** (Miniconda is enough). Download the installer for your OS from [docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html) and run it. Accept the defaults; when it asks whether to initialise conda, say yes. Open a new terminal window after installing so the changes take effect.

On **Windows**, also see [Windows](#windows) below — `make` isn't available by default.

### 2. Download and set up the environments

```bash
git clone https://github.com/michelletytong/pnn_multiplex.git
cd pnn_multiplex
conda env create -f environment/analysis.yml
conda activate pnn-analysis
```

That's enough to run most of the pipeline. **The two detectors need their own environments**, because their dependencies conflict with each other:

```bash
conda env create -f environment/seg.yml     
conda env create -f environment/cpn.yml     
```

| you want to… | environment |
|---|---|
| everything except detection (including all the windows you click in) | `pnn-analysis` |
| find nuclei, find DARPP-32 | `pnn-seg` |
| find PNNs | `cpn` |

**If you don't care about PNNs, skip the `cpn` environment entirely** — nothing else
needs it.

### One extra step for PNNs

The PNN detector is someone else's code and model, so fetch them separately:

```bash
# 1. their repository, next to this one (the default config expects it there)
cd ..
git clone https://github.com/ciampluca/counting_perineuronal_nets
cd pnn_multiplex
```

2. their pretrained weights — download
[`pnn_v2_fasterrcnn_640.zip`](https://github.com/ciampluca/counting_perineuronal_nets/releases/download/v0.5/pnn_v2_fasterrcnn_640.zip)
(~330 MB) and unzip it into `model_zoo/`.

Full detail, including which repo tag matches which weights, is in
[`environment/cpn.md`](environment/cpn.md).

### Check it worked

```bash
conda activate pnn-analysis
make check
```

---

## Sample data

I included 4 images (one mouse, one slice, 4 channels) of the nucleus accumbens for you to try out the pipeline. The filenames are already what you need to run the pipeline (see ## Setting up your own images below), but you may still need to pre-process the images (adjust brightness, background, etc) for optimal detection, but it'll give you a good sense for what each of the auto-detection tools can handle.

**[Download sample_data.zip](https://github.com/michelletytong/pnn_multiplex/releases/download/v1.0-sample-data/sample_data.zip)** (~4 MB)

Unzip it and drop the four TIFFs into `data/`, then follow the [Running it](#running-it) steps from step 0. The images are downsampled 50% from the originals.

---

## Setting up your own images

### Name the files correctly

**One TIFF per channel**, named:

```
MouseID _ BrainRegion _ Slice# _ Channel#
```

```
data/
  M1_NAc_1_1.tif      <- mouse M1, NAc, slice 1, channel 1 (DAPI)
  M1_NAc_1_2.tif      <- same image, channel 2 (WFA)
  M1_NAc_1_3.tif      <- channel 3 (DARPP-32)
  M1_NAc_1_4.tif      <- channel 4 (ERα)
```

Files sharing `M1_NAc_1` are treated as **one image**. Slice and channel must be
numbers; the MouseID may contain underscores. If a channel is missing for an image,
just don't create the file — that marker stays blank for those cells rather than
becoming wrong.

### Tell it about your markers

`config.yaml`, two blocks. Which channel is which:

```yaml
channels:
  1: DAPI
  2: WFA
  3: DARPP32
  4: ERa
```

…and what to do with each marker:

```yaml
markers:
  WFA:     {detect: lupori,   measure: soma_ring, call_as: PNN}
  DARPP32: {detect: cellpose, measure: soma_ring}
  ERa:     {measure: [nucleus, soma_ring]}
```

- `detect` — how to find objects. Omit it and the marker is only measured, never
  turned into a yes/no.
- `measure` — where to sample brightness: `nucleus`, `soma_ring` (a ring around the
  nucleus, background pixels only), or both.
- `call_as` — rename the yes/no column. A WFA detection is a perineuronal net, so it
  reads `pos_PNN`.

### Declare your brain regions

```yaml
roi_drawing:
  vocabulary:
    NAc: [NAc_shell, NAc_core]
    HPC: [CA1, CA2, CA3, DG]
```

The key is matched as a case-insensitive substring of the BrainRegion part of your
filenames, so `NAC1`, `NAc` and `nac_medial` all find the `NAc` entry. Declaring the
names here stops you typing `NAc_Shell` on one image and `NAc_shell` on the next and
silently ending up with two different regions.

---

## Running it

`make help` lists everything. On **Windows**, `make` isn't installed by default —
see [Windows](#windows) below.

### Step 0 — check your files

```bash
conda activate pnn-analysis
make check
```

Reads nothing but filenames. Tells you how files grouped into images, which marker
each channel became, and what's missing. **Fix problems here**, before running
detection.

### Step 1 — record your mice *(optional)*

```bash
make samples
```

Writes `samples.csv`, one row per mouse. Fill in `condition`, `sex`, anything else;
every column you add appears on every cell of that mouse. Skip it and you still get
`animal`, `brain_region` and `slice` from the filenames.

### Step 2 — find the nuclei

```bash
conda activate pnn-seg
make nuclei
```

### Step 3 — check the nuclei ← **a window opens**

```bash
conda activate pnn-analysis
make curate-nuclei
```

The most important manual step: every cell in your final spreadsheet is one of these
nuclei, so one missed here is a cell missing from the whole study.

### Step 4 — find the markers

```bash
conda activate pnn-seg
make detect-cellpose          # DARPP-32 objects

conda activate cpn
make detect-lupori            # PNNs
```

Order doesn't matter, and neither overwrites the other's results. `make detect-status`
shows what's done and what's outstanding.

Two shortcuts you may not need: `make detect-markers` runs whichever detectors the
current environment supports and reports the rest, and `make assign-whole` skips
step 7 by treating each whole image as one region — useful before you've drawn any
outlines.

### Step 5 — check the markers ← **a window opens**

```bash
conda activate pnn-analysis
make curate
```

All channels in one window, everything editable. **Expect real work here** — on our
test image the PNN detector found 23 nets and a human found 14 more.

### Step 6 — build the spreadsheet

```bash
make master
```

### Step 7 — outline your regions ← **a window opens**

```bash
make rois
```

### Step 8 — assign cells to regions

```bash
make assign
```

**Done.** Results are in `results/`.

---

## Working in the windows

Three steps open [napari](https://napari.org). Same conventions throughout:

- **Layers are listed on the left.** The eye icon shows/hides. Clicking a layer's
  *name* selects it — and you edit whichever layer is selected. This is the single
  most common thing to get wrong.
- **Close the window to save.** There is no save button; closing *is* the save.
- Nothing overwrites the detector's output. Your edits go to separate `*_curated`
  files, and `--reset` puts things back.

### Adding and removing nuclei (steps 3 and 5)

| layer | what to do |
|---|---|
| `nuclei` | what Cellpose found. Paint or erase for small corrections. |
| `nuclei: add` | select it, then **click on a cell the computer missed** |
| `nuclei: remove` | select it, then **click on something that isn't a cell** |

The click layers are easier than painting: a click in `nuclei: add` drops in a
nucleus the typical size of the others, and one in `nuclei: remove` deletes the whole
nucleus under your cursor.

### Adding and removing marker objects (step 5)

Each detected marker has its own layer of points — `WFA objects`, `DARPP32 objects`.

1. Click that marker's layer to select it.
2. Turn on the matching image layer so you can see what you're judging.
3. **Add:** the add-point tool (`+` in the toolbar), then click.
4. **Remove:** the select tool, click the point, press <kbd>Delete</kbd>.

Markers that are only *measured* (no `detect` in config) have no object layer.

### Drawing regions (step 7)

1. Select the layer for the region you want.
2. Polygon tool, click around the region, <kbd>Esc</kbd> to close it.
3. Next region in its own layer.

**Draw each region at full size, even where they overlap.** NAc core sits inside NAc
shell — so outline the whole shell, then outline core inside it. Cells in the overlap
go to the *smaller* region automatically. Don't draw shell as a ring with a hole.

The **layer name becomes the region name**; double-click a layer to rename it.

---

## Your results

**What a full run produces** (all under `results/`, never committed to git):
`nuclei/` and `nuclei_curated/` (DAPI masks, raw and curated), `detections/` and the
curated detection tables, `<MouseID>_master.csv` (the end product, one per mouse) and
`roi_areas.csv`. Drawn ROIs are in `rois/<image>.geojson`.

`results/<MouseID>_master.csv`, one row per cell:

| column | what it is |
|---|---|
| `cellID` | unique name for this cell |
| `animal`, `brain_region`, `slice` | from the filename |
| `condition`, `sex`, … | from `samples.csv`, if you made one |
| `x`, `y` | position in pixels |
| `area_px` | size of the nucleus |
| `roi` | region you drew it into (blank = outside all of them) |
| `fluoMean_<marker>` | brightness. Suffixed per compartment if a marker is measured in more than one (`fluoMean_ERa_nucleus`, `fluoMean_ERa_soma_ring`) |
| `pos_<marker>` | **1** = an object of that marker was matched to this cell |
| `anchored_by` | `DAPI` for normal cells (see below) |
| `<marker>_dist` | distance to the nearest object of that marker |

Plus `results/roi_areas.csv` with each region's area in mm², so density is just
`count / area_mm2`.

### The single most important rule

**A blank is not a zero.**

- `pos_PNN = 0` means *we looked, and there was no net on this cell*.
- `pos_PNN` blank means *we never looked* — that detector wasn't run on that image.

Treat blanks as zeros and you'll report confident negatives for cells nobody
examined. Every spreadsheet tool will happily do this for you. In pandas, `.dropna()`
on that column before counting.

### Cells with no nucleus

Your section is a thin slice through 3D tissue, so sometimes you catch a cell's
cytoplasm while its nucleus sits above or below — a DARPP-32⁺ soma with no DAPI in it.

Those cells are kept, marked `anchored_by = DARPP32` instead of `DAPI`, because
discarding them biases densities (it happens more in dense tissue). But they have
**no nuclear measurements** — there is no nucleus to measure — so nucleus-compartment
columns and `area_px` are blank.

To use only cells with a visible nucleus: filter `anchored_by == "DAPI"`.

This recovers the cells you can see. It does nothing for the reverse case — a nucleus
in plane whose marker is out of it — which reads as a genuine negative. Only z-stacks
fix that.

---

## Things that will trip you up

**Whether a marker is nuclear is worth checking yourself.** In our test images the
ERα signal was only 1.14× brighter inside nuclei than outside, and the ring around
the nucleus was brighter than the nucleus itself in 85% of cells — not what you'd
expect of a nuclear receptor. That's why `config.yaml` can measure a marker in
several compartments at once. Look at your own images before deciding which column
to trust.

**Not every marker deserves a yes/no.** If a marker's brightness is a smooth gradient
with no natural dividing line, any cutoff you pick determines the answer. Leave
`detect` out of its config entry and report the intensity instead.

**Image Pre-processing** If each image was auto-brightened separately on export, brightness
isn't comparable *between* images. Raw 16-bit avoids the question.

---

## If something goes wrong

| problem | fix |
|---|---|
| `make check`: "did not match filename_pattern" | a filename is wrong — see the naming rule |
| `make check`: "no ROI vocabulary for X" | add that brain region to `roi_drawing.vocabulary` |
| "napari is not installed in this env" | `conda activate pnn-analysis` |
| "this env cannot run --detector …" | wrong environment for that detector |
| "PNN model not found" | weights not unzipped into `model_zoo/` — see `environment/cpn.md` |
| A window opened but looks empty | click the eye icons — most layers start hidden |
| `OMP: Error #15` | you installed into a mixed conda/pip env; rebuild from the `.yml` |
| You edited the wrong layer | re-run that step and fix it; nothing is final |
| You want your edits gone | `make clean-curation` |

`make clean` deletes the computer's results but **keeps** everything you did by hand.

### Windows

`make` isn't installed on Windows by default. Either install it
([Chocolatey](https://chocolatey.org/): `choco install make`, plus Git Bash so the
Makefile's `grep`/`awk`/`rm` work), or run the scripts directly — every `make X` maps
to one command:

```
make check           python src/s00_check_inputs.py
make samples         python src/s01_make_samples.py
make nuclei          python src/s02_detect_nuclei.py
make curate-nuclei   python src/s03_curate_nuclei.py
make detect-cellpose python src/s04_detect_markers.py --detector cellpose
make detect-lupori   python src/s04_detect_markers.py --detector lupori
make curate          python src/s05_curate_detections.py
make master          python src/s06_build_master.py
make rois            python src/s07_draw_rois.py
make assign          python src/s08_assign_rois.py
```

The Python itself is platform-independent; see [Platform support](#platform-support)
for what has actually been verified.

---

## Running it again

Nothing needs starting over. Each step redoes only its own work:

- Changed a region outline → `make rois`, then `make assign`.
- Added nuclei → `make master` again (a second or two).
- New mouse → put the files in `data/` and run from step 0; finished images are
  skipped.

### Going back to inspect or fix individual images

Already finished the pipeline and want to add or remove markers on a particular
image? Re-open it in the same window. Your earlier edits are loaded back in, so you
keep what you did and only change what you want.

`make curate` and `make curate-nuclei` only open images you haven't curated yet, so
once you've finished they will say there is nothing to do. To revisit specific images,
run the script directly and name the image (the filename without the channel number,
e.g. `M1_NAc_1`):

```bash
conda activate pnn-analysis

# Nuclei (DAPI) — add or remove cells
python src/s03_curate_nuclei.py M1_NAc_1

# Markers (PNN, DARPP-32, …) — add or remove objects
python src/s05_curate_detections.py M1_NAc_1
```

- Name several images separated by spaces, or use `--all` to step through everything.
- Edit as before ([Working in the windows](#working-in-the-windows)), then **close the
  window to save**.
- Changed your mind and want the detector's original output back for an image?
  Add `--reset`, e.g. `python src/s05_curate_detections.py --reset M1_NAc_1`, then
  curate it again.

**Then regenerate the spreadsheet.** Curation edits don't flow into `results/` by
themselves:

```bash
make master      # rebuild the per-mouse CSV with your new edits
make assign      # re-assign cells to regions (only if you've already drawn ROIs)
```

If you added or removed **nuclei**, markers are re-matched to cells when you run
`make master`, so there is no need to re-run the detectors.

---

## Reproducibility

- **Exact versions.** `environment/requirements-analysis.txt`, `requirements-seg.txt`
  and `requirements-cpn.txt` pin every package of the three environments the results
  were produced with (macOS arm64, Python 3.11 / 3.11 / 3.8). The `*.yml` files are the
  shorter, human-readable versions with loose bounds for the main packages.
- **Seeds.** `random_seed` in `config.yaml` seeds Python, NumPy and torch at the start
  of s02 and s04. The PNN detector (s04 `--detector lupori`) runs in a separate
  process inside the external repo and is not seeded by us.
- **Hardware.** Cellpose/torch can give slightly different masks on CPU vs Apple MPS vs
  CUDA, or across library versions, even with a fixed seed. Compare detection counts
  rather than expecting pixel-identical masks across machines.
- **Manual steps.** Curation (s03, s05) and ROI drawing (s07) are human decisions.
  Their saved outputs (`results/nuclei_curated/`, curated detections, `rois/*.geojson`)
  are the record of what was done; archive them with the results.
- **External pieces.** The PNN detector is `ciampluca/counting_perineuronal_nets`
  (use the release tag matching your weights, see `environment/cpn.md`); record the tag
  you used when you publish.

---

## Tests

```bash
conda activate pnn-analysis
python tests/suite.py
```

Builds a throwaway project in a temp directory, runs the pipeline against synthetic
images, and checks the pipeline logic (27 checks at the time of writing). It never touches your `data/`, `results/` or `rois/`.
Worth running after you change anything.

The last three checks open napari windows (briefly, no clicking needed), so they need
a real display: over SSH or in a headless container they will crash with a segfault
(`QT_QPA_PLATFORM=offscreen` does not help — it has no OpenGL).

---

## Tools that we relied on

**Cellpose** — segments nuclei (step 2) and DARPP-32 somata (step 4). We use the
`cpsam` model.
[github.com/MouseLand/cellpose](https://github.com/MouseLand/cellpose)

> Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman
> generalization for cellular segmentation. *bioRxiv.*
> [10.1101/2025.04.28.651001](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1)
>
> Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a
> generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100–106.

**counting_perineuronal_nets** — the pretrained PNN detector (step 4). The model and
the inference code are theirs; we only call it and match its output to nuclei.
[github.com/ciampluca/counting_perineuronal_nets](https://github.com/ciampluca/counting_perineuronal_nets)
(Apache 2.0)

Two papers, covering different parts of it — **please cite both**:

> **The detection method** — Ciampi, L., Santiago, C., Costeira, J. P., Gennaro, C.,
> & Amato, G. (2022). Learning to count biological structures with raters'
> uncertainty. *Medical Image Analysis, 80*, 102500.
> [10.1016/j.media.2022.102500](https://doi.org/10.1016/j.media.2022.102500)
>
> **The atlas that applied it, and the PNN work itself** — Lupori, L., et al.
> (2023). A Comprehensive Atlas of Perineuronal Net Distribution and Colocalization
> with Parvalbumin in the Adult Mouse Brain. *bioRxiv.*
> [10.1101/2023.01.24.525313](https://www.biorxiv.org/content/10.1101/2023.01.24.525313v1)

The nucleus-matching approach here — localise each net, then assign it to the nearest
cell — follows what Lupori et al. did to match PNNs to parvalbumin neurons.

**napari** — every window you click in.
[napari.org](https://napari.org)

> napari contributors (2019). napari: a multi-dimensional image viewer for Python.
> [10.5281/zenodo.3555620](https://doi.org/10.5281/zenodo.3555620)

Also: [scikit-image](https://scikit-image.org),
[SciPy](https://scipy.org), [pandas](https://pandas.pydata.org),
[NumPy](https://numpy.org).

---

## How this was built

This pipeline was written with [Claude Code](https://claude.com/claude-code)
(Anthropic). Scientific decisions were mine — what to measure and in which
compartments, whether a marker deserves a yes/no at all or just fluorescence measurements, how to handle somata whose nucleus is out of the imaging plane, even the logic of the code itself and how the data *.csv should be organized — and the code was written to those
decisions, then checked against real images by a human user at every step.

## Licence

MIT — see [LICENSE](LICENSE). Use it, change it, redistribute it, no permission
needed.

**But please cite Cellpose, and both papers behind the PNN detector** if this contributes
to work you publish. The segmentation and the net detection are the scientific
substance here; this pipeline is just using them in a way that suits our needs. Papers and links are in
[Tools that we relied on](#tools-that-we-relied-on).

## How it fits together

The steps run in the order numbered in `src/`:

```
s00_check_inputs.py       what the pipeline sees in data/
s01_make_samples.py       starter samples.csv
s02_detect_nuclei.py      DAPI -> nuclei                     [pnn-seg]
s03_curate_nuclei.py      window opens: manual add/remove nuclei
s04_detect_markers.py     PNNs [cpn] + other markers [pnn-seg]
s05_curate_detections.py  window opens: fix every channel
s06_build_master.py       builds the full data CSV, one per mouse
s07_draw_rois.py          window opens: draw your regions
s08_assign_rois.py        assign cells to regions, compute areas
```

`config.py`, `io_utils.py`, `rois.py`, `detections.py` and `curate_lib.py` are shared
code, not steps.

### Notes on pipeline features

**Why anchor on DAPI?** It's the only channel labelling *every* cell. Anchor on a
marker and you can only compute fractions of that marker's cells — no denominator for
"what fraction of all cells".

**Why detect PNNs rather than threshold WFA?** WFA stains extracellular matrix
diffusely, so a bright ring doesn't mean a net. The detector was trained on the
organised structure; intensity can't do that. Hence `fluoMean_WFA` and `pos_PNN` as
separate columns answering separate questions. We are also interested in which cells do/do not have a PNN, in addition to the intensity.

**There are two cell counting steps, technically** cellpose does an initial cell count using the DAPI channel which generates the initial cell nuclei mask. However, when the DARPP32 channel is segmented it gave rise to cells with DARPP32 but no DAPI labeling. This could happen because the DAPI label was outside of the z-plane during imaging. In our data set, we did not take z-stacks. So we opted to have the DARPP32 only cells get added to the "cell" mask as well.

**Why is region area rasterised rather than taken from the outline?** NAc Core sits
inside NAc shell, so the shell *outline* encloses both. To make it easier for the user when they are drawing the ROIs, they can just draw a polygon around the core and the shell. To calculate the area of the shell from the polygons, you would need to subtract the area of the polygon core from the area of the polygon shell or you could draw complicated outlines. To avoid both of these process, the code is written in a way such that if a given pixel has both core and shell roi values, it chooses the smallest polygon (core) assuming containment. So the areas in roi_areas.csv can be used directly in any later calculations (e.g for density) 

The `config.yaml` comments and the docstring atop each `src/` file carry the rest.
