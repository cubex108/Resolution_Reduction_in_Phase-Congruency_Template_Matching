# Running the template-matching experiments

Run the PowerShell commands from the directory containing `run_3mos.py`.
Use 64-bit Python 3.10 on Windows. Start with a fresh download or clone.
Once an experiment starts, keep the source files and their line endings
unchanged when resuming the run.

## 1. Set up Python

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B benchmark/analysis/test_aggregate_3mos.py
python -B run_3mos.py --dry-run --split test
```

The tests use synthetic inputs. The dry run prints the commands without
starting the benchmark. Neither step requires images or model weights.

## 2. Prepare 3MOS

Obtain the [3MOS split lists](https://github.com/3M-OS/3MOS) at the revision
specified by `PINNED_COMMIT` in `prepare_3mos.py`. Download the images from
the dataset provider and arrange the inputs as follows:

```text
upstream/3MOS/data_split/     # All 60 split files
benchmark/data/               # Extracted sensor directories
    ALOS/
    GF3/
    RCM/
    Radarsat/
    SEN/
```

Generate `benchmark/metadata/pairs.jsonl` from the complete dataset, even
when evaluating only the test split:

```powershell
python -B prepare_3mos.py --split-dir upstream/3MOS/data_split --data-root benchmark/data --output-root benchmark
```

## 3. Choose a run

**Scalar methods only.** Run all seven representations with MI and CCRE
without installing the external models:

```powershell
python -B run_3mos.py --scalar-only --split test --workers 2
```

**Full benchmark.** Install the additional CPU dependencies:

```powershell
python -m pip install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-learned.txt
```

Use the revisions and weight checksums in [method_sources.json](benchmark/baselines/method_sources.json).
Place XFeat in `models/official/xfeat/` and MINIMA, including its
`third_party/LoFTR_minima/` submodule, in `models/official/minima/`.
Place the weights at `models/official/xfeat/weights/xfeat.pt` and
`models/weights/minima_loftr.ckpt`.

Obtain `denseBlockHOPC.mexw64` from [HOPC](https://github.com/yeyuanxin110/HOPC)
at the revision in [hopc_mex_adapter.py](benchmark/baselines/hopc/hopc_mex_adapter.py).
Place it in `benchmark/baselines/hopc/upstream/HOPC_pinned/`. Build the
adapters with 64-bit MinGW-w64 GCC, then check the interfaces and run:

```powershell
Push-Location benchmark/baselines/hopc/native_adapter
gcc -shared -O2 -o libmx.dll mx_adapter.c
gcc -shared -O2 -o libmex.dll mex_adapter.c
Pop-Location
python -B run_3mos.py --preflight
python -B run_3mos.py --split test --workers 2
```

Replace `--split test` with `--split all` to process test, validation and
training splits. Databases go to `benchmark/engine/results/` and
`benchmark/baselines/results/`. Full reports go to `benchmark/analysis/reports/<split>/`.
Use a new or empty report directory for each full run.

## 4. Run follow-up analyses

Wait for all database writers to finish. After either test run, run timing
on an otherwise idle machine, then run the peak analysis:

```powershell
python -B revision/paired_clock.py
python -B revision/peak_check.py
```

The exclusion and threshold analyses require the **full** test report:

```powershell
python -B revision/exclusions.py
python -B external/threshold_3mos.py --databases benchmark/engine/results/scalar_test.sqlite
```

Read the outputs in `analysis/clock/`, `analysis/peak/`, `analysis/exclusion/`
and `analysis/thresholds_3mos/`, respectively.

## Optional datasets and MATLAB checks

**OSdataset.** Extract the [provider archive](https://github.com/xym2009/OSdataset)
so that `data/OSdataset/256/test/` contains the optical and SAR images.
Use the original ZIP to build the index:

```powershell
python -B external/osdataset_scalar.py freeze --index OSdataset.zip --source benchmark --stage work_osdataset
python -B external/osdataset_scalar.py run --data-root data --stage work_osdataset
python -B external/summarize_osdataset.py --db work_osdataset/engine/results/osdataset.sqlite --out analysis/osdataset
```

**OS-Eval.** Put the [relative dataset](https://github.com/xym2009/OS-Eval)
in `os_eval/data/OSEval/Relative-dataset/`. Use Rasterio with GDAL support:

```powershell
python -m pip install rasterio affine
python -B os_eval/run_local_point_benchmark.py prepare
python -B os_eval/run_local_point_benchmark.py selfcheck
python -B os_eval/run_local_point_benchmark.py run
python -B os_eval/run_local_point_benchmark.py summarize
python -B os_eval/evaluate_search_baselines.py
```

**MATLAB.** After preparing 3MOS and HOPC, place the original simplified
RIFT MATLAB files and `license.txt` in `upstream/RIFT/`. Use the revision
specified in `prepare_validation.py` and generate the validation inputs:

```powershell
python -B benchmark/matlab_validation/prepare_validation.py --rift-dir upstream/RIFT
```

In MATLAB R2019a with Computer Vision Toolbox, set the current folder to
`benchmark/matlab_validation/` and run:

```matlab
RUN_VALIDATION();
RUN_MANIFEST([], [], 1:20);
```
