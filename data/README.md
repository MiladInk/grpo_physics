# Data Generation

## Setup

Add repository directory to `PYTHONPATH` env variable:

```
export PYTHONPATH=/users/$USER/SDPO:$PYTHONPATH
```

## Benchmark datasets

* LiveCodeBench v6: `python data/load_dataset.py --dataset_name livecodebench/code_generation_lite-v6 --output_path ourdatasets/lcb_v6.json`

## Generalization Experiments

* tooluse: the json files are already provided in `ourdatasets/tooluse/train.json` and `ourdatasets/tooluse/test.json`
* sciknoweval Biology: `python data/load_dataset.py --dataset_name Biology --output_path ourdatasets/sciknoweval/biology/biology.json`
* sciknoweval Chemistry: `python data/load_dataset.py --dataset_name Chemistry --output_path ourdatasets/sciknoweval/chemistry/chemistry.json`
* sciknoweval Material: `python data/load_dataset.py --dataset_name Material --output_path ourdatasets/sciknoweval/material/material.json`
* sciknoweval Physics: `python data/load_dataset.py --dataset_name Physics --output_path ourdatasets/sciknoweval/physics/physics.json`


## LiveCodeBench

Create a train/test split of the tests by running:
```bash
python data/split_tests.py \
    --json_path ourdatasets/lcb_v6.json \
    --output_dir ourdatasets/lcb_v6
```

## SciKnowEval
Create a train/test split of the data by running:
```bash
python data/split_tasks.py \
    --json_path ourdatasets/biology.json \
    --output_dir ourdatasets/sciknoweval/biology

python data/split_tasks.py \
    --json_path ourdatasets/chemistry.json \
    --output_dir ourdatasets/sciknoweval/chemistry

python data/split_tasks.py \
    --json_path ourdatasets/material.json \
    --output_dir ourdatasets/sciknoweval/material

python data/split_tasks.py \
    --json_path ourdatasets/physics.json \
    --output_dir ourdatasets/sciknoweval/physics
```

## Prepocessing
Our implementation uses the `parquet` format for the data. To preprocess the data, run the following command:
```bash
python data/preprocess.py \
    --data_source DATASET_PATH
```
`DATASET_PATH` should contain the `train.json` and `test.json` files.

## Test-Time Training on LiveCodeBench Questions (TBD)
