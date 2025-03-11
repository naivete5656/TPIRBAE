# Towards Spatial Transcriptomics-guided Pathological Image Recognition with Batch-Agnostic Encoder
[Kazuya Nishimura](https://naivete5656.github.io/index-e.html), [Ryoma Bise](https://human.ait.kyushu-u.ac.jp/~bise/index-en.html), [Yasuhiro Kojima](https://researchmap.jp/yskjm?lang=en)
(Accepted by ISBI2025)


[[Paper](https://arxiv.org/abs/2503.07173)]

<div style="text-align:center;">
    <img src="./figs/overview.png" alt="Overview" width="680">
</div>


## Environment


## Preprocessing

```
# download dataset
git clone https://github.com/almaan/her2st.git ${DATADIR}
# extract downloaded dataset
gzip -d ${data_dir}/data/ST-cnts/*.gz

# Step 1. Processing her2st
python preprocessing_dataset.py --data_dir ${DATADIR}/data --save_dir ${PROCDATADIR}

# feature extraction
python ./feature_extraction/fe_main.py --proc_dir ${PROCDATADIR} --save_dir ${OUTPUTDIR}
```

## Run benchmark
```
bash ./run_benchmark.sh
```

## Contrastive learning

python main.py --config_name {} --exp_id 

## Feature extraction

## Fine tuning with labeled dataset


## Acknowledge
Our code refer following works:
- [HisToGene](https://github.com/maxpmx/HisToGene), licensed under the MIT License.
- [BLEEP](https://github.com/bowang-lab/BLEEP), licensed under [the Apache License ver2](https://github.com/bowang-lab/BLEEP?tab=Apache-2.0-1-ov-file#readme).
- [TRIPLEX](https://github.com/NEXGEM/TRIPLEX)