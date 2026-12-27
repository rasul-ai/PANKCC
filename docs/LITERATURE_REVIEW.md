# Literature review for PANKCC

27 December 2026. Purpose: decide which models to train, in which order, and why. The plan built on it is [PLAN.md](../PLAN.md).

How far each source was checked: **[read]** the relevant sections and tables of the paper were read; **[abstract]** only the abstract or official record; **[summary]** only a search summary. Dice values are in percent. Results from different papers use different exams, folds and training lengths, so compare numbers within a paper, not between papers.

## 1. What matters most

1. **The closest evidence is PANTHER**: 92 arterial T1 MRI exams with PDAC, and those same 92 exams are part of our training set. A plain nnU-Net reaches a tumour Dice of about 50 there. Every method above 58 uses pretraining.
2. **Pretraining and its learning rate are worth more than the choice of architecture.** For the PANTHER team MIC-DKFZ, lowering the fine-tuning learning rate gave +5 Dice points. The gap between nnU-Net and MedNeXt on the same exams was about 3.
3. **Detection is best derived from segmentation.** The PANORAMA winner takes the exam probability from the tumour probability map. This also matches our localization rule.
4. **Teaching the network the anatomy around the tumour improves detection** (AUROC 0.87 to 0.91 in one CT study).
5. **Transformers trained from scratch lose to CNNs** at this data size.
6. **No published result covers our exact task** (MRI detection with negatives, from mixed hospitals). The shortcut problem described in the data report has to be tested on our own data.

## 2. PDAC on MRI

### PANTHER challenge (MICCAI 2025), Task 1: diagnostic arterial T1 MRI

The challenge report [1] says that 12 teams submitted to Task 1 and that top methods came "close to inter-reader agreement". It also found that models often reproduced the contouring style of the training annotator. **[abstract]** The full text and the ranking table were not accessible, so no official Task 1 test score is quoted here.

| Source | Setting | Tumour Dice |
|---|---|---|
| Pancreas-MedNeXt paper [2] **[read]**, 3-fold CV, 200 epochs | Swin UNETR | 45.2 |
| | nnU-Net from scratch | 50.3 |
| | VISTA3D, fine-tuned | 52.5 |
| | MedNeXt from scratch | 53.5 |
| | MedNeXt, multi-task, pretrained on pancreas data | 58.4 |
| Auto3DSeg SegResNet [3] **[read]**, 5-fold CV | From scratch, two-stage crop | 56 |
| MIC-DKFZ [4] **[read]**, 5-fold CV, ResEnc-L | Default spacing | 49.5 |
| | 1 mm isotropic spacing, 192³ patch | 57.0 |
| | + learning rate 1e-3 instead of 1e-2 | 62.2 |
| | Best final model: CT-lesion pretraining, heavy augmentation, best checkpoint | 66.1 |

Points to keep in mind:

- The standard deviation between exams is 27 to 30 points in [2]. Its final model beat MedNeXt by 4.9 points with a 95% interval of 0.3 to 9.5. No interval is given for MedNeXt against nnU-Net, so that 3-point gap is only a hint.
- In [2], pretraining alone, tested on one fixed split, added 1.1 points with an interval of −3.4 to 5.9. The larger gain came from training on several pancreas datasets together.
- In [4], the isotropic step changed spacing and patch size together. Our files are already resampled to 3 mm slices, so part of that gain may not be available to us.
- In [4], the best checkpoint was chosen on the same folds that were then reported. Those numbers are therefore slightly optimistic. We should compare models on the final checkpoint.
- In [4], pseudo-labels on the unlabelled PANTHER exams made results worse. Another team reported no gain from them either [5] **[summary]**.

## 3. PDAC detection at exam level (CT)

**PANORAMA** is the closest detection benchmark: portal-venous CT, 957 test exams, positives and negatives.

| PANORAMA test set [6] **[read]** | AUROC | 95% interval |
|---|---|---|
| PanDx (1st) | 0.926 | 0.909 to 0.943 |
| Hero of Ages (2nd) | 0.924 | 0.907 to 0.940 |
| Official baseline (cropped nnU-Net) | 0.922 | 0.905 to 0.939 |

The intervals overlap almost completely: on AUROC the baseline was as good as the winner. PanDx won on lesion-level precision (AP 0.72 against 0.63). Its ingredients:

- pancreas localization, then a crop, then a ResEnc nnU-Net;
- cross-entropy alone instead of Dice + cross-entropy, "to better align with the detection task";
- folds stratified by tumour size;
- candidate regions grown from the most confident voxel down to a fraction of its probability. The exam score is the highest probability in the resulting map.

**Adding anatomy** [7] **[read]**. An nnU-Net trained on 119 PDAC and 123 control CTs, tested on an external public set:

| Training labels | AUROC, all tumours | AUROC, under 2 cm |
|---|---|---|
| Tumour only | 0.872 | 0.831 |
| Tumour + pancreas | 0.914 | 0.867 |
| Tumour + pancreas + other structures | 0.909 | 0.876 |

The training set was about half the size of ours. The gain over tumour-only was significant for all tumours, but not for the group under 2 cm.

**PANDA** [8] **[summary]** adds a classification head to a pancreas-cropped segmentation network, on thousands of non-contrast CTs. No ablation against segmentation-only was found, so it is weak support for a classifier at our data size.

**PI-CAI** (prostate cancer on MRI) uses the same pattern. Its nnU-Net baseline replaces Dice + cross-entropy with cross-entropy + focal loss and states that this replacement matters for detection [9] **[summary]**.

## 4. Architectures

nnU-Net Revisited [10] **[read]** compared 3D networks under equal conditions, with 5-fold cross-validation:

| Model | LiTS | KiTS | AMOS | Memory | Training on an A100 |
|---|---|---|---|---|---|
| nnU-Net (original) | 80.1 | 86.0 | 88.6 | 7.7 GB | 9 h |
| **ResEnc-M** | 80.8 | 86.8 | 88.8 | 9.1 GB | 12 h |
| ResEnc-L | 81.6 | 88.2 | 89.4 | 22.7 GB | 35 h |
| MedNeXt-L, kernel 3 | 82.1 | 88.3 | 89.6 | 17.3 GB | 68 h |
| MedNeXt-L, kernel 5 | 82.3 | 87.7 | 89.7 | 18.0 GB | 233 h |
| U-Mamba (bottleneck) | 80.4 | 86.2 | 89.1 | 12.4 GB | 24 h |
| Swin UNETR | 76.5 | 81.3 | 83.8 | 13.1 GB | 15 h |

- ResEnc-L and MedNeXt lead, by small margins and at 3 to 20 times the cost of ResEnc-M.
- U-Mamba did no better than the same network without its Mamba layers.
- Isotropic spacing helped ResEnc-L on two anisotropic datasets (BTCV 83.4 → 84.0, ACDC 91.7 → 92.6) and explains part of MedNeXt's lead.
- The ResEnc-L and MedNeXt-L presets do not fit our 16 GB card unchanged.

Primus [11] **[read, results tables]** shows pure transformers can match CNNs on some datasets with a specific design. nnU-Net 2.9.2 already includes it.

## 5. Pretrained weights that are public

| Weights | Trained on | Licence | Relevance and risk |
|---|---|---|---|
| MultiTalentV2 [12] | Over 18,000 CT, MRI and PET volumes, supervised (per [4]) | CC BY 4.0 | Starting point of the MIC-DKFZ cascade |
| PanDx [6] | PANORAMA CT with PDAC labels | MIT (code repository; check the weights) | Knows PDAC and pancreas; other modality |
| OpenMind MAE, ResEnc-L [13] | Unlabelled 3D brain and head-and-neck MRI | CC BY 4.0 | Supported directly by nnU-Net 2.9.2; other body region |
| MRSegmentator [14] | 40 organs, MRI and CT | Apache 2.0 (repository) | Pancreas masks for an anatomy label |

OpenMind benchmark [13] **[read]**: fine-tuning for 150 epochs from MAE weights gave a mean Dice of 70.9, against 68.4 from scratch for 150 epochs and 70.5 from scratch for 1000 epochs. Its main practical value is reaching the same level much faster.

> **Leakage warning.** Any weights trained on PANTHER (for example the public Task 1 and Task 2 solutions) have seen 92 of our 211 positive exams. Cross-validation with them is meaningless. Exclude them.

> **Access.** The PANTHER dataset on Zenodo is now "restricted, on request" [15]. Rule 5 requires external data to be accessible to all participants, so ask the organizers before using it beyond the exams they distribute.

## 6. Hospital differences and shortcuts

- **Random non-linear intensity augmentation (GIN)** [16] **[read]** changes image appearance with small random networks while keeping anatomy. Trained on one domain and tested on another, abdominal Dice rose from 77.3 to 86.0, and to 86.3 with its second component. It directly targets our main risk: appearance that reveals the hospital.
- Intensity harmonization such as histogram matching does not remove the scanner signature from MRI [17] **[summary]**. Normalizing brightness will not be enough for us either.
- MIC-DKFZ found that heavy nnU-Net augmentation (DA5) gave the best Dice on PANTHER [4], by a small margin (66.1 against 65.6).

## 7. Losses for small tumours

- CC-DiceCE, a component-wise loss tested inside nnU-Net [18] **[read]**, raises lesion recall with almost no Dice change, but adds false positives. It targets scans with many lesions. We have one tumour per exam, so the benefit should be small.
- Cross-entropy without Dice is the common choice for detection ([6], [9]), but it usually costs overlap. We are ranked on both, so it must be tested on both metrics.

## 8. From evidence to decisions

| Decision | Evidence | Strength |
|---|---|---|
| ResEnc-M as baseline | [10], fits 16 GB | Strong |
| Fine-tune from public weights at 1e-3 as the first upgrade | [2], [4], [13] | Strong on MRI Dice, unknown for AUROC |
| Add a pancreas label, made the same way for all exams | [2], [7] | Good; CT for AUROC, MRI for Dice |
| Exam probability from the segmentation map | [6], [7], our metric | Strong |
| Strong intensity augmentation | [4], [16], our shortcut analysis | Good, must be verified |
| Finer slice spacing | [4], [10] | Moderate: our data are already resampled |
| MedNeXt as second architecture | [2], [10] | Moderate |
| Cross-entropy-only loss | [6], [9] | Moderate; may cost Dice |
| Combining different models at the end | [4], [6] | Good |
| Swin UNETR, nnFormer, U-Mamba | [2], [10] | Evidence against; one as a comparison row at most |
| Pseudo-labels on unlabelled PANTHER exams | [4], [5] | Evidence against |

## References

1. Betancourt Tarifa AS et al. PANTHER challenge report. Med Image Anal 2026;113:104186. [doi](https://doi.org/10.1016/j.media.2026.104186)
2. Segment Anything Pancreas (Pancreas-MedNeXt), 2026. [arXiv:2610.41063](https://arxiv.org/abs/2610.41063)
3. Lightweight MRI-based segmentation of pancreatic cancer with Auto3DSeg, 2025. [arXiv:2508.21227](https://arxiv.org/abs/2508.21227)
4. Durugol OF, Rokuss M, Kirchhoff Y, Maier-Hein KH. Multi-stage fine-tuning and ensembling for pancreatic tumor segmentation, 2025. [arXiv:2508.21775](https://arxiv.org/abs/2508.21775)
5. PANTHER Task 1 submission page. [grand-challenge.org](https://grand-challenge.org/algorithms/task1firstsubmission/)
6. Liu H, Gao R, Krieg E, Grbic S. PanDx, 1st place in PANORAMA, 2025. [arXiv:2503.10068](https://arxiv.org/abs/2503.10068), [code](https://github.com/han-liu/PanDx)
7. Alves N et al. Fully automatic deep learning framework for PDAC detection on CT, 2021. [arXiv:2111.15409](https://arxiv.org/abs/2111.15409)
8. Large-scale pancreatic cancer detection via non-contrast CT and deep learning (PANDA). Nat Med 2023. [doi](https://doi.org/10.1038/s41591-023-02640-w)
9. PI-CAI baselines. [GitHub](https://github.com/DIAGNijmegen/picai_baseline)
10. Isensee F et al. nnU-Net Revisited. MICCAI 2024. [arXiv:2404.09556](https://arxiv.org/abs/2404.09556)
11. Primus. TMLR 2026. [arXiv:2503.01835](https://arxiv.org/abs/2503.01835)
12. MultiTalentV2, challenge edition. [Zenodo 13753413](https://zenodo.org/records/13753413)
13. Wald T et al. An OpenMind for 3D medical vision self-supervised learning. [arXiv:2412.17041](https://arxiv.org/abs/2412.17041), [weights](https://huggingface.co/MIC-DKFZ/ResEncL-OpenMind-MAE)
14. MRSegmentator. [arXiv:2405.06463](https://arxiv.org/abs/2405.06463), [code](https://github.com/hhaentze/MRSegmentator)
15. PANTHER public training dataset. [Zenodo 15192302](https://zenodo.org/records/15192302)
16. Ouyang C et al. Causality-inspired single-source domain generalization. [arXiv:2111.12525](https://arxiv.org/abs/2111.12525)
17. Image-encoded biological and non-biological variables may be used as shortcuts in deep learning models trained on multisite neuroimaging data. [PMC10654841](https://pmc.ncbi.nlm.nih.gov/articles/PMC10654841)
18. Learning to look closer (CC-DiceCE), 2025. [arXiv:2511.17146](https://arxiv.org/abs/2511.17146)
